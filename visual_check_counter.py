"""
Visual verification runner for Tron Zeta product counter.

Shows live detections, line/zones, and entry/exit counts so you can
visually validate behavior before headless production runs.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from product_human_counter import ConfigLoader, DoorCounter, RuntimeConfig

Point = Tuple[int, int]


class VisualCheckCounter:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.runtime = RuntimeConfig(
            confidence_threshold=args.confidence,
            frame_skip=max(1, args.frame_skip),
            recount_cooldown_seconds=args.cooldown,
            opposite_lock_seconds=args.opposite_lock,
            rearm_distance_px=args.rearm_distance,
            rearm_outside_seconds=args.rearm_outside,
        )

        source = args.source
        self.video_source = int(source) if str(source).isdigit() else source
        self.model = YOLO(args.model)

        config = ConfigLoader.load_camera_config(args.camera_id, args.config_dir)
        self.frame_width = int(config["frame_width"])
        self.frame_height = int(config["frame_height"])
        self.doors: List[DoorCounter] = [DoorCounter(door_cfg, self.runtime) for door_cfg in config["doors"]]

        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {self.video_source}")

        self.video_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        self.trajectories: Dict[int, Deque[Point]] = defaultdict(
            lambda: deque(maxlen=self.runtime.trajectory_length)
        )
        self.last_seen_frame: Dict[int, int] = {}
        self.frame_count = 0
        self.start_time = time.time()

        self.window_name = "Tron Zeta Visual Check"
        self.show_zones = not args.hide_zones
        self.paused = False
        self.last_render: np.ndarray | None = None

    def _format_video_time(self) -> str:
        video_seconds = self.frame_count / self.video_fps if self.video_fps > 0 else 0.0
        h = int(video_seconds // 3600)
        m = int((video_seconds % 3600) // 60)
        s = int(video_seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _cleanup_old_tracks(self) -> None:
        stale = []
        for track_id, last_frame in self.last_seen_frame.items():
            if self.frame_count - last_frame > self.runtime.max_track_age_frames:
                stale.append(track_id)

        for track_id in stale:
            self.last_seen_frame.pop(track_id, None)
            self.trajectories.pop(track_id, None)

    def _draw_line(self, frame: np.ndarray, line_counter, color: Tuple[int, int, int], label: str) -> None:
        geom = line_counter.geometry

        if self.show_zones:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [geom.zone_from], color)
            cv2.fillPoly(overlay, [geom.zone_to], color)
            cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
            cv2.polylines(frame, [geom.zone_from], True, color, 2)
            cv2.polylines(frame, [geom.zone_to], True, color, 2)

        p1 = (int(geom.p1[0]), int(geom.p1[1]))
        p2 = (int(geom.p2[0]), int(geom.p2[1]))
        cv2.line(frame, p1, p2, color, 3)

        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = max(1.0, float(np.hypot(dx, dy)))

        if geom.direction == "negative":
            perp_x = -dy / length * 35
            perp_y = dx / length * 35
        else:
            perp_x = dy / length * 35
            perp_y = -dx / length * 35

        arrow_end = (int(mid_x + perp_x), int(mid_y + perp_y))
        cv2.arrowedLine(frame, (mid_x, mid_y), arrow_end, color, 3, tipLength=0.3)

        cv2.putText(
            frame,
            label,
            (mid_x - 60, mid_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    def _draw_overlays(self, frame: np.ndarray) -> None:
        for door in self.doors:
            if door.entry_line is not None:
                self._draw_line(frame, door.entry_line, (0, 220, 0), f"{door.name} ENTRY")
            if door.exit_line is not None:
                self._draw_line(frame, door.exit_line, (0, 0, 220), f"{door.name} EXIT")

        y = 30
        for door in self.doors:
            cv2.putText(
                frame,
                f"{door.name}: IN={door.entry_count} OUT={door.exit_count}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y += 30

        elapsed = max(0.001, time.time() - self.start_time)
        proc_fps = self.frame_count / elapsed
        status = f"Frame={self.frame_count}  Time={self._format_video_time()}  ProcFPS={proc_fps:.1f}"
        cv2.putText(frame, status, (10, self.frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        controls = "[Q/ESC] Quit  [Space] Pause  [Z] Toggle zones"
        cv2.putText(frame, controls, (10, self.frame_height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    def _resize_for_display(self, frame: np.ndarray) -> np.ndarray:
        display_width = self.args.display_width
        if frame.shape[1] <= display_width:
            return frame

        scale = display_width / frame.shape[1]
        display_height = int(frame.shape[0] * scale)
        return cv2.resize(frame, (display_width, display_height))

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.resize(frame, (self.frame_width, self.frame_height))

        results = self.model.track(
            frame,
            persist=True,
            classes=[0],
            conf=self.runtime.confidence_threshold,
            verbose=False,
        )

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            xyxy = results[0].boxes.xyxy.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            now = time.time()

            for box, track_id, conf in zip(xyxy, ids, confs):
                x1, y1, x2, y2 = box
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                self.last_seen_frame[track_id] = self.frame_count
                trajectory = self.trajectories[track_id]
                trajectory.append((cx, cy))

                box_color = (0, 180, 255)
                if len(trajectory) >= self.runtime.min_trajectory_length:
                    for door in self.doors:
                        events = door.check_track(track_id, list(trajectory), now)
                        if not events:
                            continue

                        for crossing_type in events:
                            if crossing_type == "entry":
                                box_color = (0, 220, 0)
                            else:
                                box_color = (0, 0, 220)
                            print(
                                f"[{self._format_video_time()}] {door.name} {crossing_type.upper()} "
                                f"id={track_id} IN={door.entry_count} OUT={door.exit_count}"
                            )

                        trajectory.clear()
                        trajectory.append((cx, cy))
                        break

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(frame, (cx, cy), 3, (255, 255, 0), -1)
                cv2.putText(
                    frame,
                    f"id={track_id} {conf:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_color,
                    2,
                    cv2.LINE_AA,
                )

        if self.frame_count % self.runtime.history_cleanup_interval == 0:
            self._cleanup_old_tracks()

        self._draw_overlays(frame)
        return frame

    def run(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                if not self.paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("End of video.")
                        break

                    self.frame_count += 1
                    if self.runtime.frame_skip > 1 and (self.frame_count % self.runtime.frame_skip) != 0:
                        continue

                    processed = self._process_frame(frame)
                    self.last_render = self._resize_for_display(processed)

                if self.last_render is not None:
                    cv2.imshow(self.window_name, self.last_render)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key == ord(" "):
                    self.paused = not self.paused
                if key in (ord("z"), ord("Z")):
                    self.show_zones = not self.show_zones

        finally:
            self.cap.release()
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    default_config_dir = str((Path(__file__).resolve().parent / "configs"))

    parser = argparse.ArgumentParser(description="Visual checker for Tron Zeta counter")
    parser.add_argument("--model", type=str, default="yolo12m.pt", help="Path to YOLO model")
    parser.add_argument("--source", type=str, required=True, help="Video path or camera index")
    parser.add_argument("--camera-id", type=str, required=True, help="Camera id from setup config")
    parser.add_argument("--config-dir", type=str, default=default_config_dir, help="Config directory")

    parser.add_argument("--confidence", type=float, default=0.6, help="Detection confidence threshold")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame")

    parser.add_argument("--cooldown", type=float, default=10.0, help="Recount cooldown seconds")
    parser.add_argument("--opposite-lock", type=float, default=4.0, help="Opposite direction lock seconds")
    parser.add_argument("--rearm-distance", type=float, default=80.0, help="Re-arm distance in pixels")
    parser.add_argument("--rearm-outside", type=float, default=1.0, help="Re-arm time outside zone (seconds)")

    parser.add_argument("--display-width", type=int, default=1400, help="Display window width")
    parser.add_argument("--hide-zones", action="store_true", help="Hide zone overlays")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checker = VisualCheckCounter(args)
    checker.run()


if __name__ == "__main__":
    main()
