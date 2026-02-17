"""
Tron Zeta Product Human Counter

Production-oriented, headless counter for long daytime CCTV video (1h to 12h).
It uses setup_camera.py configs and focuses on stable recount behavior.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import tempfile
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

Point = Tuple[int, int]

EVENT_FIELDS = [
    "timestamp",
    "video_time",
    "frame",
    "track_id",
    "door",
    "type",
    "entry_count",
    "exit_count",
]


@dataclass
class RuntimeConfig:
    confidence_threshold: float = 0.6
    trajectory_length: int = 48
    min_trajectory_length: int = 6
    max_track_age_frames: int = 120
    history_cleanup_interval: int = 120
    stale_cleanup_interval_frames: int = 2400

    min_crossing_distance_px: float = 35.0
    min_perpendicular_distance_px: float = 20.0
    min_motion_per_step_px: float = 1.0
    zone_depth_px: float = 220.0

    recount_cooldown_seconds: float = 10.0
    opposite_lock_seconds: float = 4.0
    rearm_distance_px: float = 80.0
    rearm_outside_seconds: float = 1.0
    stale_track_state_seconds: float = 120.0

    frame_skip: int = 1
    progress_interval_frames: int = 1000
    event_flush_batch_size: int = 200
    max_consecutive_read_failures: int = 20

    checkpoint_interval_seconds: int = 300
    min_video_hours: float = 1.0
    max_video_hours: float = 12.0


@dataclass
class ValidationStats:
    total_crossings_detected: int = 0
    accepted: int = 0
    rejected_short_trajectory: int = 0
    rejected_distance: int = 0
    rejected_motion: int = 0
    rejected_no_zone_crossing: int = 0
    rejected_cooldown: int = 0
    rejected_rearm: int = 0
    rejected_opposite_lock: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, int]) -> "ValidationStats":
        instance = cls()
        for key, value in payload.items():
            if hasattr(instance, key):
                setattr(instance, key, int(value))
        return instance


class ConfigLoader:
    @staticmethod
    def load_camera_config(camera_id: str, config_dir: str) -> Dict:
        config_path = Path(config_dir) / f"{camera_id}_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Camera config not found: {config_path}")

        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)

        for field in ["frame_width", "frame_height", "doors"]:
            if field not in config:
                raise ValueError(f"Invalid config: missing '{field}' in {config_path}")

        if not config["doors"]:
            raise ValueError(f"Invalid config: no doors in {config_path}")

        for door in config["doors"]:
            if "name" not in door:
                raise ValueError("Each door must have a name")
            has_entry = door.get("entry_line", {}).get("enabled", False)
            has_exit = door.get("exit_line", {}).get("enabled", False)
            if not has_entry and not has_exit:
                raise ValueError(f"Door '{door['name']}' has no enabled lines")

        return config


class LineGeometry:
    def __init__(self, line_config: Dict, zone_depth_px: float):
        self.p1 = np.array(line_config["p1"], dtype=float)
        self.p2 = np.array(line_config["p2"], dtype=float)
        self.direction = line_config.get("direction", "negative")

        line_vec = self.p2 - self.p1
        line_len = float(np.linalg.norm(line_vec))
        if line_len <= 1e-6:
            raise ValueError(f"Degenerate line points: {line_config}")

        self.line_len = line_len
        self.line_unit = line_vec / line_len

        if self.direction == "negative":
            perp = np.array([-self.line_unit[1], self.line_unit[0]]) * zone_depth_px
        else:
            perp = np.array([self.line_unit[1], -self.line_unit[0]]) * zone_depth_px

        self.zone_from = np.array([
            self.p1 - perp,
            self.p2 - perp,
            self.p2,
            self.p1,
        ], dtype=np.int32)
        self.zone_to = np.array([
            self.p1,
            self.p2,
            self.p2 + perp,
            self.p1 + perp,
        ], dtype=np.int32)

    def point_in_zone(self, point: Point, zone: np.ndarray) -> bool:
        return cv2.pointPolygonTest(zone, point, False) >= 0

    def point_in_any_zone(self, point: Point) -> bool:
        return self.point_in_zone(point, self.zone_from) or self.point_in_zone(point, self.zone_to)

    def distance_to_line(self, point: Point) -> float:
        v = np.array(point, dtype=float) - self.p1
        projection = np.dot(v, self.line_unit)
        closest = self.p1 + projection * self.line_unit
        return float(np.linalg.norm(np.array(point, dtype=float) - closest))

class LineCounter:
    def __init__(self, line_config: Dict, line_type: str, door_name: str, runtime: RuntimeConfig):
        self.line_type = line_type
        self.door_name = door_name
        self.runtime = runtime
        self.geometry = LineGeometry(line_config, runtime.zone_depth_px)

        self.count = 0
        self.validation = ValidationStats()

        self.last_count_time: Dict[int, float] = {}
        self.last_touch_time: Dict[int, float] = {}
        self.rearm_ready: Dict[int, bool] = {}
        self.outside_since: Dict[int, float] = {}

    def _update_rearm_state(self, track_id: int, point: Point, now: float) -> None:
        self.last_touch_time[track_id] = now

        if track_id not in self.rearm_ready:
            self.rearm_ready[track_id] = True

        if self.rearm_ready[track_id]:
            if self.geometry.point_in_any_zone(point):
                self.outside_since.pop(track_id, None)
            else:
                self.outside_since[track_id] = now
            return

        if self.geometry.distance_to_line(point) >= self.runtime.rearm_distance_px:
            self.rearm_ready[track_id] = True
            self.outside_since.pop(track_id, None)
            return

        if not self.geometry.point_in_any_zone(point):
            started = self.outside_since.get(track_id)
            if started is None:
                self.outside_since[track_id] = now
            elif now - started >= self.runtime.rearm_outside_seconds:
                self.rearm_ready[track_id] = True
                self.outside_since.pop(track_id, None)
        else:
            self.outside_since.pop(track_id, None)

    def _validate_motion(self, trajectory: List[Point]) -> bool:
        total_distance = 0.0
        vectors: List[Tuple[float, float]] = []

        for i in range(1, len(trajectory)):
            dx = float(trajectory[i][0] - trajectory[i - 1][0])
            dy = float(trajectory[i][1] - trajectory[i - 1][1])
            distance = math.hypot(dx, dy)
            total_distance += distance
            vectors.append((dx, dy))

        if total_distance < self.runtime.min_crossing_distance_px:
            self.validation.rejected_distance += 1
            return False

        if not vectors:
            self.validation.rejected_motion += 1
            return False

        avg_dx = sum(v[0] for v in vectors) / len(vectors)
        avg_dy = sum(v[1] for v in vectors) / len(vectors)
        avg_mag = math.hypot(avg_dx, avg_dy)

        if avg_mag < self.runtime.min_motion_per_step_px:
            self.validation.rejected_motion += 1
            return False

        consistent = 0
        moving = 0
        for dx, dy in vectors:
            mag = math.hypot(dx, dy)
            if mag < self.runtime.min_motion_per_step_px:
                continue
            moving += 1
            dot = (dx * avg_dx + dy * avg_dy) / (mag * avg_mag)
            if dot > 0.25:
                consistent += 1

        if moving == 0 or (consistent / moving) < 0.5:
            self.validation.rejected_motion += 1
            return False

        return True

    def _detect_zone_crossing(self, trajectory: List[Point]) -> bool:
        first_from_idx: Optional[int] = None

        for idx, point in enumerate(trajectory):
            if not self.geometry.point_in_zone(point, self.geometry.zone_from):
                continue
            if self.geometry.distance_to_line(point) < self.runtime.min_perpendicular_distance_px:
                continue
            first_from_idx = idx
            break

        if first_from_idx is None:
            self.validation.rejected_no_zone_crossing += 1
            return False

        for idx in range(first_from_idx + 1, len(trajectory)):
            if self.geometry.point_in_zone(trajectory[idx], self.geometry.zone_to):
                return True

        self.validation.rejected_no_zone_crossing += 1
        return False

    def evaluate_candidate(self, track_id: int, trajectory: List[Point], now: float) -> bool:
        if not trajectory:
            return False

        self._update_rearm_state(track_id, trajectory[-1], now)
        self.validation.total_crossings_detected += 1

        if len(trajectory) < self.runtime.min_trajectory_length:
            self.validation.rejected_short_trajectory += 1
            return False

        if not self.rearm_ready.get(track_id, True):
            self.validation.rejected_rearm += 1
            return False

        last_count = self.last_count_time.get(track_id)
        if last_count is not None and (now - last_count) < self.runtime.recount_cooldown_seconds:
            self.validation.rejected_cooldown += 1
            return False

        if not self._validate_motion(trajectory):
            return False

        if not self._detect_zone_crossing(trajectory):
            return False

        return True

    def accept_count(self, track_id: int, now: float) -> None:
        self.count += 1
        self.validation.accepted += 1

        self.last_count_time[track_id] = now
        self.last_touch_time[track_id] = now
        self.rearm_ready[track_id] = False
        self.outside_since.pop(track_id, None)

    def prune_stale(self, now: float) -> None:
        stale_ids: List[int] = []
        for track_id, last_touch in self.last_touch_time.items():
            if now - last_touch > self.runtime.stale_track_state_seconds:
                stale_ids.append(track_id)

        for track_id in stale_ids:
            self.last_touch_time.pop(track_id, None)
            self.last_count_time.pop(track_id, None)
            self.rearm_ready.pop(track_id, None)
            self.outside_since.pop(track_id, None)

    def export_state(self) -> Dict:
        return {
            "count": self.count,
            "last_count_time": {str(k): v for k, v in self.last_count_time.items()},
            "last_touch_time": {str(k): v for k, v in self.last_touch_time.items()},
            "rearm_ready": {str(k): v for k, v in self.rearm_ready.items()},
            "outside_since": {str(k): v for k, v in self.outside_since.items()},
            "validation": self.validation.to_dict(),
        }

    def restore_state(self, payload: Dict) -> None:
        self.count = int(payload.get("count", 0))
        self.last_count_time = {int(k): float(v) for k, v in payload.get("last_count_time", {}).items()}
        self.last_touch_time = {int(k): float(v) for k, v in payload.get("last_touch_time", {}).items()}
        self.rearm_ready = {int(k): bool(v) for k, v in payload.get("rearm_ready", {}).items()}
        self.outside_since = {int(k): float(v) for k, v in payload.get("outside_since", {}).items()}
        self.validation = ValidationStats.from_dict(payload.get("validation", {}))

class DoorCounter:
    def __init__(self, door_config: Dict, runtime: RuntimeConfig):
        self.name = door_config["name"]
        self.door_id = door_config.get("door_id", self.name)
        self.runtime = runtime

        self.entry_line: Optional[LineCounter] = None
        self.exit_line: Optional[LineCounter] = None

        entry_cfg = door_config.get("entry_line", {})
        exit_cfg = door_config.get("exit_line", {})

        if entry_cfg.get("enabled", False):
            self.entry_line = LineCounter(entry_cfg, "entry", self.name, runtime)
        if exit_cfg.get("enabled", False):
            self.exit_line = LineCounter(exit_cfg, "exit", self.name, runtime)

        self.last_event_by_track: Dict[int, Dict[str, float]] = {}

    @property
    def entry_count(self) -> int:
        return self.entry_line.count if self.entry_line else 0

    @property
    def exit_count(self) -> int:
        return self.exit_line.count if self.exit_line else 0

    def check_track(self, track_id: int, trajectory: List[Point], now: float) -> List[str]:
        for crossing_type, line in (("entry", self.entry_line), ("exit", self.exit_line)):
            if line is None:
                continue
            if not line.evaluate_candidate(track_id, trajectory, now):
                continue

            previous = self.last_event_by_track.get(track_id)
            if previous is not None:
                prev_type = previous["type"]
                prev_time = float(previous["time"])
                if prev_type != crossing_type and (now - prev_time) < self.runtime.opposite_lock_seconds:
                    line.validation.rejected_opposite_lock += 1
                    continue

            line.accept_count(track_id, now)
            self.last_event_by_track[track_id] = {"type": crossing_type, "time": now}
            return [crossing_type]

        return []

    def prune_stale(self, now: float) -> None:
        if self.entry_line:
            self.entry_line.prune_stale(now)
        if self.exit_line:
            self.exit_line.prune_stale(now)

        stale_ids = [
            track_id
            for track_id, state in self.last_event_by_track.items()
            if now - float(state["time"]) > self.runtime.stale_track_state_seconds
        ]
        for track_id in stale_ids:
            self.last_event_by_track.pop(track_id, None)

    def export_state(self) -> Dict:
        payload: Dict[str, object] = {
            "name": self.name,
            "door_id": self.door_id,
            "last_event_by_track": {str(k): v for k, v in self.last_event_by_track.items()},
        }
        if self.entry_line:
            payload["entry_line_state"] = self.entry_line.export_state()
        if self.exit_line:
            payload["exit_line_state"] = self.exit_line.export_state()
        return payload

    def restore_state(self, payload: Dict) -> None:
        if self.entry_line and "entry_line_state" in payload:
            self.entry_line.restore_state(payload["entry_line_state"])
        if self.exit_line and "exit_line_state" in payload:
            self.exit_line.restore_state(payload["exit_line_state"])

        restored: Dict[int, Dict[str, float]] = {}
        for key, value in payload.get("last_event_by_track", {}).items():
            restored[int(key)] = {"type": value["type"], "time": float(value["time"])}
        self.last_event_by_track = restored


class TronZetaCounter:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.runtime = RuntimeConfig(
            checkpoint_interval_seconds=args.checkpoint_interval,
            frame_skip=max(1, args.frame_skip),
            confidence_threshold=args.confidence,
            recount_cooldown_seconds=args.cooldown,
            opposite_lock_seconds=args.opposite_lock,
            rearm_distance_px=args.rearm_distance,
            rearm_outside_seconds=args.rearm_outside,
            min_video_hours=args.min_video_hours,
            max_video_hours=args.max_video_hours,
        )

        self.model_path = ""
        self.video_source: object = ""
        self.camera_id = ""
        self.config_dir = "configs"

        self.output_dir = Path("output")
        self.events_csv_path = Path("events.csv")
        self.checkpoint_path = Path("checkpoint.json")
        self.log_path = Path("counter.log")

        self.logger = logging.getLogger("tron_zeta")
        self.cap: Optional[cv2.VideoCapture] = None
        self.model: Optional[YOLO] = None

        self.frame_width = 0
        self.frame_height = 0
        self.total_frames = 0
        self.video_fps = 0.0

        self.frame_count = 0
        self.consecutive_read_failures = 0
        self.start_time = time.time()
        self.last_checkpoint_time = time.time()
        self.current_video_hour = -1

        self.trajectories: Dict[int, Deque[Point]] = defaultdict(
            lambda: deque(maxlen=self.runtime.trajectory_length)
        )
        self.last_seen_frame: Dict[int, int] = {}

        self.pending_events: List[Dict] = []
        self.total_events = 0
        self.hourly_counts: Dict[str, Dict[str, int]] = {}

        self.doors: List[DoorCounter] = []

        if args.resume:
            self._restore_from_checkpoint(args.resume, debug=args.debug)
        else:
            self._setup_new_run(args)

    def _setup_logger(self, debug: bool) -> None:
        level = logging.DEBUG if debug else logging.INFO
        logger_name = f"tron_zeta.{self.camera_id}"

        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(level)
        self.logger.propagate = False

        for handler in list(self.logger.handlers):
            self.logger.removeHandler(handler)

        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

        fh = logging.FileHandler(str(self.log_path), encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)

        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)

        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

    def _setup_new_run(self, args: argparse.Namespace) -> None:
        self.model_path = args.model
        self.video_source = int(args.source) if str(args.source).isdigit() else str(args.source)
        self.camera_id = args.camera_id
        self.config_dir = args.config_dir

        self.output_dir = Path(args.output_dir) / self.camera_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.events_csv_path = self.output_dir / f"events_{self.camera_id}_latest.csv"
        self.checkpoint_path = self.output_dir / f"checkpoint_{self.camera_id}_latest.json"
        self.log_path = self.output_dir / f"tron_zeta_{self.camera_id}.log"

        self._setup_logger(debug=args.debug)

        config = ConfigLoader.load_camera_config(self.camera_id, self.config_dir)
        self.frame_width = int(config["frame_width"])
        self.frame_height = int(config["frame_height"])
        self.doors = [DoorCounter(door_cfg, self.runtime) for door_cfg in config["doors"]]

        self.model = YOLO(self.model_path)
        self._open_video(self.video_source, seek_frame=0)

        self._init_events_csv(reset=True)
        self.start_time = time.time()
        self.last_checkpoint_time = time.time()

    def _open_video(self, source: object, seek_frame: int) -> None:
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)

        if seek_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frame)

        if self.total_frames > 0 and self.video_fps > 0:
            duration_h = self.total_frames / self.video_fps / 3600.0
            if duration_h < self.runtime.min_video_hours or duration_h > self.runtime.max_video_hours:
                raise ValueError(
                    f"Video duration {duration_h:.2f}h is out of range "
                    f"[{self.runtime.min_video_hours:.1f}, {self.runtime.max_video_hours:.1f}]. "
                    f"For short test clips, pass --min-video-hours 0.1 (or lower)."
                )
            self.logger.info(
                "Video opened: %s | frames=%s fps=%.2f duration=%.2fh",
                source,
                self.total_frames,
                self.video_fps,
                duration_h,
            )
        else:
            self.logger.info("Video opened: %s", source)

    def _init_events_csv(self, reset: bool) -> None:
        if reset or not self.events_csv_path.exists():
            with self.events_csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
                writer.writeheader()

    def _restore_from_checkpoint(self, checkpoint_path: str, debug: bool) -> None:
        cp_path = Path(checkpoint_path)
        if not cp_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cp_path}")

        with cp_path.open("r", encoding="utf-8") as handle:
            cp = json.load(handle)

        runtime_data = cp.get("runtime", {})
        for key, value in runtime_data.items():
            if hasattr(self.runtime, key):
                setattr(self.runtime, key, value)

        self.model_path = cp["model_path"]
        self.video_source = cp["video_source"]
        self.camera_id = cp["camera_id"]
        self.config_dir = cp.get("config_dir", "configs")

        self.frame_count = int(cp.get("frame_count", 0))
        self.total_frames = int(cp.get("total_frames", 0))
        self.video_fps = float(cp.get("video_fps", 30.0))
        self.total_events = int(cp.get("total_events", 0))
        self.hourly_counts = cp.get("hourly_counts", {})
        self.current_video_hour = int(cp.get("current_video_hour", -1))
        self.pending_events = cp.get("pending_events", [])

        self.output_dir = cp_path.parent
        self.events_csv_path = Path(cp.get("events_csv_path", str(self.output_dir / f"events_{self.camera_id}_latest.csv")))
        if not self.events_csv_path.is_absolute():
            self.events_csv_path = self.output_dir / self.events_csv_path

        self.checkpoint_path = cp_path
        self.log_path = self.output_dir / f"tron_zeta_{self.camera_id}.log"

        self._setup_logger(debug=debug)
        self.logger.info("Restoring checkpoint: %s", cp_path)

        config = ConfigLoader.load_camera_config(self.camera_id, self.config_dir)
        self.frame_width = int(config["frame_width"])
        self.frame_height = int(config["frame_height"])
        self.doors = [DoorCounter(door_cfg, self.runtime) for door_cfg in config["doors"]]

        for door_state in cp.get("doors", []):
            door_name = door_state.get("name")
            door = next((d for d in self.doors if d.name == door_name), None)
            if door is None:
                self.logger.warning("Door missing in current config, skipping restored state: %s", door_name)
                continue
            door.restore_state(door_state)

        restored_trajectories: Dict[int, Deque[Point]] = defaultdict(
            lambda: deque(maxlen=self.runtime.trajectory_length)
        )
        for key, points in cp.get("trajectories", {}).items():
            track_id = int(key)
            restored_trajectories[track_id] = deque(
                [tuple(point) for point in points],
                maxlen=self.runtime.trajectory_length,
            )
        self.trajectories = restored_trajectories

        self.last_seen_frame = {int(k): int(v) for k, v in cp.get("last_seen_frame", {}).items()}

        elapsed = float(cp.get("elapsed_processing_seconds", 0.0))
        self.start_time = time.time() - elapsed
        self.last_checkpoint_time = time.time()

        self._init_events_csv(reset=not self.events_csv_path.exists())

        self.model = YOLO(self.model_path)
        self._open_video(self.video_source, seek_frame=self.frame_count)

    def _serialize_checkpoint(self) -> Dict:
        return {
            "version": 1,
            "saved_at": datetime.now().isoformat(),
            "runtime": asdict(self.runtime),
            "camera_id": self.camera_id,
            "video_source": self.video_source,
            "model_path": self.model_path,
            "config_dir": self.config_dir,
            "frame_count": self.frame_count,
            "total_frames": self.total_frames,
            "video_fps": self.video_fps,
            "elapsed_processing_seconds": time.time() - self.start_time,
            "current_video_hour": self.current_video_hour,
            "total_events": self.total_events,
            "hourly_counts": self.hourly_counts,
            "pending_events": self.pending_events,
            "events_csv_path": str(self.events_csv_path),
            "doors": [door.export_state() for door in self.doors],
            "trajectories": {str(k): list(v) for k, v in self.trajectories.items()},
            "last_seen_frame": {str(k): v for k, v in self.last_seen_frame.items()},
        }

    def save_checkpoint(self) -> None:
        payload = self._serialize_checkpoint()

        fd, tmp_path = tempfile.mkstemp(dir=str(self.output_dir), suffix=".json.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            os.replace(tmp_path, str(self.checkpoint_path))
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        self.last_checkpoint_time = time.time()
        self.logger.info("Checkpoint saved at frame %s/%s", self.frame_count, self.total_frames)

    def flush_events(self) -> None:
        if not self.pending_events:
            return

        with self.events_csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
            writer.writerows(self.pending_events)

        self.pending_events.clear()

    def _record_event(self, track_id: int, door: DoorCounter, crossing_type: str) -> None:
        video_seconds = (self.frame_count / self.video_fps) if self.video_fps > 0 else 0.0
        video_hour = int(video_seconds // 3600)
        video_min = int((video_seconds % 3600) // 60)
        video_sec = int(video_seconds % 60)

        event = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "video_time": f"{video_hour:02d}:{video_min:02d}:{video_sec:02d}",
            "frame": self.frame_count,
            "track_id": int(track_id),
            "door": door.name,
            "type": crossing_type,
            "entry_count": door.entry_count,
            "exit_count": door.exit_count,
        }

        self.pending_events.append(event)
        self.total_events += 1

        hour_key = f"hour_{video_hour}"
        if hour_key not in self.hourly_counts:
            self.hourly_counts[hour_key] = {"entries": 0, "exits": 0}

        if crossing_type == "entry":
            self.hourly_counts[hour_key]["entries"] += 1
        else:
            self.hourly_counts[hour_key]["exits"] += 1

        if len(self.pending_events) >= self.runtime.event_flush_batch_size:
            self.flush_events()

    def _cleanup_old_tracks(self) -> None:
        stale_ids: List[int] = []
        for track_id, last_frame in self.last_seen_frame.items():
            if self.frame_count - last_frame > self.runtime.max_track_age_frames:
                stale_ids.append(track_id)

        for track_id in stale_ids:
            self.last_seen_frame.pop(track_id, None)
            self.trajectories.pop(track_id, None)

    def _cleanup_stale_line_states(self, now: float) -> None:
        for door in self.doors:
            door.prune_stale(now)

    def _check_hour_boundary(self) -> None:
        if self.video_fps <= 0:
            return

        video_seconds = self.frame_count / self.video_fps
        current_hour = int(video_seconds // 3600)

        if current_hour != self.current_video_hour:
            if self.current_video_hour >= 0:
                key = f"hour_{self.current_video_hour}"
                counts = self.hourly_counts.get(key, {"entries": 0, "exits": 0})
                self.logger.info(
                    "Hour %s complete | entries=%s exits=%s",
                    self.current_video_hour,
                    counts["entries"],
                    counts["exits"],
                )
            self.current_video_hour = current_hour

    def _log_progress(self) -> None:
        if self.frame_count <= 0:
            return

        elapsed = time.time() - self.start_time
        proc_fps = self.frame_count / elapsed if elapsed > 0 else 0.0

        if self.total_frames > 0:
            pct = 100.0 * self.frame_count / self.total_frames
            remaining = max(0, self.total_frames - self.frame_count)
            eta_seconds = remaining / proc_fps if proc_fps > 0 else 0.0
            eta_min = eta_seconds / 60.0
            door_summary = ", ".join(
                f"{door.name}:IN={door.entry_count} OUT={door.exit_count}"
                for door in self.doors
            )
            self.logger.info(
                "Frame %s/%s (%.1f%%) | proc_fps=%.2f | eta=%.1fm | events=%s | %s",
                self.frame_count,
                self.total_frames,
                pct,
                proc_fps,
                eta_min,
                self.total_events,
                door_summary,
            )
        else:
            self.logger.info("Frame %s | proc_fps=%.2f | events=%s", self.frame_count, proc_fps, self.total_events)

    def _process_frame(self, frame: np.ndarray) -> None:
        if self.model is None:
            raise RuntimeError("Model is not initialized")

        frame = cv2.resize(frame, (self.frame_width, self.frame_height))
        results = self.model.track(
            frame,
            persist=True,
            classes=[0],
            conf=self.runtime.confidence_threshold,
            verbose=False,
        )

        if not results:
            return

        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return

        ids = boxes.id.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy().astype(int)

        now = time.time()

        for box, track_id in zip(xyxy, ids):
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            self.last_seen_frame[track_id] = self.frame_count
            trajectory = self.trajectories[track_id]
            trajectory.append((cx, cy))

            if len(trajectory) < self.runtime.min_trajectory_length:
                continue

            for door in self.doors:
                events = door.check_track(track_id, list(trajectory), now)
                if not events:
                    continue

                for crossing_type in events:
                    self._record_event(track_id, door, crossing_type)

                trajectory.clear()
                trajectory.append((cx, cy))
                break

    def _generate_report(self) -> Path:
        elapsed = time.time() - self.start_time
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.output_dir / f"report_{self.camera_id}_{timestamp}.txt"

        lines: List[str] = []
        lines.append("=" * 70)
        lines.append("TRON ZETA HUMAN COUNTER REPORT")
        lines.append("=" * 70)
        lines.append(f"Generated:         {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Camera ID:         {self.camera_id}")
        lines.append(f"Video source:      {self.video_source}")
        lines.append(f"Model:             {self.model_path}")
        lines.append(f"Frames:            {self.frame_count}/{self.total_frames}")
        lines.append(f"Video FPS:         {self.video_fps:.2f}")

        if self.total_frames > 0 and self.video_fps > 0:
            duration_h = self.total_frames / self.video_fps / 3600.0
            lines.append(f"Video duration:    {duration_h:.2f}h")

        lines.append(f"Processing time:   {elapsed / 3600.0:.2f}h ({elapsed:.0f}s)")
        lines.append(f"Processing FPS:    {self.frame_count / elapsed:.2f}" if elapsed > 0 else "Processing FPS:    N/A")
        lines.append(f"Total events:      {self.total_events}")
        lines.append("")

        lines.append("DOOR COUNTS")
        lines.append("-" * 70)
        total_entries = 0
        total_exits = 0
        for door in self.doors:
            lines.append(f"{door.name}: entries={door.entry_count} exits={door.exit_count}")
            total_entries += door.entry_count
            total_exits += door.exit_count
        lines.append(f"TOTAL: entries={total_entries} exits={total_exits}")
        lines.append("")

        lines.append("HOURLY COUNTS")
        lines.append("-" * 70)
        for hour_key in sorted(self.hourly_counts.keys(), key=lambda x: int(x.split("_")[1])):
            counts = self.hourly_counts[hour_key]
            hour_num = hour_key.split("_")[1]
            lines.append(f"hour {hour_num}: entries={counts['entries']} exits={counts['exits']}")
        lines.append("")

        lines.append("VALIDATION")
        lines.append("-" * 70)
        for door in self.doors:
            for line in [door.entry_line, door.exit_line]:
                if line is None:
                    continue
                stats = line.validation
                lines.append(f"{door.name}/{line.line_type}: accepted={stats.accepted} total={stats.total_crossings_detected}")
                lines.append(
                    "  rejects: short={0} dist={1} motion={2} zone={3} cooldown={4} rearm={5} opposite={6}".format(
                        stats.rejected_short_trajectory,
                        stats.rejected_distance,
                        stats.rejected_motion,
                        stats.rejected_no_zone_crossing,
                        stats.rejected_cooldown,
                        stats.rejected_rearm,
                        stats.rejected_opposite_lock,
                    )
                )

        lines.append("")
        lines.append("=" * 70)

        with report_path.open("w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))

        return report_path

    def run(self) -> None:
        self.logger.info("=" * 70)
        self.logger.info("TRON ZETA COUNTER STARTED")
        self.logger.info("Camera: %s", self.camera_id)
        self.logger.info("Video: %s", self.video_source)
        self.logger.info("Model: %s", self.model_path)
        self.logger.info("Checkpoint interval: %ss", self.runtime.checkpoint_interval_seconds)
        self.logger.info("=" * 70)

        try:
            while True:
                if self.cap is None:
                    raise RuntimeError("VideoCapture is not initialized")

                ret, frame = self.cap.read()
                if not ret:
                    self.consecutive_read_failures += 1
                    if self.consecutive_read_failures >= self.runtime.max_consecutive_read_failures:
                        self.logger.info("Read failures reached threshold. Ending processing.")
                        break
                    continue

                self.consecutive_read_failures = 0
                self.frame_count += 1

                if self.runtime.frame_skip > 1 and (self.frame_count % self.runtime.frame_skip) != 0:
                    continue

                try:
                    self._process_frame(frame)
                except Exception as exc:
                    self.logger.warning("Frame %s processing error: %s", self.frame_count, exc)
                    continue

                if self.frame_count % self.runtime.history_cleanup_interval == 0:
                    self._cleanup_old_tracks()

                if self.frame_count % self.runtime.stale_cleanup_interval_frames == 0:
                    self._cleanup_stale_line_states(time.time())

                if self.frame_count % self.runtime.progress_interval_frames == 0:
                    self._log_progress()

                self._check_hour_boundary()

                if time.time() - self.last_checkpoint_time >= self.runtime.checkpoint_interval_seconds:
                    self.flush_events()
                    self.save_checkpoint()

        except KeyboardInterrupt:
            self.logger.info("Interrupted by user. Saving state.")
            self.flush_events()
            self.save_checkpoint()
            return

        finally:
            if self.cap is not None:
                self.cap.release()

        self.flush_events()
        self.save_checkpoint()

        report_path = self._generate_report()
        self.logger.info("Processing finished.")
        self.logger.info("Events file: %s", self.events_csv_path)
        self.logger.info("Report file: %s", report_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tron Zeta Product Human Counter")
    default_config_dir = str((Path(__file__).resolve().parent / "configs"))

    parser.add_argument("--model", type=str, default="yolo12s.pt", help="Path to YOLO model")
    parser.add_argument("--source", type=str, help="Video path or camera index")
    parser.add_argument("--camera-id", type=str, help="Camera id for setup config")
    parser.add_argument("--config-dir", type=str, default=default_config_dir, help="Directory containing setup configs")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")

    parser.add_argument("--checkpoint-interval", type=int, default=300, help="Checkpoint interval in seconds")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint json")

    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--confidence", type=float, default=0.6, help="YOLO confidence threshold")

    parser.add_argument("--cooldown", type=float, default=10.0, help="Per-track recount cooldown seconds")
    parser.add_argument("--opposite-lock", type=float, default=4.0, help="Block instant opposite direction jitter")
    parser.add_argument("--rearm-distance", type=float, default=80.0, help="Required distance from line to re-arm")
    parser.add_argument("--rearm-outside", type=float, default=1.0, help="Seconds outside zones to re-arm")

    parser.add_argument("--min-video-hours", type=float, default=1.0, help="Minimum supported video duration")
    parser.add_argument("--max-video-hours", type=float, default=12.0, help="Maximum supported video duration")

    parser.add_argument("--debug", action="store_true", help="Enable debug log level")

    args = parser.parse_args()

    if not args.resume and (not args.source or not args.camera_id):
        parser.error("--source and --camera-id are required unless --resume is used")

    return args


def main() -> None:
    args = parse_args()
    counter = TronZetaCounter(args)
    counter.run()


if __name__ == "__main__":
    main()
