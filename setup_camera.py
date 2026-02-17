"""
Camera Setup Tool - Photo-based Configuration
Interactive tool to configure counting lines for each camera
"""

import cv2
import json
import numpy as np
from pathlib import Path
import argparse
import logging
import os
import tempfile
import shutil
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class CameraSetup:
    """Interactive camera configuration tool"""
    
    def __init__(self, image_path, camera_id, config_dir='configs', max_display_width=1280):
        self.image_path = Path(image_path)
        self.camera_id = camera_id
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(exist_ok=True)
        self.max_display_width = max_display_width
        
        # Load image
        self.original_image = cv2.imread(str(image_path))
        if self.original_image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        
        # Store original dimensions
        self.original_height, self.original_width = self.original_image.shape[:2]
        
        # Resize for display if too large
        if self.original_width > max_display_width:
            self.display_scale = max_display_width / self.original_width
            display_height = int(self.original_height * self.display_scale)
            self.image = cv2.resize(self.original_image, (max_display_width, display_height))
            logging.info(f"Image resized for display: {self.original_width}x{self.original_height} -> {max_display_width}x{display_height}")
            logging.info(f"Scale factor: {self.display_scale:.3f}")
        else:
            self.display_scale = 1.0
            self.image = self.original_image.copy()
        
        self.display_image = self.image.copy()
        
        # Configuration data
        self.doors = []
        self.current_door = None
        self.current_line_type = None  # 'entry' or 'exit'
        self.temp_points = []
        
        # UI State
        self.mode = 'menu'
        self.selected_door_idx = None
        
        # Colors (BGR)
        self.COLOR_ENTRY = (0, 255, 0)      # Green
        self.COLOR_EXIT = (0, 0, 255)       # Red
        self.COLOR_TEMP = (255, 255, 0)     # Cyan
        self.COLOR_TEXT = (255, 255, 255)   # White
        
        # Window setup
        self.window_name = "Camera Setup Tool"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        
        logging.info(f"Setup tool initialized for camera: {camera_id}")
        logging.info(f"Image size: {self.image.shape[1]}x{self.image.shape[0]}")
    
    def scale_point_to_original(self, x, y):
        """Convert display coordinates to original image coordinates"""
        orig_x = int(x / self.display_scale)
        orig_y = int(y / self.display_scale)
        return (orig_x, orig_y)
    
    def scale_point_to_display(self, x, y):
        """Convert original coordinates to display coordinates"""
        disp_x = int(x * self.display_scale)
        disp_y = int(y * self.display_scale)
        return (disp_x, disp_y)

    @staticmethod
    def _line_length(p1, p2):
        return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    def _validate_line_points(self, p1, p2, line_label):
        """Reject degenerate/too-short lines before saving config."""
        if p1 == p2:
            raise ValueError(f"{line_label} line points cannot be identical")

        length = self._line_length(p1, p2)
        if length < 10.0:
            raise ValueError(f"{line_label} line is too short ({length:.1f}px); minimum is 10px")

        for point in (p1, p2):
            x, y = point
            if x < 0 or x >= self.original_width or y < 0 or y >= self.original_height:
                raise ValueError(f"{line_label} line point out of image bounds: {point}")

    def _sanitize_and_validate_doors(self):
        """
        Build clean door payload and validate before persisting.
        Removes UI-only fields and enforces strict config shape.
        """
        if not self.doors:
            raise ValueError("No doors configured")

        clean_doors = []
        seen_door_ids = set()
        seen_door_names = set()

        for idx, door in enumerate(self.doors, start=1):
            door_id = str(door.get('door_id') or f"door_{idx}")
            door_name = str(door.get('name') or f"Door_{idx}").strip()
            if not door_name:
                raise ValueError(f"Door #{idx} has empty name")
            if door_id in seen_door_ids:
                raise ValueError(f"Duplicate door_id found: {door_id}")
            if door_name in seen_door_names:
                raise ValueError(f"Duplicate door name found: {door_name}")
            seen_door_ids.add(door_id)
            seen_door_names.add(door_name)

            clean_door = {
                'door_id': door_id,
                'name': door_name,
                'entry_line': {'enabled': False},
                'exit_line': {'enabled': False},
            }

            for line_type in ('entry_line', 'exit_line'):
                src = door.get(line_type, {})
                if not src.get('enabled', False):
                    continue

                p1 = tuple(src.get('p1', []))
                p2 = tuple(src.get('p2', []))
                if len(p1) != 2 or len(p2) != 2:
                    raise ValueError(f"{door_name} {line_type} must have 2D points")

                p1 = (int(p1[0]), int(p1[1]))
                p2 = (int(p2[0]), int(p2[1]))
                self._validate_line_points(p1, p2, f"{door_name} {line_type}")

                direction = src.get('direction', 'negative')
                if direction not in ('negative', 'positive'):
                    raise ValueError(f"{door_name} {line_type} direction must be 'negative' or 'positive'")

                clean_door[line_type] = {
                    'p1': [p1[0], p1[1]],
                    'p2': [p2[0], p2[1]],
                    'enabled': True,
                    'direction': direction,
                }

            if not clean_door['entry_line']['enabled'] and not clean_door['exit_line']['enabled']:
                raise ValueError(f"Door '{door_name}' has no enabled lines")

            clean_doors.append(clean_door)

        return clean_doors

    def _write_json_atomic_with_backup(self, config_file, payload):
        """
        Save config atomically and backup previous config if it exists.
        """
        backup_path = None
        if config_file.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = config_file.with_name(f"{config_file.stem}.backup_{ts}{config_file.suffix}")
            shutil.copy2(config_file, backup_path)

        fd, tmp_path = tempfile.mkstemp(dir=str(config_file.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, str(config_file))
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        return backup_path
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for line drawing"""
        if event == cv2.EVENT_MOUSEMOVE:
            if self.mode in ['drawing_entry', 'drawing_exit']:
                self.update_display()
                
                # Draw existing temp points
                for i, point in enumerate(self.temp_points):
                    disp_point = self.scale_point_to_display(*point)
                    cv2.circle(self.display_image, disp_point, 10, self.COLOR_TEMP, -1)
                    cv2.putText(self.display_image, f"P{i+1}", (disp_point[0] + 15, disp_point[1]),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, self.COLOR_TEMP, 2)
                
                # Show temporary line if first point exists
                if len(self.temp_points) == 1:
                    disp_p1 = self.scale_point_to_display(*self.temp_points[0])
                    cv2.line(self.display_image, disp_p1, (x, y), self.COLOR_TEMP, 3)
                    cv2.circle(self.display_image, (x, y), 8, self.COLOR_TEMP, 2)
                
                # Show coordinates
                orig_coords = self.scale_point_to_original(x, y)
                cv2.rectangle(self.display_image, (x + 10, y - 30), (x + 180, y - 5), (0, 0, 0), -1)
                cv2.putText(self.display_image, f"Orig: {orig_coords}", (x + 15, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_TEMP, 2)
        
        elif event == cv2.EVENT_LBUTTONDOWN:
            logging.info(f"Mouse click at display: ({x}, {y})")
            if self.mode in ['drawing_entry', 'drawing_exit']:
                orig_point = self.scale_point_to_original(x, y)
                self.temp_points.append(orig_point)
                logging.info(f"Point {len(self.temp_points)}/2 saved: {orig_point}")
                
                if len(self.temp_points) == 2:
                    logging.info("Two points collected, confirming direction...")
                    self.save_line()
    
    def save_line(self):
        """Save completed line to current door"""
        if len(self.temp_points) != 2:
            return

        try:
            label = "Entry" if self.current_line_type == 'entry' else "Exit"
            self._validate_line_points(self.temp_points[0], self.temp_points[1], label)
        except ValueError as exc:
            logging.warning(f"Line rejected: {exc}")
            self.temp_points = []
            self.update_display()
            return
        
        # Show direction confirmation UI
        direction_confirmed = self.confirm_direction()
        
        if not direction_confirmed:
            self.temp_points = []
            return
        
        line_data = {
            'p1': list(self.temp_points[0]),
            'p2': list(self.temp_points[1]),
            'enabled': True,
            'direction': self.current_direction
        }
        
        if self.current_line_type == 'entry':
            self.current_door['entry_line'] = line_data
            logging.info(f"âœ“ Entry line saved for {self.current_door['name']}")
            logging.info(f"  Points: {self.temp_points[0]} -> {self.temp_points[1]}")
            logging.info(f"  Direction: {self.current_direction}")
        else:
            self.current_door['exit_line'] = line_data
            logging.info(f"âœ“ Exit line saved for {self.current_door['name']}")
            logging.info(f"  Points: {self.temp_points[0]} -> {self.temp_points[1]}")
            logging.info(f"  Direction: {self.current_direction}")
        
        self.temp_points = []
        
        # Check if we need to draw exit line next
        if self.current_line_type == 'entry' and self.current_door.get('_needs_exit'):
            self.current_door['_needs_exit'] = False
            self.mode = 'drawing_exit'
            self.current_line_type = 'exit'
            logging.info(f"Now drawing exit line for {self.current_door['name']}")
        else:
            if self.current_door not in self.doors:
                self.doors.append(self.current_door)
            self.current_door = None
            self.mode = 'menu'
            logging.info("Door configuration complete")
        
        self.update_display()
    
    def confirm_direction(self):
        """Show direction confirmation UI - arrow shows ENTRY/EXIT direction"""
        # Start with default direction
        self.current_direction = 'negative'
        
        p1 = self.temp_points[0]
        p2 = self.temp_points[1]
        
        while True:
            display = self.image.copy()
            
            # Draw the line
            disp_p1 = self.scale_point_to_display(*p1)
            disp_p2 = self.scale_point_to_display(*p2)
            
            if self.current_line_type == 'entry':
                line_color = self.COLOR_ENTRY
                line_label = "ENTRY"
                action_text = "People ENTERING will cross in this direction â†’"
            else:
                line_color = self.COLOR_EXIT
                line_label = "EXIT"
                action_text = "People EXITING will cross in this direction â†’"
            
            cv2.line(display, disp_p1, disp_p2, line_color, 3)
            cv2.circle(display, disp_p1, 8, line_color, -1)
            cv2.circle(display, disp_p2, 8, line_color, -1)
            
            # Calculate midpoint and perpendicular direction
            mid_x = (disp_p1[0] + disp_p2[0]) // 2
            mid_y = (disp_p1[1] + disp_p2[1]) // 2
            
            dx = disp_p2[0] - disp_p1[0]
            dy = disp_p2[1] - disp_p1[1]
            length = (dx**2 + dy**2)**0.5
            
            if length > 0:
                # Calculate perpendicular direction based on current setting
                if self.current_direction == 'negative':
                    perp_x = -dy / length * 50
                    perp_y = dx / length * 50
                else:
                    perp_x = dy / length * 50
                    perp_y = -dx / length * 50
                
                arrow_end = (int(mid_x + perp_x), int(mid_y + perp_y))
                
                # Draw THICK arrow showing the direction
                cv2.arrowedLine(display, (mid_x, mid_y), arrow_end, line_color, 6, tipLength=0.4)
                
                # Add text label at arrow tip
                label_offset_x = int(perp_x * 0.3)
                label_offset_y = int(perp_y * 0.3)
                cv2.putText(display, f"{line_label}", 
                           (arrow_end[0] + label_offset_x - 40, arrow_end[1] + label_offset_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, line_color, 4)
            
            # Draw instruction panel
            panel_height = 200
            panel = np.zeros((panel_height, display.shape[1], 3), dtype=np.uint8)
            
            instructions = [
                f"=== DIRECTION CONFIRMATION: {self.current_door['name']} ===",
                "",
                f"Line Type: {line_label}",
                f"{action_text}",
                "",
                "Is the arrow pointing in the CORRECT direction?",
                "",
                "[ENTER] YES - Arrow is correct",
                "[F] NO - Flip the arrow direction",
                "[ESC] Cancel and redraw line"
            ]
            
            y_offset = 15
            for i, text in enumerate(instructions):
                font_scale = 0.8 if i in [0, 3, 5] else 0.6
                thickness = 2 if i in [0, 3, 5] else 1
                cv2.putText(panel, text, (10, y_offset + i * 20),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, self.COLOR_TEXT, thickness)
            
            # Combine display and panel
            full_display = np.vstack([display, panel])
            cv2.imshow(self.window_name, full_display)
            
            key = cv2.waitKey(0) & 0xFF
            
            if key == 13:  # ENTER
                logging.info(f"âœ“ Direction confirmed: {self.current_direction}")
                logging.info(f"  Arrow shows {line_label} direction")
                return True
            elif key == ord('f') or key == ord('F'):
                # Flip direction
                self.current_direction = 'positive' if self.current_direction == 'negative' else 'negative'
                logging.info(f"Direction flipped to: {self.current_direction}")
            elif key == 27:  # ESC
                logging.info("Direction cancelled")
                return False
    
    def draw_all_lines(self):
        """Draw all configured lines on the image"""
        self.display_image = self.image.copy()
        
        for door in self.doors:
            # Draw entry line
            if door.get('entry_line', {}).get('enabled', False):
                orig_p1 = tuple(door['entry_line']['p1'])
                orig_p2 = tuple(door['entry_line']['p2'])
                p1 = self.scale_point_to_display(*orig_p1)
                p2 = self.scale_point_to_display(*orig_p2)
                
                cv2.line(self.display_image, p1, p2, self.COLOR_ENTRY, 3)
                cv2.circle(self.display_image, p1, 6, self.COLOR_ENTRY, -1)
                cv2.circle(self.display_image, p2, 6, self.COLOR_ENTRY, -1)
                
                # Draw direction arrow
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                length = (dx**2 + dy**2)**0.5
                
                if length > 0:
                    direction = door['entry_line'].get('direction', 'negative')
                    
                    if direction == 'negative':
                        perp_x = -dy / length * 20
                        perp_y = dx / length * 20
                    else:
                        perp_x = dy / length * 20
                        perp_y = -dx / length * 20
                    
                    arrow_end = (int(mid_x + perp_x), int(mid_y + perp_y))
                    cv2.arrowedLine(self.display_image, (mid_x, mid_y), arrow_end, self.COLOR_ENTRY, 2, tipLength=0.4)
                
                cv2.putText(self.display_image, f"{door['name']} - ENTRY", 
                           (mid_x - 80, mid_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_ENTRY, 2)
            
            # Draw exit line
            if door.get('exit_line', {}).get('enabled', False):
                orig_p1 = tuple(door['exit_line']['p1'])
                orig_p2 = tuple(door['exit_line']['p2'])
                p1 = self.scale_point_to_display(*orig_p1)
                p2 = self.scale_point_to_display(*orig_p2)
                
                cv2.line(self.display_image, p1, p2, self.COLOR_EXIT, 3)
                cv2.circle(self.display_image, p1, 6, self.COLOR_EXIT, -1)
                cv2.circle(self.display_image, p2, 6, self.COLOR_EXIT, -1)
                
                # Draw direction arrow
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                length = (dx**2 + dy**2)**0.5
                
                if length > 0:
                    direction = door['exit_line'].get('direction', 'negative')
                    
                    if direction == 'negative':
                        perp_x = -dy / length * 20
                        perp_y = dx / length * 20
                    else:
                        perp_x = dy / length * 20
                        perp_y = -dx / length * 20
                    
                    arrow_end = (int(mid_x + perp_x), int(mid_y + perp_y))
                    cv2.arrowedLine(self.display_image, (mid_x, mid_y), arrow_end, self.COLOR_EXIT, 2, tipLength=0.4)
                
                cv2.putText(self.display_image, f"{door['name']} - EXIT", 
                           (mid_x - 80, mid_y + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COLOR_EXIT, 2)
    
    def update_display(self):
        """Update display with current UI state"""
        self.draw_all_lines()
        
        # Draw status bar
        if self.mode in ['drawing_entry', 'drawing_exit']:
            status_height = 80
            overlay = self.display_image.copy()
            cv2.rectangle(overlay, (0, 0), (self.display_image.shape[1], status_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, self.display_image, 0.3, 0, self.display_image)
            
            line_type = "ENTRY (GREEN)" if self.mode == 'drawing_entry' else "EXIT (RED)"
            color = self.COLOR_ENTRY if self.mode == 'drawing_entry' else self.COLOR_EXIT
            
            cv2.putText(self.display_image, f"DRAWING {line_type} LINE", (20, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            cv2.putText(self.display_image, f"Points: {len(self.temp_points)}/2 - Click to place", (20, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw instructions panel
        panel_height = 200
        panel = np.zeros((panel_height, self.display_image.shape[1], 3), dtype=np.uint8)
        
        y_offset = 30
        line_height = 25
        
        if self.mode == 'menu':
            instructions = [
                "=== CAMERA SETUP MENU ===",
                f"Camera ID: {self.camera_id}",
                f"Doors configured: {len(self.doors)}",
                "",
                "[N] Add New Door",
                "[S] Save Configuration",
                "[D] Delete Door",
                "[R] Reset All",
                "[ESC] Save and Exit"
            ]
        elif self.mode == 'drawing_entry':
            instructions = [
                f"=== DRAWING ENTRY LINE: {self.current_door['name']} ===",
                "",
                "Click TWO points to define the entry line",
                f"Points: {len(self.temp_points)}/2",
                "",
                "[ESC] Cancel"
            ]
        elif self.mode == 'drawing_exit':
            instructions = [
                f"=== DRAWING EXIT LINE: {self.current_door['name']} ===",
                "",
                "Click TWO points to define the exit line",
                f"Points: {len(self.temp_points)}/2",
                "",
                "[ESC] Cancel"
            ]
        else:
            instructions = []
        
        for i, text in enumerate(instructions):
            cv2.putText(panel, text, (10, y_offset + i * line_height),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_TEXT, 1)
        
        self.display_image = np.vstack([self.display_image, panel])
    
    def add_door(self):
        """Add a new door configuration"""
        door_num = len(self.doors) + 1
        door_name = input(f"\nEnter name for Door {door_num}: ").strip()
        
        if not door_name:
            door_name = f"Door_{door_num}"
        
        self.current_door = {
            'door_id': f"door_{door_num}",
            'name': door_name,
            'entry_line': {'enabled': False},
            'exit_line': {'enabled': False}
        }
        
        print("\nConfigure lines:")
        print("1. Entry line only")
        print("2. Exit line only")
        print("3. Both lines")
        print("4. Cancel this door")
        
        choice = input("Choice [1-4]: ").strip()
        
        if choice in ['1', '3']:
            self.mode = 'drawing_entry'
            self.current_line_type = 'entry'
            self.temp_points = []
            if choice == '3':
                self.current_door['_needs_exit'] = True
            self.update_display()
        elif choice == '2':
            self.mode = 'drawing_exit'
            self.current_line_type = 'exit'
            self.temp_points = []
            self.update_display()
        else:
            logging.info(f"Door creation cancelled: {self.current_door['name']}")
            self.current_door = None
            self.mode = 'menu'
            self.update_display()
    
    def save_configuration(self):
        """Save configuration to JSON"""
        try:
            clean_doors = self._sanitize_and_validate_doors()
        except ValueError as exc:
            logging.error(f"Configuration validation failed: {exc}")
            return False

        self.doors = clean_doors

        annotated_image = self.original_image.copy()
        for door in clean_doors:
            if door.get('entry_line', {}).get('enabled', False):
                p1 = tuple(door['entry_line']['p1'])
                p2 = tuple(door['entry_line']['p2'])
                cv2.line(annotated_image, p1, p2, self.COLOR_ENTRY, 5)
                cv2.circle(annotated_image, p1, 10, self.COLOR_ENTRY, -1)
                cv2.circle(annotated_image, p2, 10, self.COLOR_ENTRY, -1)

                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                cv2.putText(
                    annotated_image,
                    f"{door['name']} - ENTRY",
                    (mid_x - 120, mid_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    self.COLOR_ENTRY,
                    3,
                )

            if door.get('exit_line', {}).get('enabled', False):
                p1 = tuple(door['exit_line']['p1'])
                p2 = tuple(door['exit_line']['p2'])
                cv2.line(annotated_image, p1, p2, self.COLOR_EXIT, 5)
                cv2.circle(annotated_image, p1, 10, self.COLOR_EXIT, -1)
                cv2.circle(annotated_image, p2, 10, self.COLOR_EXIT, -1)

                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                cv2.putText(
                    annotated_image,
                    f"{door['name']} - EXIT",
                    (mid_x - 120, mid_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    self.COLOR_EXIT,
                    3,
                )

        ref_image_path = self.config_dir / f"{self.camera_id}_reference.jpg"
        clean_image_path = self.config_dir / f"{self.camera_id}_original.jpg"
        if not cv2.imwrite(str(ref_image_path), annotated_image):
            raise RuntimeError(f"Failed to save reference image: {ref_image_path}")
        if not cv2.imwrite(str(clean_image_path), self.original_image):
            raise RuntimeError(f"Failed to save original image: {clean_image_path}")

        config = {
            'config_schema': 'tron_zeta_camera_config',
            'config_version': 1,
            'camera_id': self.camera_id,
            'reference_image': f"{self.camera_id}_reference.jpg",
            'frame_width': self.original_width,
            'frame_height': self.original_height,
            'created_at': datetime.now().isoformat(),
            'doors': clean_doors,
        }

        config_file = self.config_dir / f"{self.camera_id}_config.json"
        backup_path = self._write_json_atomic_with_backup(config_file, config)

        logging.info(f"Configuration saved: {config_file}")
        if backup_path:
            logging.info(f"Previous config backup: {backup_path}")
        logging.info(f"Reference image: {ref_image_path}")

        print("\n" + "=" * 50)
        print("CONFIGURATION SAVED")
        print("=" * 50)
        print(f"Camera: {self.camera_id}")
        print(f"Doors: {len(clean_doors)}")
        for door in clean_doors:
            print(f"\n  {door['name']}:")
            if door.get('entry_line', {}).get('enabled'):
                print("    Entry line")
            if door.get('exit_line', {}).get('enabled'):
                print("    Exit line")
        print("=" * 50)

        return True
    
    def delete_door(self, door_idx):
        """Delete a door"""
        if 0 <= door_idx < len(self.doors):
            deleted = self.doors.pop(door_idx)
            logging.info(f"Deleted: {deleted['name']}")
            return True
        return False
    
    def run(self):
        """Main loop"""
        self.update_display()
        
        while True:
            cv2.imshow(self.window_name, self.display_image)
            key = cv2.waitKey(1) & 0xFF
            
            if self.mode == 'menu':
                if key == ord('n') or key == ord('N'):
                    self.add_door()
                elif key == ord('s') or key == ord('S'):
                    self.save_configuration()
                    self.update_display()
                elif key == ord('r') or key == ord('R'):
                    confirm = input("\nReset all? (yes/no): ")
                    if confirm.lower() == 'yes':
                        self.doors = []
                        self.update_display()
                elif key == ord('d') or key == ord('D'):
                    if self.doors:
                        print("\nDoors:")
                        for i, door in enumerate(self.doors):
                            print(f"  {i+1}. {door['name']}")
                        try:
                            num = int(input("Delete door #: ")) - 1
                            self.delete_door(num)
                            self.update_display()
                        except:
                            print("Invalid")
                elif key == 27:  # ESC
                    if self.doors:
                        self.save_configuration()
                    break
            
            elif self.mode in ['drawing_entry', 'drawing_exit']:
                if key == 27:  # ESC
                    self.temp_points = []
                    if self.current_door:
                        logging.info(f"Door drawing cancelled: {self.current_door.get('name', 'unknown')}")
                    self.current_door = None
                    self.mode = 'menu'
                    self.update_display()
        
        cv2.destroyAllWindows()


def extract_frame_from_video(video_path, output_path, frame_number=0):
    """Extract frame from video"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Cannot open: {video_path}")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    
    if not ret:
        raise ValueError(f"Cannot read frame {frame_number}")
    
    cv2.imwrite(output_path, frame)
    cap.release()
    
    logging.info(f"Frame extracted: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Camera Setup Tool')
    default_config_dir = str((Path(__file__).resolve().parent / "configs"))
    parser.add_argument('--image', type=str, help='Reference image')
    parser.add_argument('--video', type=str, help='Video source')
    parser.add_argument('--frame', type=int, default=0, help='Frame to extract')
    parser.add_argument('--camera-id', type=str, required=True, help='Camera ID')
    parser.add_argument('--config-dir', type=str, default=default_config_dir, help='Config directory')
    
    args = parser.parse_args()
    
    if args.image:
        image_path = args.image
    elif args.video:
        output_image = f"temp_frame_{args.camera_id}.jpg"
        image_path = extract_frame_from_video(args.video, output_image, args.frame)
    else:
        parser.error("Either --image or --video must be provided")
    
    try:
        setup = CameraSetup(image_path, args.camera_id, args.config_dir)
        setup.run()
    except Exception as e:
        logging.error(f"Setup failed: {e}")
        raise


if __name__ == "__main__":
    main()

