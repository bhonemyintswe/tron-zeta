# Tron Zeta Product Human Counter

This folder contains a production-focused, headless human counter for long CCTV videos.

## File
- `product_human_counter.py`
- `setup_camera.py`
- `configs/` (copied camera configs and reference images)

## Input assumptions
- Camera lines are configured with `setup_camera.py`.
- Default config path is local to this folder: `Tron Zeta/configs`.
- Config file format: `configs/<camera_id>_config.json`.
- Video duration should be between 1 hour and 12 hours (default guard).

## Run setup_camera.py
Use a reference image:
```powershell
python "setup_camera.py" --image workshop.png --camera-id workshop
```

Use a video frame as reference:
```powershell
python "setup_camera.py" --video testing_video.mp4 --frame 0 --camera-id workshop_main
```

Setup tool now enforces:
- no degenerate/too-short lines
- strict door/line validation before save
- atomic JSON save with backup of previous config

## Fresh run
```powershell
python "product_human_counter.py" --model yolo12m.pt --source vid.mp4 --camera-id bus
```

Short test clip (<1 hour):
```powershell
python "product_human_counter.py" --model yolo12m.pt --source testing_video.mp4 --camera-id workshop_main --min-video-hours 0.1
```

## Resume run
```powershell
python "product_human_counter.py" --resume "output/bus/checkpoint_bus_latest.json"
```

## Visual check run
Show live video to verify detections/counts:
```powershell
python "visual_check_counter.py" --model yolo12m.pt --source testing_video.mp4 --camera-id workshop_main
```

## Useful tuning flags
- `--cooldown` default `10.0`
- `--opposite-lock` default `4.0`
- `--rearm-distance` default `80.0`
- `--rearm-outside` default `1.0`
- `--checkpoint-interval` default `300`

## Outputs
- `output/<camera_id>/events_<camera_id>_latest.csv`
- `output/<camera_id>/checkpoint_<camera_id>_latest.json`
- `output/<camera_id>/tron_zeta_<camera_id>.log`
- `output/<camera_id>/report_<camera_id>_<timestamp>.txt`
