# Tron Zeta Product Human Counter

This folder contains a production-focused, headless human counter for long CCTV videos.

## Installation
### Option A: Conda (recommended)
```powershell
git clone https://github.com/bhonemyintswe/tron-zeta.git
cd tron-zeta
conda create -n tron-zeta python=3.10 -y
conda activate tron-zeta
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Python venv
```powershell
git clone https://github.com/bhonemyintswe/tron-zeta.git
cd tron-zeta
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Verify install
```powershell
python -c "import cv2, numpy, ultralytics; print('install ok')"
```

Place your YOLO model file in project root (for example `yolo12m.pt`) or pass a full path with `--model`.

## Files
- `product_human_counter.py`
- `setup_camera.py`
- `visual_check_counter.py`
- `requirements.txt`
- `configs/` (camera configs and reference images)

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
python "product_human_counter.py" --model yolo12m.pt --source testing_video.mp4 --camera-id workshop_main
```

Short test clip (<1 hour):
```powershell
python "product_human_counter.py" --model yolo12m.pt --source testing_video.mp4 --camera-id workshop_main --min-video-hours 0.6 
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
