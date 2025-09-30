# YOLOv8 + SORT Vehicle Counting (ROI Polygon)

Entry-level, end-to-end pipeline for **vehicle counting** using **YOLOv8** (detection), **SORT** (tracking), an **ROI polygon** filter, and a **count line**.

> **Bring-Your-Own-Video & Weights**  
> This repository does **not** include videos or `.pt` weight files. Point to your **own local** files via the config or CLI overrides.

---

## Features

- YOLOv8 inference (Ultralytics)
- Class filtering (e.g., `car`, `truck`, `bus`, `motorbike`)
- ROI **polygon** check (object center must lie inside)
- **SORT** tracking with stable IDs
- Count line crossing (works well for one-directional flows)
- Simple CLI with a YAML config, plus optional CLI overrides

---

## Folder Structure

```text
Car Counting/
├─ configs/
│  ├─ config.yaml            # paths & thresholds
│  └─ polygon.yaml           # ROI polygon points
├─ src/
│  ├─ __init__.py
│  ├─ app.py                 # main entry (CLI)
│  ├─ geometry.py            # ROI & drawing helpers
│  ├─ tracker_utils.py       # SORT wrapper helpers
│  └─ sort.py                # SORT implementation (vendored)
├─ Videos/                   # optional local test videos (not committed)
│  └─ cars.mp4               # example local file
├─ weights/
│  └─ yolov8l.pt             # not provided in repo; use your local file
├─ requirements.txt
└─ .gitignore
```

You may keep your sample video under Videos/ (e.g., Videos/cars.mp4) or use an absolute path.
On Windows, forward slashes (/) are recommended in paths.

---

## Requirements

- Python 3.9+ (tested on Windows with Python 3.10)

- Virtual environment recommended

- Install from requirements.txt:
   - ultralytics==8.3.0
   - opencv-python>=4.8.0
   - numpy>=1.24.0
   - cvzone>=1.6.1
   - filterpy>=1.4.5
   - lapx>=0.5.9
   - pyyaml>=6.0.1

---

## Setup (Windows) 

# from the project root (Car Counting>)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt


---

## Configuration

video_path: "Videos/cars.mp4"
weights_path: "weights/yolov8l.pt"

vehicle_classes: ["car", "truck", "bus", "motorbike"]
conf_thresh: 0.5

roi_polygon_file: "configs/polygon.yaml"
count_line: [400, 297, 673, 297]   # [x1, y1, x2, y2]

overlay:
  show_ids: true
  show_count: true

device: auto                      # auto | cpu | cuda


ROI polygon file (configs/polygon.yaml) example:
roi_polygon:
  - [470, 220]
  - [700, 220]
  - [700, 470]
  - [50, 446]
  - [375, 310]
  - 
Tip: Use --debug to print mouse coordinates in the terminal while the window is open, then update the polygon/line values accordingly.

---

## Run
# basic run using config
python -m src.app --config configs/config.yaml --show

# override paths from CLI (examples)
python -m src.app --config configs/config.yaml --video "D:/data/highway.mp4" --show
python -m src.app --config configs/config.yaml --weights "D:/models/yolov8l.pt" --show

# print mouse coordinates to help adjust ROI/line
python -m src.app --config configs/config.yaml --show --debug

---

Expected Behavior

Detections (green corner boxes) within the ROI are tracked by SORT.

A numeric ID is displayed for each track.

When a track’s center crosses the count line (±15 px band), the Count increases.

---

Notes & Tips

Why no media/weights in repo?
To keep the repository small and avoid licensing concerns. You provide your own video and YOLOv8 weights path locally.

Speed-up (optional):
The code maps your desired class names to indices and can pass them to YOLO via classes=[...] so the model filters at inference time.

Device:
device: auto lets Ultralytics choose; set cpu or cuda explicitly if needed.

---

Acknowledgments

Ultralytics YOLOv8 for object detection.

SORT (Simple Online and Realtime Tracking) for multi-object tracking.

---

License

This project is released under the MIT License. Add a LICENSE file if needed.

---

