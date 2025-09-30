# src/app.py
import argparse
import math
from pathlib import Path
from typing import List, Set, Dict

import cv2
import numpy as np
import yaml
import cvzone
from ultralytics import YOLO

from .geometry import load_roi_polygon, draw_polygon, point_inside_polygon, draw_count_line, center_of_box

from .tracker_utils import create_tracker, update_tracker


# Fallback COCO names (used if model names are unavailable)
COCO_NAMES = ["person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat",
              "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
              "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
              "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat",
              "baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup",
              "fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli",
              "carrot","hot dog","pizza","donut","cake","chair","sofa","pottedplant","bed",
              "diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard","cell phone",
              "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
              "teddy bear","hair drier","toothbrush"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8 + SORT vehicle counting with ROI polygon."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to YAML config file.")
    parser.add_argument("--video", type=str, default=None,
                        help="Override video path.")
    parser.add_argument("--weights", type=str, default=None,
                        help="Override YOLO weights path.")
    parser.add_argument("--show", action="store_true",
                        help="Show window with overlays.")
    parser.add_argument("--debug", action="store_true",
                        help="Verbose coordinate prints on mouse move.")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def init_mouse_debug(window_name: str = "Mouse"):
    def _mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            print([x, y])
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, _mouse)


def get_model_names(model: YOLO) -> List[str]:
    try:
        # ultralytics exposes names via model.model.names
        return list(model.model.names.values())
    except Exception:
        return COCO_NAMES


def main():
    args = parse_args()
    cfg = load_config(args.config)

    video_path = args.video if args.video else cfg.get("video_path")
    weights_path = args.weights if args.weights else cfg.get("weights_path")
    classes_cfg = set(cfg.get("vehicle_classes", ["car", "truck", "bus", "motorbike"]))
    conf_thresh = float(cfg.get("conf_thresh", 0.5))
    roi_yaml = cfg.get("roi_polygon_file", "configs/polygon.yaml")
    count_line = list(cfg.get("count_line", [400, 297, 673, 297]))
    device = cfg.get("device", "auto")  # auto | cpu | cuda

    # Basic validations
    if not Path(roi_yaml).exists():
        raise FileNotFoundError(f"ROI file not found: {roi_yaml}")
    if not Path(weights_path).exists():
        print(f"Weights not found at '{weights_path}'. "
              f"Download YOLOv8 weights and update config.")

    # Init video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    # Load model
    model = YOLO(weights_path)
    if device != "auto":
        try:
            model.to(device)
        except Exception as e:
            print(f"Could not move model to device '{device}': {e}")

    names = get_model_names(model)

    # ROI polygon (as convex hull)
    poly = load_roi_polygon(roi_yaml)

    # Tracker
    tracker = create_tracker(max_age=20, min_hits=3, iou_threshold=0.3)

    # Counting state
    counted_ids: Set[int] = set()

    # Optional mouse debug
    if args.debug or args.show:
        init_mouse_debug("Mouse")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        #cv2.polylines(frame, [poly], isClosed=True, color=(255, 255, 0), thickness=3)
        detections = []  # will become (N,5) [x1,y1,x2,y2,score]

        # Inference (stream=True yields Results iterator)
        for r in model(frame, stream=True):
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = math.ceil((float(box.conf[0]) * 100)) / 100
                cls_idx = int(box.cls[0])
                cls_name = names[cls_idx] if 0 <= cls_idx < len(names) else str(cls_idx)

                # Class & confidence filter
                if (cls_name in classes_cfg) and (conf >= conf_thresh):
                    cx, cy = center_of_box(x1, y1, x2, y2)

                    # ROI filter (center must be inside polygon)
                    if point_inside_polygon(poly, cx, cy):
                        detections.append([x1, y1, x2, y2, conf])

                        # Draw detection box
                        cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1), l=9)

        # Tracker update
        det_array = np.array(detections, dtype=float) if len(detections) else np.empty((0, 5), dtype=float)
        tracks = update_tracker(tracker, det_array)

        # Draw counting line
        draw_count_line(frame, count_line, color=(0, 0, 255), thickness=3)

        # Iterate tracks and count line-crossing
        for x1, y1, x2, y2, tid in tracks:
            x1, y1, x2, y2, tid = int(x1), int(y1), int(x2), int(y2), int(tid)
            cx, cy = center_of_box(x1, y1, x2, y2)

            # ID overlay
            cvzone.putTextRect(frame, f"{tid}", (max(0, x1), max(30, y1)), scale=2, thickness=3, offset=8)
            cv2.circle(frame, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

            # Line crossing check (±15 px band)
            x1l, y1l, x2l, y2l = count_line
            if x1l < cx < x2l and (y1l - 15) < cy < (y1l + 15):
                if tid not in counted_ids:
                    counted_ids.add(tid)
                    # Optional: visual feedback when counting occurs
                    draw_count_line(frame, count_line, color=(0, 255, 0), thickness=4)

        # Count overlay
        cvzone.putTextRect(frame, f"Count: {len(counted_ids)}", (50, 50), scale=2, thickness=3, offset=7)

        if args.show:
            # Use a single window name so mouse callback works if debug was set
            cv2.imshow("Mouse", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # ESC or q
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
