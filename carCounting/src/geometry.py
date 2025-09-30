import cv2
import numpy as np
import yaml
from typing import List, Tuple


def load_roi_polygon(yaml_path: str) -> np.ndarray:
    """
    Load ROI polygon from a YAML file and return its convex hull as np.int32.
    YAML format:
      roi_polygon:
        - [x1, y1]
        - [x2, y2]
        ...
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    pts = np.array(data["roi_polygon"], dtype=np.int32)
    hull = cv2.convexHull(pts)  # ensures proper ordering / convex shape
    return hull


def draw_polygon(img: np.ndarray, poly: np.ndarray,
                 color: Tuple[int, int, int] = (255, 255, 0),
                 thickness: int = 2) -> None:
    """Draw a closed polygon on the image."""
    cv2.polylines(img, [poly], isClosed=True, color=color, thickness=thickness)


def point_inside_polygon(poly: np.ndarray, cx: int, cy: int) -> bool:
    """Return True if (cx, cy) lies inside polygon 'poly'."""
    return cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0


def draw_count_line(img: np.ndarray, line: List[int],
                    color: Tuple[int, int, int] = (0, 0, 255),
                    thickness: int = 2) -> None:
    """Draw counting line given as [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = line
    cv2.line(img, (x1, y1), (x2, y2), color, thickness)


def center_of_box(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
    """Return integer center (cx, cy) of a bounding box."""
    w, h = x2 - x1, y2 - y1
    return x1 + w // 2, y1 + h // 2
