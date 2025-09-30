from typing import Tuple
import numpy as np

# Flexible import in case user did not move the file yet
try:
    from .sort import Sort
except Exception:
    try:
        from .sort import Sort  # fallback (not recommended)
    except Exception:
        from sort import Sort    # last resort for legacy layout


def create_tracker(max_age: int = 20, min_hits: int = 3, iou_threshold: float = 0.3) -> Sort:
    """Create and return a configured SORT tracker."""
    return Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)


def update_tracker(tracker: Sort, detections: np.ndarray) -> np.ndarray:
    """
    Update tracker with detections and return tracks.
    detections shape: (N, 5) -> [x1, y1, x2, y2, score]
    Returns shape: (M, 5) -> [x1, y1, x2, y2, track_id]
    """
    if detections is None or len(detections) == 0:
        dets = np.empty((0, 5), dtype=float)
    else:
        dets = detections.astype(float)
    return tracker.update(dets)
