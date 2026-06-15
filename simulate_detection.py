"""
simulate_detection.py — YOLO Detection Simulation
===================================================
Research Gap Addressed: Gap 2 (Heuristic Post-Processing)
Paper Section: §3.1 Object Detection Pipeline

Simulates YOLOv5/v8 detections on synthetic video frames using realistic
bounding box distributions. Implements configurable NMS and Soft-NMS to
evaluate the impact of heuristic post-processing on detection quality.

No GPU required — all detections are synthetically generated.
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FRAME_W, FRAME_H = 1920, 1080

CLASS_LABELS: List[str] = ["person", "car", "bicycle", "truck", "motorcycle", "bus"]
CLASS_WEIGHTS: np.ndarray = np.array([0.35, 0.25, 0.12, 0.10, 0.10, 0.08])
CLASS_WEIGHTS = CLASS_WEIGHTS / CLASS_WEIGHTS.sum()


# ---------------------------------------------------------------------------
# Bounding-box helpers
# ---------------------------------------------------------------------------
def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _iou_matrix(boxes: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix for N boxes (N, 4)."""
    n = len(boxes)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            val = _iou(boxes[i], boxes[j])
            mat[i, j] = mat[j, i] = val
    return mat


# ---------------------------------------------------------------------------
# NMS implementations
# ---------------------------------------------------------------------------
def standard_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
) -> List[int]:
    """Standard greedy Non-Maximum Suppression.

    Args:
        boxes: (N, 4) array of [x1, y1, x2, y2].
        scores: (N,) confidence scores.
        iou_threshold: Overlap threshold for suppression.

    Returns:
        List of kept indices.
    """
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while len(order) > 0:
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        remaining = order[1:]
        ious = np.array([_iou(boxes[i], boxes[j]) for j in remaining])
        order = remaining[ious <= iou_threshold]
    return keep


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
) -> Tuple[List[int], np.ndarray]:
    """Soft-NMS with Gaussian penalty (Bodla et al., 2017).

    Instead of hard suppression, neighbouring scores are decayed:
        s_i *= exp(-(iou^2) / sigma)

    Args:
        boxes: (N, 4) array of [x1, y1, x2, y2].
        scores: (N,) confidence scores (will be modified in-place copy).
        sigma: Gaussian decay parameter.
        score_threshold: Minimum score to retain a detection.

    Returns:
        Tuple of (kept indices, updated scores).
    """
    if len(boxes) == 0:
        return [], np.array([])
    N = len(boxes)
    scores = scores.copy().astype(np.float64)
    indices = list(range(N))
    keep: List[int] = []
    while indices:
        # Pick highest-scoring remaining box
        max_pos = int(np.argmax(scores[indices]))
        max_idx = indices[max_pos]
        keep.append(max_idx)
        indices.pop(max_pos)
        # Decay overlapping scores
        to_remove = []
        for pos, idx in enumerate(indices):
            iou_val = _iou(boxes[max_idx], boxes[idx])
            scores[idx] *= np.exp(-(iou_val ** 2) / sigma)
            if scores[idx] < score_threshold:
                to_remove.append(pos)
        for pos in reversed(to_remove):
            indices.pop(pos)
    return keep, scores


# ---------------------------------------------------------------------------
# Detection generator
# ---------------------------------------------------------------------------
def generate_detections(
    num_frames: int = 300,
    nms_threshold: float = 0.45,
    use_soft_nms: bool = False,
    rng: Optional[np.random.RandomState] = None,
) -> List[List[Dict]]:
    """Generate synthetic YOLO-style detections for *num_frames* frames.

    Each frame contains a Poisson-distributed number of objects with
    bounding boxes, confidence scores, and class labels drawn from
    realistic distributions.

    Args:
        num_frames: Number of video frames to simulate.
        nms_threshold: IoU threshold for NMS.
        use_soft_nms: If True, apply Soft-NMS instead of standard NMS.
        rng: Optional RandomState for reproducibility.

    Returns:
        List (per frame) of lists of detection dicts. Each dict contains:
        ``{frame_id, bbox, confidence, class_label}``.
    """
    if rng is None:
        rng = np.random.RandomState(42)

    all_detections: List[List[Dict]] = []

    for fid in range(num_frames):
        n_objects = max(1, rng.poisson(lam=8))
        # --- raw boxes ---
        widths = rng.uniform(30, 300, size=n_objects)
        heights = rng.uniform(30, 300, size=n_objects)
        x1s = rng.uniform(0, FRAME_W - 300, size=n_objects)
        y1s = rng.uniform(0, FRAME_H - 300, size=n_objects)
        boxes = np.stack([x1s, y1s, x1s + widths, y1s + heights], axis=1)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, FRAME_W)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, FRAME_H)

        # --- confidence (Beta distribution) ---
        confs = np.clip(rng.beta(5, 1.5, size=n_objects), 0.1, 0.99)

        # --- class labels ---
        labels = rng.choice(CLASS_LABELS, size=n_objects, p=CLASS_WEIGHTS)

        # --- NMS ---
        if use_soft_nms:
            keep_idx, confs = soft_nms(boxes, confs, sigma=0.5)
        else:
            keep_idx = standard_nms(boxes, confs, iou_threshold=nms_threshold)

        frame_dets: List[Dict] = []
        for idx in keep_idx:
            frame_dets.append(
                {
                    "frame_id": fid,
                    "bbox": boxes[idx].tolist(),
                    "confidence": float(confs[idx]),
                    "class_label": labels[idx],
                }
            )
        all_detections.append(frame_dets)

    return all_detections


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------
def run_experiment(output_dir: str = "results") -> Dict:
    """Run detection simulation experiment and save results.

    Generates 300 frames of synthetic detections, applies NMS, and
    reports aggregate statistics.

    Args:
        output_dir: Directory to save CSV output.

    Returns:
        Dictionary of experiment metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)

    t0 = time.time()
    detections = generate_detections(
        num_frames=300, nms_threshold=0.45, use_soft_nms=False
    )
    elapsed = time.time() - t0

    # Flatten
    flat: List[Dict] = [d for frame in detections for d in frame]
    df = pd.DataFrame(flat)

    det_counts = [len(f) for f in detections]
    avg_dets = float(np.mean(det_counts))
    avg_conf = float(df["confidence"].mean()) if len(df) else 0.0

    # Per-class breakdown
    class_counts = df["class_label"].value_counts().to_dict() if len(df) else {}

    # Save CSV
    csv_path = os.path.join(output_dir, "detection_results.csv")
    df.to_csv(csv_path, index=False)

    results = {
        "num_frames": 300,
        "total_detections": len(df),
        "avg_detections_per_frame": round(avg_dets, 2),
        "avg_confidence": round(avg_conf, 4),
        "nms_threshold": 0.45,
        "class_distribution": class_counts,
        "runtime_s": round(elapsed, 3),
    }

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("  YOLO Detection Simulation — Gap 2: Heuristic Post-Processing")
    print("=" * 65)

    results = run_experiment("results")

    print(f"\n{'Metric':<30} {'Value':>15}")
    print("-" * 47)
    for k, v in results.items():
        if k == "class_distribution":
            print(f"{'class_distribution':<30}")
            for cls, cnt in v.items():
                print(f"  {cls:<28} {cnt:>15}")
        else:
            print(f"{k:<30} {str(v):>15}")
    print("-" * 47)
    print("Results saved to results/detection_results.csv")
