"""
nms_comparison.py — NMS vs NMS-Free Suppression Comparison
==========================================================
Research Gap Addressed: Gap 2 (Reliance on heuristic post-processing)
Paper Section: §4.4 Post-Processing Analysis

Evaluates standard NMS (hard thresholding), soft-NMS (Gaussian decay), and a
learned density-based score re-weighting suppression proxy. Compares performance
on crowded scenes in terms of True Positive retention, False Positive rate, and
downstream tracking stability (ID switches).
"""

import os
import time
from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Try to use seaborn style, fallback if not available
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("ggplot")


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------
def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Suppression Methods
# ---------------------------------------------------------------------------
def standard_nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> List[int]:
    """Greedy Non-Maximum Suppression with hard IoU thresholding."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        remaining = order[1:]
        ious = np.array([_iou(boxes[i], boxes[j]) for j in remaining])
        order = remaining[ious <= threshold]
    return keep


def soft_nms(boxes: np.ndarray, scores: np.ndarray, sigma: float = 0.5, score_threshold: float = 0.1) -> List[int]:
    """Soft NMS using Gaussian penalty decay."""
    if len(boxes) == 0:
        return []
    
    n = len(boxes)
    scores_copy = scores.copy()
    keep = []
    
    # Process box selection iteratively
    indices = list(range(n))
    while len(indices) > 0:
        # Get highest scoring index
        max_idx = indices[np.argmax(scores_copy[indices])]
        keep.append(max_idx)
        indices.remove(max_idx)
        
        # Decay overlap scores
        to_remove = []
        for idx in indices:
            overlap = _iou(boxes[max_idx], boxes[idx])
            scores_copy[idx] *= np.exp(-(overlap ** 2) / sigma)
            if scores_copy[idx] < score_threshold:
                to_remove.append(idx)
        for idx in to_remove:
            indices.remove(idx)
            
    return keep


def learned_suppression_proxy(boxes: np.ndarray, scores: np.ndarray, nms_threshold: float = 0.45) -> List[int]:
    """Density-aware score re-weighting proxy for learned suppression.

    Re-weights scores based on local density (number of overlapping neighbors)
    to prevent suppressing true positives in crowded crowds, then applies standard NMS.
    """
    if len(boxes) == 0:
        return []
    
    n = len(boxes)
    reweighted_scores = scores.copy()
    
    for i in range(n):
        # Count overlapping boxes
        overlap_count = 0
        for j in range(n):
            if i != j and _iou(boxes[i], boxes[j]) > 0.35:
                overlap_count += 1
        # Apply local density scaling factor (mild discount rather than hard suppression)
        # Prevents heavy suppression of adjacent objects in clusters
        reweighted_scores[i] = reweighted_scores[i] * (1.0 - 0.08 * min(5, overlap_count))
        
    return standard_nms(boxes, reweighted_scores, nms_threshold)


# ---------------------------------------------------------------------------
# Simple Hungarian Tracker for Downstream Tracking Stability Evaluation
# ---------------------------------------------------------------------------
class SimpleStabilityTracker:
    def __init__(self, iou_thresh: float = 0.25) -> None:
        self.tracks: Dict[int, np.ndarray] = {}
        self.next_id = 0
        self.id_switches = 0
        self.gt_to_track: Dict[int, int] = {}
        self.iou_thresh = iou_thresh

    def update(self, detections: List[np.ndarray], gt_ids: List[int]) -> None:
        n_tracks = len(self.tracks)
        n_dets = len(detections)
        
        if n_tracks == 0 or n_dets == 0:
            for idx, dbox in enumerate(detections):
                self.next_id += 1
                self.tracks[self.next_id] = dbox
                self.gt_to_track[gt_ids[idx]] = self.next_id
            return
            
        from scipy.optimize import linear_sum_assignment
        track_ids = list(self.tracks.keys())
        cost_matrix = np.ones((n_tracks, n_dets))
        for t_idx, tid in enumerate(track_ids):
            for d_idx, dbox in enumerate(detections):
                cost_matrix[t_idx, d_idx] = 1.0 - _iou(self.tracks[tid], dbox)
                
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < (1.0 - self.iou_thresh):
                tid = track_ids[r]
                self.tracks[tid] = detections[c]
                matched_t.add(r)
                matched_d.add(c)
                
                gt_id = gt_ids[c]
                if gt_id in self.gt_to_track:
                    if self.gt_to_track[gt_id] != tid:
                        self.id_switches += 1
                self.gt_to_track[gt_id] = tid
                
        for c in range(n_dets):
            if c not in matched_d:
                self.next_id += 1
                self.tracks[self.next_id] = detections[c]
                self.gt_to_track[gt_ids[c]] = self.next_id


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def run_experiment(output_dir: str = "results") -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    num_frames = 200
    
    # Pre-generate cluster centers (representing 6 dense moving groups)
    num_clusters = 6
    cluster_centers = []
    for c in range(num_clusters):
        cx = rng.uniform(200, 1700)
        cy = rng.uniform(200, 800)
        vx = rng.uniform(-2, 2)
        vy = rng.uniform(-2, 2)
        cluster_centers.append([cx, cy, vx, vy])
        
    # We will track stability over 100 frames
    stability_frames = 100
    
    methods = [
        "nms_0.3",
        "nms_0.45",
        "nms_0.6",
        "soft_nms",
        "learned_supp_proxy"
    ]
    
    # Store aggregated metrics
    results: Dict[str, Dict] = {m: {"tp": 0, "fp": 0, "total": 0, "id_switches": 0} for m in methods}
    trackers = {m: SimpleStabilityTracker() for m in methods}

    for fid in range(num_frames):
        # 1. Update cluster positions
        for c in range(num_clusters):
            cluster_centers[c][0] += cluster_centers[c][2]
            cluster_centers[c][1] += cluster_centers[c][3]
            # Clip centers inside frame boundaries
            cluster_centers[c][0] = np.clip(cluster_centers[c][0], 100, 1820)
            cluster_centers[c][1] = np.clip(cluster_centers[c][1], 100, 980)
            
        # 2. Generate overlapping detections around cluster centers
        # Ground Truth targets (1 target at each cluster center)
        gt_boxes = []
        gt_ids = []
        
        # Raw detections (including multiple overlapping false positives and double detections)
        raw_boxes = []
        raw_scores = []
        raw_gt_association = [] # map raw box to its GT object index
        
        for c in range(num_clusters):
            cx, cy = cluster_centers[c][0], cluster_centers[c][1]
            gt_w, gt_h = 80, 120
            gt_box = np.array([cx - gt_w/2, cy - gt_h/2, cx + gt_w/2, cy + gt_h/2])
            gt_boxes.append(gt_box)
            gt_ids.append(c)
            
            # Generate 5-8 overlapping boxes per cluster center to simulate high-density crowd
            num_dets_in_cluster = rng.randint(5, 9)
            for j in range(num_dets_in_cluster):
                # Offset width/height & center coordinates
                w = gt_w * rng.uniform(0.8, 1.2)
                h = gt_h * rng.uniform(0.8, 1.2)
                off_x = rng.normal(0, 12.0)
                off_y = rng.normal(0, 12.0)
                box = np.array([cx + off_x - w/2, cy + off_y - h/2, cx + off_x + w/2, cy + off_y + h/2])
                
                # Confidence score (high confidence near center, lower away)
                dist = np.sqrt(off_x**2 + off_y**2)
                base_score = 0.9 if dist < 10 else (0.7 if dist < 25 else 0.5)
                score = np.clip(rng.normal(base_score, 0.1), 0.1, 0.99)
                
                raw_boxes.append(box)
                raw_scores.append(score)
                raw_gt_association.append(c)

        raw_boxes_np = np.array(raw_boxes)
        raw_scores_np = np.array(raw_scores)
        
        # 3. Apply each suppression method
        for m in methods:
            if m == "nms_0.3":
                keep_idx = standard_nms(raw_boxes_np, raw_scores_np, 0.3)
            elif m == "nms_0.45":
                keep_idx = standard_nms(raw_boxes_np, raw_scores_np, 0.45)
            elif m == "nms_0.6":
                keep_idx = standard_nms(raw_boxes_np, raw_scores_np, 0.6)
            elif m == "soft_nms":
                keep_idx = soft_nms(raw_boxes_np, raw_scores_np, sigma=0.5, score_threshold=0.25)
            else:  # learned_supp_proxy
                keep_idx = learned_suppression_proxy(raw_boxes_np, raw_scores_np, nms_threshold=0.45)
                
            kept_boxes = raw_boxes_np[keep_idx]
            kept_gt_ids = [raw_gt_association[idx] for idx in keep_idx]
            
            # Evaluate Suppression Metrics: True Positive vs False Positive
            # True Positive (TP): keeps at least one box with IoU > 0.5 with each GT target
            # False Positive (FP): redundant boxes or boxes that don't match any GT target
            matched_gts: Set[int] = set()
            tps_count = 0
            fps_count = 0
            
            for kb, kgid in zip(kept_boxes, kept_gt_ids):
                gt_box = gt_boxes[kgid]
                val_iou = _iou(kb, gt_box)
                if val_iou > 0.5 and kgid not in matched_gts:
                    tps_count += 1
                    matched_gts.add(kgid)
                else:
                    fps_count += 1
                    
            results[m]["tp"] += tps_count
            results[m]["fp"] += fps_count
            results[m]["total"] += len(kept_boxes)
            
            # 4. Downstream Tracking Stability Evaluation (run for first 100 frames)
            if fid < stability_frames:
                trackers[m].update(kept_boxes.tolist(), kept_gt_ids)

    # Compile Final Stats
    final_metrics = {}
    summary_data = []
    
    for m in methods:
        total_retained = results[m]["total"]
        tp_rate = results[m]["tp"] / (num_frames * num_clusters) # how many of the true objects did we manage to preserve?
        fp_ratio = results[m]["fp"] / (total_retained + 1e-6) # fraction of kept detections that are redundant
        id_switches = trackers[m].id_switches
        
        final_metrics[m] = {
            "tp_recall_rate": round(tp_rate, 3),
            "fp_redundancy_ratio": round(fp_ratio, 3),
            "total_retained_detections": total_retained,
            "downstream_id_switches": id_switches
        }
        summary_data.append({
            "Method": m,
            "Recall (TP Rate)": tp_rate,
            "FP Ratio": fp_ratio,
            "Retained Count": total_retained,
            "ID Switches": id_switches
        })

    # Save to CSV
    df = pd.DataFrame(summary_data)
    df.to_csv(os.path.join(output_dir, "nms_results.csv"), index=False)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    
    # Subplot 1: TP Rate (Recall) Comparison
    tp_rates = [final_metrics[m]["tp_recall_rate"] for m in methods]
    axes[0, 0].bar(methods, tp_rates, color="#2ca02c", alpha=0.8)
    axes[0, 0].set_title("True Positive Recall Rate")
    axes[0, 0].set_ylabel("Recall Rate")
    axes[0, 0].set_ylim(0, 1.1)
    for i, v in enumerate(tp_rates):
        axes[0, 0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

    # Subplot 2: FP Ratio (Redundant Detections)
    fp_ratios = [final_metrics[m]["fp_redundancy_ratio"] for m in methods]
    axes[0, 1].bar(methods, fp_ratios, color="#d62728", alpha=0.8)
    axes[0, 1].set_title("Redundancy Ratio (False Positive Rate)")
    axes[0, 1].set_ylabel("FP / Total Kept")
    axes[0, 1].set_ylim(0, 1.1)
    for i, v in enumerate(fp_ratios):
        axes[0, 1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

    # Subplot 3: Total Retained Detections Count
    retained_counts = [final_metrics[m]["total_retained_detections"] for m in methods]
    axes[1, 0].bar(methods, retained_counts, color="#1f77b4", alpha=0.8)
    axes[1, 0].set_title("Total Retained Detections Count")
    axes[1, 0].set_ylabel("Count")
    for i, v in enumerate(retained_counts):
        axes[1, 0].text(i, v + 100, f"{v}", ha="center", fontweight="bold")

    # Subplot 4: Tracking Stability (Downstream ID Switches)
    switches = [final_metrics[m]["downstream_id_switches"] for m in methods]
    axes[1, 1].bar(methods, switches, color="#9467bd", alpha=0.8)
    axes[1, 1].set_title("Downstream Tracking Stability")
    axes[1, 1].set_ylabel("Total ID Switches (100 Frames)")
    for i, v in enumerate(switches):
        axes[1, 1].text(i, v + 0.5, f"{v}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "nms_comparison.png"))
    plt.close()

    return final_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("  NMS Comparison — Gap 2: Heuristic Post-Processing")
    print("=" * 65)
    
    res = run_experiment("results")
    
    for method, metrics in res.items():
        print(f"\nMethod: {method.upper()}")
        print("-" * 35)
        for k, v in metrics.items():
            print(f"  {k:<30} {v:>10}")
    print("-" * 35)
    print("Results and plots saved to results/")
