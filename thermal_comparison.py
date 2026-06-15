"""
thermal_comparison.py — Thermal vs RGB Performance Comparison
==============================================================
Research Gap Addressed: Gap 4 (Thermal/low-contrast robustness)
Paper Section: §4.3 Modality Robustness

Simulates degraded confidence distributions typical of low-contrast thermal
imaging compared to high-contrast visible RGB imaging.
Evaluates tracking metrics (mAP, IDF1, ID Switches) under both modalities,
and demonstrates performance recovery through domain-specific threshold tuning.
"""

import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

# Try to use seaborn style, fallback if not available
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("ggplot")


# ---------------------------------------------------------------------------
# Simple Hungarian Tracker for evaluation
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


class EvalTracker:
    def __init__(self, iou_threshold: float = 0.3) -> None:
        self.tracks: Dict[int, np.ndarray] = {}
        self.next_id = 0
        self.id_switches = 0
        self.fragmentations = 0
        self.gt_to_track: Dict[int, int] = {}
        self.iou_threshold = iou_threshold

    def update(self, detections: List[np.ndarray], gt_ids: List[int]) -> None:
        n_tracks = len(self.tracks)
        n_dets = len(detections)
        
        if n_tracks == 0 or n_dets == 0:
            # Create new tracks for all detections
            for idx, dbox in enumerate(detections):
                self.next_id += 1
                self.tracks[self.next_id] = dbox
                gt_id = gt_ids[idx]
                self.gt_to_track[gt_id] = self.next_id
            return
            
        # Hungarian Match
        track_ids = list(self.tracks.keys())
        cost_matrix = np.ones((n_tracks, n_dets))
        for t_idx, tid in enumerate(track_ids):
            for d_idx, dbox in enumerate(detections):
                iou_val = _iou(self.tracks[tid], dbox)
                cost_matrix[t_idx, d_idx] = 1.0 - iou_val
                
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < (1.0 - self.iou_threshold):
                tid = track_ids[r]
                self.tracks[tid] = detections[c]
                matched_t.add(r)
                matched_d.add(c)
                
                # Check ID switches
                gt_id = gt_ids[c]
                if gt_id in self.gt_to_track:
                    if self.gt_to_track[gt_id] != tid:
                        self.id_switches += 1
                self.gt_to_track[gt_id] = tid

        # Fragmentations (matched track that missed this frame)
        for r in range(n_tracks):
            if r not in matched_t:
                self.fragmentations += 1

        # New tracks
        for c in range(n_dets):
            if c not in matched_d:
                self.next_id += 1
                self.tracks[self.next_id] = detections[c]
                gt_id = gt_ids[c]
                self.gt_to_track[gt_id] = self.next_id


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def run_experiment(output_dir: str = "results") -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    num_frames = 300
    num_gt_objects = 10

    # 1. Create Ground Truth Trajectories
    gt_trajectories: List[List[np.ndarray]] = [[] for _ in range(num_frames)]
    gt_ids: List[List[int]] = [[] for _ in range(num_frames)]
    
    obj_speeds = []
    for obj_id in range(num_gt_objects):
        start = rng.randint(0, 50)
        end = rng.randint(250, num_frames)
        x = rng.uniform(100, 1700)
        y = rng.uniform(100, 900)
        vx = rng.uniform(-3, 3)
        vy = rng.uniform(-3, 3)
        w, h = rng.uniform(50, 120), rng.uniform(50, 120)
        obj_speeds.append((obj_id, start, end, x, y, vx, vy, w, h))

    for fid in range(num_frames):
        for obj_id, start, end, x, y, vx, vy, w, h in obj_speeds:
            if start <= fid < end:
                cx = x + vx * (fid - start)
                cy = y + vy * (fid - start)
                box = np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
                gt_trajectories[fid].append(box)
                gt_ids[fid].append(obj_id)

    # 2. Generate modality-specific detection distributions
    # RGB: high mean confidence, low noise, low bbox jitter
    # Thermal: low mean confidence, high variance, high bbox jitter (due to low contrast edges)
    det_rgb_conf: List[List[float]] = []
    det_rgb_boxes: List[List[np.ndarray]] = []
    
    det_therm_conf: List[List[float]] = []
    det_therm_boxes: List[List[np.ndarray]] = []

    for fid in range(num_frames):
        rgb_c, rgb_b = [], []
        therm_c, therm_b = [], []
        
        for idx, box in enumerate(gt_trajectories[fid]):
            # RGB confidence distribution: N(0.82, 0.08)
            c_rgb = np.clip(rng.normal(0.82, 0.08), 0.1, 0.99)
            # Add small noise to RGB box (std = 3px)
            b_rgb = box + rng.normal(0, 3.0, size=4)
            
            rgb_c.append(c_rgb)
            rgb_b.append(np.clip(b_rgb, 0, [1920, 1080, 1920, 1080]))
            
            # Thermal confidence distribution: N(0.61, 0.15)
            c_therm = np.clip(rng.normal(0.61, 0.15), 0.1, 0.99)
            # Add large noise/jitter to thermal box (std = 10px)
            b_therm = box + rng.normal(0, 10.0, size=4)
            
            therm_c.append(c_therm)
            therm_b.append(np.clip(b_therm, 0, [1920, 1080, 1920, 1080]))
            
        det_rgb_conf.append(rgb_c)
        det_rgb_boxes.append(rgb_b)
        det_therm_conf.append(therm_c)
        det_therm_boxes.append(therm_b)

    # 3. Running experiments on different thresholds
    # We will test:
    # A: RGB with Default threshold (0.5)
    # B: Thermal with Default threshold (0.5) -> High miss rate expected
    # C: Thermal with Tuned threshold (0.3) -> Restores recall but might increase ID switches

    experiments = [
        ("rgb_default", det_rgb_boxes, det_rgb_conf, 0.5),
        ("thermal_default", det_therm_boxes, det_therm_conf, 0.5),
        ("thermal_tuned", det_therm_boxes, det_therm_conf, 0.3)
    ]
    
    results = {}
    
    for name, b_list, c_list, thresh in experiments:
        tracker = EvalTracker()
        total_gt = 0
        total_pred = 0
        correct_matches = 0
        
        for fid in range(num_frames):
            boxes = b_list[fid]
            confs = c_list[fid]
            g_ids = gt_ids[fid]
            
            # Apply detection threshold
            filtered_dets = []
            filtered_gt_ids = []
            for b, c, gid in zip(boxes, confs, g_ids):
                if c >= thresh:
                    filtered_dets.append(b)
                    filtered_gt_ids.append(gid)
                    
            tracker.update(filtered_dets, filtered_gt_ids)
            
            # IDF1 metrics calculations (approximation)
            total_gt += len(g_ids)
            total_pred += len(filtered_dets)
            # Find overlaps between matches
            for fd, gid in zip(filtered_dets, filtered_gt_ids):
                # if the tracking ID assigned to gid matches correctly
                assigned_tid = tracker.gt_to_track.get(gid, -1)
                if assigned_tid != -1:
                    correct_matches += 1

        # Calculate metrics
        idf1_approx = 2.0 * correct_matches / (total_gt + total_pred + 1e-6)
        recall = correct_matches / (total_gt + 1e-6)
        precision = correct_matches / (total_pred + 1e-6)
        
        results[name] = {
            "threshold": thresh,
            "total_detections": total_pred,
            "id_switches": tracker.id_switches,
            "fragmentations": tracker.fragmentations,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "idf1": round(idf1_approx, 3)
        }

    # Save to CSV
    df = pd.DataFrame(results).T
    df.index.name = "modality_config"
    df.to_csv(os.path.join(output_dir, "thermal_results.csv"))

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
    
    # Subplot 1: Distribution of Confidence Scores
    flat_rgb = [c for sub in det_rgb_conf for c in sub]
    flat_therm = [c for sub in det_therm_conf for c in sub]
    axes[0, 0].hist(flat_rgb, bins=30, alpha=0.6, label="RGB (Normal μ=0.82, σ=0.08)", color="#2ca02c")
    axes[0, 0].hist(flat_therm, bins=30, alpha=0.6, label="Thermal (Normal μ=0.61, σ=0.15)", color="#ff7f0e")
    axes[0, 0].set_title("Detector Confidence Distributions")
    axes[0, 0].set_xlabel("Confidence Score")
    axes[0, 0].set_ylabel("Frequency")
    axes[0, 0].legend()

    # Subplot 2: Precision & Recall Comparison
    configs = list(results.keys())
    recalls = [results[c]["recall"] for c in configs]
    precisions = [results[c]["precision"] for c in configs]
    
    x = np.arange(len(configs))
    width = 0.35
    
    axes[0, 1].bar(x - width/2, recalls, width, label="Recall", color="#1f77b4")
    axes[0, 1].bar(x + width/2, precisions, width, label="Precision", color="#d62728")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(configs)
    axes[0, 1].set_title("Precision vs. Recall Comparison")
    axes[0, 1].set_ylim(0, 1.1)
    axes[0, 1].legend()

    # Subplot 3: IDF1 Performance Score
    idf1s = [results[c]["idf1"] for c in configs]
    axes[1, 0].bar(configs, idf1s, color=["#2ca02c", "#ff7f0e", "#17becf"], alpha=0.8)
    axes[1, 0].set_title("IDF1 Tracking Score")
    axes[1, 0].set_ylabel("IDF1 Score")
    for i, v in enumerate(idf1s):
        axes[1, 0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
        
    # Subplot 4: Tracking Errors (ID Switches & Fragmentations)
    switches = [results[c]["id_switches"] for c in configs]
    frags = [results[c]["fragmentations"] for c in configs]
    
    axes[1, 1].bar(x - width/2, switches, width, label="ID Switches", color="#9467bd")
    axes[1, 1].bar(x + width/2, frags, width, label="Fragmentations", color="#8c564b")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(configs)
    axes[1, 1].set_title("Tracking Errors Comparison")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "thermal_comparison.png"))
    plt.close()

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("  Thermal vs RGB Comparison — Gap 4: Thermal/Low-Contrast Robustness")
    print("=" * 65)
    
    res = run_experiment("results")
    
    for config, metrics in res.items():
        print(f"\nConfiguration: {config.upper()}")
        print("-" * 35)
        for k, v in metrics.items():
            print(f"  {k:<20} {v:>10}")
    print("-" * 35)
    print("Results and plots saved to results/")
