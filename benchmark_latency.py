"""
benchmark_latency.py — Latency and Throughput Benchmarks
=========================================================
Research Gap Addressed: Gap 1 (No end-to-end latency benchmarks)
Paper Section: §4.1 Deployment Latency Analysis

Simulates three deployment modes (Edge-only, Cloud-only, Hybrid) and measures
end-to-end latency, frame processing rate (throughput in FPS), and the
trade-off between processing latency and tracking robustness (ID switch rate).
"""

import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Try to use seaborn style, fallback if not available
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("ggplot")

# ---------------------------------------------------------------------------
# Simple Hungarian Tracker (No filterpy dependency needed for this benchmark)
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


class FastBBoxTracker:
    """A light tracker for benchmarking, tracks box IDs by IoU proximity."""
    def __init__(self) -> None:
        self.tracks: Dict[int, np.ndarray] = {}
        self.next_id = 0
        self.id_switches = 0
        self.gt_to_track: Dict[int, int] = {}

    def update(self, detections: List[np.ndarray], gt_ids: List[int]) -> int:
        switches = 0
        new_tracks = {}
        matched_dets = set()
        
        for tid, tbox in self.tracks.items():
            best_idx = -1
            best_iou = 0.3
            for idx, dbox in enumerate(detections):
                if idx in matched_dets:
                    continue
                val = _iou(tbox, dbox)
                if val > best_iou:
                    best_iou = val
                    best_idx = idx
            
            if best_idx != -1:
                new_tracks[tid] = detections[best_idx]
                matched_dets.add(best_idx)
                # Check ID switch
                gt_id = gt_ids[best_idx]
                if gt_id in self.gt_to_track:
                    if self.gt_to_track[gt_id] != tid:
                        switches += 1
                self.gt_to_track[gt_id] = tid
        
        # New tracks
        for idx, dbox in enumerate(detections):
            if idx not in matched_dets:
                self.next_id += 1
                new_tracks[self.next_id] = dbox
                gt_id = gt_ids[idx]
                self.gt_to_track[gt_id] = self.next_id
                
        self.tracks = new_tracks
        self.id_switches += switches
        return switches


# ---------------------------------------------------------------------------
# Latency Simulation
# ---------------------------------------------------------------------------
def run_experiment(output_dir: str = "results") -> Dict:
    """Simulates edge, cloud, and hybrid deployment modes across 500 frames."""
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)
    rng = np.random.RandomState(42)
    
    num_frames = 500
    
    # Pre-generate synthetic ground truth trajectories (up to 25 objects)
    num_objects = 25
    gt_boxes: List[List[np.ndarray]] = [[] for _ in range(num_frames)]
    gt_ids: List[List[int]] = [[] for _ in range(num_frames)]
    
    # Active windows for objects
    obj_info = []
    for obj_id in range(num_objects):
        start = rng.randint(0, num_frames // 4)
        end = rng.randint(3 * num_frames // 4, num_frames)
        x = rng.uniform(100, 1700)
        y = rng.uniform(100, 900)
        vx = rng.uniform(-4, 4)
        vy = rng.uniform(-3, 3)
        w, h = rng.uniform(40, 150), rng.uniform(40, 150)
        obj_info.append((obj_id, start, end, x, y, vx, vy, w, h))
        
    for fid in range(num_frames):
        for obj_id, start, end, x, y, vx, vy, w, h in obj_info:
            if start <= fid < end:
                cx = x + vx * (fid - start) + rng.normal(0, 2)
                cy = y + vy * (fid - start) + rng.normal(0, 2)
                cx = np.clip(cx, w, 1920 - w)
                cy = np.clip(cy, h, 1080 - h)
                bbox = np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
                gt_boxes[fid].append(bbox)
                gt_ids[fid].append(obj_id)

    # Dictionary to store performance results
    results = {}
    modes = ["edge_only", "cloud_only", "hybrid"]
    per_frame_latency: Dict[str, List[float]] = {m: [] for m in modes}
    total_switches: Dict[str, int] = {m: 0 for m in modes}
    
    for mode in modes:
        tracker = FastBBoxTracker()
        
        for fid in range(num_frames):
            raw_dets = gt_boxes[fid]
            raw_ids = gt_ids[fid]
            n_objects = len(raw_dets)
            
            # 1. Detection processing delay
            if mode == "edge_only":
                # Edge: restricted compute power, processes max 8 objects
                proc_dets = raw_dets[:8]
                proc_ids = raw_ids[:8]
                inference_delay = rng.uniform(2.0, 5.0)
                network_delay = 0.0
            elif mode == "cloud_only":
                # Cloud: unlimited compute, but network RTT penalty
                proc_dets = raw_dets
                proc_ids = raw_ids
                inference_delay = rng.uniform(5.0, 15.0)
                network_delay = rng.uniform(20.0, 80.0)
            else:  # hybrid
                # Compute frame scene complexity
                # Based on object count and overlap (average pairwise IoU)
                overlap = 0.0
                if n_objects > 1:
                    ious = []
                    for i in range(n_objects):
                        for j in range(i + 1, n_objects):
                            ious.append(_iou(raw_dets[i], raw_dets[j]))
                    overlap = float(np.mean(ious))
                complexity = min(1.0, n_objects / 20.0 + overlap * 2.0)
                
                # Dynamic routing decision
                if complexity < 0.5:
                    # Route to edge
                    proc_dets = raw_dets[:8]
                    proc_ids = raw_ids[:8]
                    inference_delay = rng.uniform(2.0, 5.0)
                    network_delay = 0.0
                else:
                    # Route to cloud
                    proc_dets = raw_dets
                    proc_ids = raw_ids
                    inference_delay = rng.uniform(5.0, 15.0)
                    network_delay = rng.uniform(20.0, 80.0)
            
            # Tracker updates
            # Simulate that higher latency increases miss rate / error rate (leads to ID switches)
            total_delay = inference_delay + network_delay
            
            # Artificially drop detections for tracking to simulate network jitter / outdated data
            if total_delay > 40.0 and len(proc_dets) > 0:
                # drop a detection with probability based on latency
                drop_prob = min(0.3, (total_delay - 40.0) / 100.0)
                keep_indices = [i for i in range(len(proc_dets)) if rng.random() > drop_prob]
                proc_dets = [proc_dets[i] for i in keep_indices]
                proc_ids = [proc_ids[i] for i in keep_indices]
                
            switches = tracker.update(proc_dets, proc_ids)
            per_frame_latency[mode].append(total_delay)
            
        total_switches[mode] = tracker.id_switches

    # Calculate metrics
    summary_data = []
    for mode in modes:
        lats = per_frame_latency[mode]
        mean_l = float(np.mean(lats))
        p50 = float(np.percentile(lats, 50))
        p95 = float(np.percentile(lats, 95))
        p99 = float(np.percentile(lats, 99))
        fps = 1000.0 / mean_l
        sw = total_switches[mode]
        
        results[mode] = {
            "mean_latency_ms": round(mean_l, 2),
            "p50_latency_ms": round(p50, 2),
            "p95_latency_ms": round(p95, 2),
            "p99_latency_ms": round(p99, 2),
            "throughput_fps": round(fps, 1),
            "id_switches": sw,
        }
        summary_data.append({
            "Mode": mode,
            "Mean Latency (ms)": mean_l,
            "P50 Latency (ms)": p50,
            "P95 Latency (ms)": p95,
            "P99 Latency (ms)": p99,
            "Throughput (FPS)": fps,
            "ID Switches": sw
        })
        
    df = pd.DataFrame(summary_data)
    df.to_csv(os.path.join(output_dir, "benchmark_results.csv"), index=False)

    # ---------------------------------------------------------------------------
    # Plot Generation
    # ---------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)
    
    # Plot 1: Latency Distribution
    for mode in modes:
        axes[0].hist(per_frame_latency[mode], bins=30, alpha=0.6, label=mode)
    axes[0].set_title("End-to-End Latency Distribution")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Frame Count")
    axes[0].legend()
    
    # Plot 2: Throughput (FPS) Comparison
    fps_vals = [results[m]["throughput_fps"] for m in modes]
    axes[1].bar(modes, fps_vals, color=["#1f77b4", "#ff7f0e", "#2ca02c"], alpha=0.8)
    axes[1].set_title("Throughput Comparison (FPS)")
    axes[1].set_ylabel("Frames Per Second")
    for i, v in enumerate(fps_vals):
        axes[1].text(i, v + 2, f"{v:.1f}", ha="center", fontweight="bold")
        
    # Plot 3: Latency vs ID Switches Trade-off
    lat_vals = [results[m]["mean_latency_ms"] for m in modes]
    sw_vals = [results[m]["id_switches"] for m in modes]
    axes[2].scatter(lat_vals, sw_vals, s=150, c=["#1f77b4", "#ff7f0e", "#2ca02c"], marker="o", edgecolors="black", zorder=3)
    for i, mode in enumerate(modes):
        axes[2].text(lat_vals[i] + 2, sw_vals[i] + 1, mode, fontsize=10, fontweight="bold")
    axes[2].set_title("Latency vs. ID Switches Trade-off")
    axes[2].set_xlabel("Mean Latency (ms)")
    axes[2].set_ylabel("Total ID Switches")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "latency_benchmark.png")
    plt.savefig(plot_path)
    plt.close()
    
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("  Latency Benchmark — Gap 1: End-to-End Latency Benchmarks")
    print("=" * 65)
    
    res = run_experiment("results")
    
    for mode, metrics in res.items():
        print(f"\nMode: {mode.upper()}")
        print("-" * 30)
        for k, v in metrics.items():
            print(f"  {k:<20} {v:>8}")
    print("-" * 30)
    print("Results and plots saved to results/")
