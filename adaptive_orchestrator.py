"""
adaptive_orchestrator.py — Scene Complexity Adaptive Orchestration
===================================================================
Research Gap Addressed: Gap 5 (No adaptive edge-cloud orchestration)
Paper Section: §4.2 Adaptive Orchestration

Computes scene complexity per frame from:
  - Object count (normalized)
  - Average box overlap (pairwise IoU)
  - Motion variance (deviation in trajectory speed)

Routes frames dynamically to Edge, Cloud, or Hybrid partitioning based on
scene complexity and fluctuating simulated network bandwidth.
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
# Helpers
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
# Orchestration Simulation
# ---------------------------------------------------------------------------
def run_experiment(output_dir: str = "results") -> Dict:
    """Simulates dynamic orchestration over 500 frames and compares against static baselines."""
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)
    rng = np.random.RandomState(42)

    num_frames = 500
    
    # 1. Generate object trajectories with fluctuating scene complexity
    # Object count is modeled as a sine wave + random fluctuations (peaks at mid-point)
    t = np.arange(num_frames)
    target_counts = (15 + 10 * np.sin(2 * np.pi * t / 250) + rng.normal(0, 2, size=num_frames)).astype(int)
    target_counts = np.clip(target_counts, 1, 35)
    
    # Generate boxes per frame
    frame_boxes: List[List[np.ndarray]] = []
    prev_centers: Dict[int, np.ndarray] = {}
    
    # Store historical centers for motion variance calculation
    displacement_history: List[float] = []

    for fid in range(num_frames):
        n_objs = target_counts[fid]
        boxes = []
        for i in range(n_objs):
            # Cluster boxes in dense parts of the video to create overlap
            if fid > 100 and fid < 350 and rng.random() > 0.4:
                # Dense cluster
                cx = rng.uniform(400, 1000)
                cy = rng.uniform(300, 700)
            else:
                cx = rng.uniform(100, 1820)
                cy = rng.uniform(100, 980)
                
            w = rng.uniform(40, 150)
            h = rng.uniform(40, 150)
            box = np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
            boxes.append(box)
        frame_boxes.append(boxes)

    # 2. Simulate Fluctuating Bandwidth (5 - 50 Mbps)
    # Sinusoidal swing with random noise
    bandwidth_mbps = 27.5 + 22.5 * np.cos(2 * np.pi * t / 150) + rng.normal(0, 1.5, size=num_frames)
    bandwidth_mbps = np.clip(bandwidth_mbps, 5.0, 50.0)

    # 3. Simulate Orchestration
    # Keep track of routing decisions: 0 = Edge-only, 1 = Hybrid, 2 = Cloud-only
    routing_decisions: List[int] = []
    complexity_scores: List[float] = []
    
    # Track latency for dynamic and static baselines
    latencies_dynamic: List[float] = []
    latencies_always_edge: List[float] = []
    latencies_always_cloud: List[float] = []
    
    # Previous centers dictionary for motion calculation
    prev_frame_centers: List[np.ndarray] = []

    for fid in range(num_frames):
        boxes = frame_boxes[fid]
        n_objs = len(boxes)
        
        # Calculate centers
        curr_centers = [np.array([(b[0]+b[2])/2, (b[1]+b[3])/2]) for b in boxes]
        
        # Object count complexity contribution
        cnt_score = min(1.0, n_objs / 30.0)
        
        # Overlap complexity contribution
        overlap_score = 0.0
        if n_objs > 1:
            ious = []
            for i in range(n_objs):
                for j in range(i + 1, n_objs):
                    ious.append(_iou(boxes[i], boxes[j]))
            overlap_score = float(np.mean(ious))
            
        # Motion variance contribution
        motion_score = 0.0
        if len(prev_frame_centers) > 0 and len(curr_centers) > 0:
            # Simple match to closest previous centers to get displacements
            displacements = []
            for c in curr_centers:
                dists = [np.linalg.norm(c - pc) for pc in prev_frame_centers]
                if dists:
                    displacements.append(min(dists))
            if displacements:
                motion_score = float(np.std(displacements))
                # Normalize motion variance to [0, 1] assuming max variance std is 50px
                motion_score = min(1.0, motion_score / 50.0)
                
        prev_frame_centers = curr_centers
        
        # Total scene complexity
        complexity = 0.4 * cnt_score + 0.35 * overlap_score + 0.25 * motion_score
        complexity = min(1.0, max(0.0, complexity))
        complexity_scores.append(complexity)
        
        bw = bandwidth_mbps[fid]
        
        # Decision Logic:
        # Lower complexity or lower bandwidth -> Route to Edge
        # High complexity and high bandwidth -> Route to Cloud
        # Otherwise -> Hybrid split
        if complexity < 0.3 or bw < 12.0:
            decision = 0  # Edge
        elif complexity > 0.65 and bw > 25.0:
            decision = 2  # Cloud
        else:
            decision = 1  # Hybrid
            
        routing_decisions.append(decision)
        
        # --- Simulate Latencies ---
        # Edge Latency Model:
        # Limited compute. Heavy penalty for high complexity (queueing delay)
        edge_lat = rng.uniform(3.0, 6.0) + (complexity ** 2) * 50.0
        
        # Cloud Latency Model:
        # Constant compute, but dependent on bandwidth for transfer (e.g. compression, image size)
        # Latency = RTT + data_size / bandwidth
        # Data size is proportional to number of objects / complexity
        data_size_bits = (1.5 + complexity * 3.5) * 1e6  # 1.5Mb to 5Mb
        transfer_lat = (data_size_bits / (bw * 1e6)) * 1000.0  # in ms
        cloud_lat = rng.uniform(8.0, 15.0) + transfer_lat
        
        # Hybrid Latency Model:
        # Part processed on edge, metadata (embeddings/coords) sent to cloud.
        # Transfer size is extremely small, but needs edge detection + cloud tracking
        hybrid_transfer_lat = (100e3 / (bw * 1e6)) * 1000.0  # 100kb metadata
        hybrid_lat = rng.uniform(3.0, 6.0) + rng.uniform(5.0, 10.0) + hybrid_transfer_lat
        
        latencies_always_edge.append(edge_lat)
        latencies_always_cloud.append(cloud_lat)
        
        if decision == 0:
            latencies_dynamic.append(edge_lat)
        elif decision == 2:
            latencies_dynamic.append(cloud_lat)
        else:
            latencies_dynamic.append(hybrid_lat)

    # Convert to numpy arrays for calculation
    l_dyn = np.array(latencies_dynamic)
    l_edge = np.array(latencies_always_edge)
    l_cloud = np.array(latencies_always_cloud)
    
    avg_dyn = float(np.mean(l_dyn))
    avg_edge = float(np.mean(l_edge))
    avg_cloud = float(np.mean(l_cloud))
    
    # Compute latency savings against static baselines
    savings_vs_edge = (avg_edge - avg_dyn) / avg_edge * 100.0
    savings_vs_cloud = (avg_cloud - avg_dyn) / avg_cloud * 100.0
    
    # Decisions ratio
    routing_decisions = np.array(routing_decisions)
    edge_ratio = float(np.mean(routing_decisions == 0))
    hybrid_ratio = float(np.mean(routing_decisions == 1))
    cloud_ratio = float(np.mean(routing_decisions == 2))

    # Save CSV
    df = pd.DataFrame({
        "frame_id": np.arange(num_frames),
        "complexity_score": complexity_scores,
        "bandwidth_mbps": bandwidth_mbps,
        "routing_decision": routing_decisions,
        "latency_dynamic": l_dyn,
        "latency_edge": l_edge,
        "latency_cloud": l_cloud
    })
    df.to_csv(os.path.join(output_dir, "orchestration_results.csv"), index=False)

    # Create Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, dpi=150)
    
    # Plot 1: Complexity vs Bandwidth
    axes[0].plot(complexity_scores, label="Scene Complexity", color="#d62728", lw=1.5)
    axes[0].set_ylabel("Complexity Score")
    axes[0].set_ylim(0, 1.1)
    ax0_twin = axes[0].twinx()
    ax0_twin.plot(bandwidth_mbps, label="Bandwidth (Mbps)", color="#1f77b4", lw=1.5, linestyle="--")
    ax0_twin.set_ylabel("Bandwidth (Mbps)")
    axes[0].set_title("Dynamic Environment States")
    
    # Merge legends
    lines1, labels1 = axes[0].get_legend_handles_labels()
    lines2, labels2 = ax0_twin.get_legend_handles_labels()
    axes[0].legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    
    # Plot 2: Routing Decisions
    # Color segments
    colors = ["#2ca02c" if d == 0 else ("#ff7f0e" if d == 1 else "#17becf") for d in routing_decisions]
    axes[1].scatter(np.arange(num_frames), routing_decisions, c=colors, s=15, alpha=0.8)
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_yticklabels(["Edge-only", "Hybrid Split", "Cloud-only"])
    axes[1].set_ylabel("Decision Path")
    axes[1].set_title("Adaptive Routing Decisions")
    
    # Plot 3: Latency Comparison
    axes[2].plot(l_edge, label="Always Edge", color="#2ca02c", alpha=0.4, lw=1)
    axes[2].plot(l_cloud, label="Always Cloud", color="#17becf", alpha=0.4, lw=1)
    axes[2].plot(l_dyn, label="Adaptive Dynamic", color="#d62728", lw=2)
    axes[2].set_xlabel("Frame ID")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_title("Latency Performance Comparison")
    axes[2].legend()
    axes[2].set_yscale("log") # log scale due to high spikes in static modes
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "orchestration_routing.png"))
    plt.close()

    return {
        "avg_latency_dynamic_ms": round(avg_dyn, 2),
        "avg_latency_edge_ms": round(avg_edge, 2),
        "avg_latency_cloud_ms": round(avg_cloud, 2),
        "latency_savings_vs_edge_pct": round(savings_vs_edge, 1),
        "latency_savings_vs_cloud_pct": round(savings_vs_cloud, 1),
        "ratio_edge_only": round(edge_ratio, 3),
        "ratio_hybrid": round(hybrid_ratio, 3),
        "ratio_cloud_only": round(cloud_ratio, 3)
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("  Adaptive Orchestrator — Gap 5: Edge-Cloud Orchestration")
    print("=" * 65)
    
    res = run_experiment("results")
    
    print(f"\n{'Metric':<35} {'Value':>15}")
    print("-" * 52)
    for k, v in res.items():
        print(f"{k:<35} {str(v):>15}")
    print("-" * 52)
    print("Results and plots saved to results/")
