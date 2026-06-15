"""
dashboard.py — Master Orchestration Script and Results Dashboard
================================================================
Research Gap Addressed: System-level evaluation and consolidation
Paper Section: §5 Consolidated Results

Runs all simulation scripts sequentially, collects all generated metrics,
creates a unified summary table, outputs consolidated results to the console,
and saves a consolidated results CSV file.
"""

import os
import time
from typing import Dict, List

import pandas as pd

# Import experiment runners from individual modules
import simulate_detection
import simulate_tracking
import benchmark_latency
import adaptive_orchestrator
import thermal_comparison
import nms_comparison
import cross_domain_benchmark


def run_all(output_dir: str = "results") -> None:
    """Orchestrates all experiments, saves summaries, and prints results."""
    print("=" * 70)
    print("        CLOUD-BASED VIDEO ANALYTICS SIMULATION & BENCHMARK SUITE")
    print("=" * 70)
    print(f"Output directory: {output_dir}\n")

    os.makedirs(output_dir, exist_ok=True)
    t_start = time.time()
    
    summary_rows: List[Dict] = []
    
    # --- 1. Detection Simulation ---
    print("\n[1/7] Running Detection Simulation...")
    try:
        det_res = simulate_detection.run_experiment(output_dir)
        summary_rows.append({"Experiment": "Detection Simulation", "Metric": "Total Detections Generated", "Value": str(det_res["total_detections"])})
        summary_rows.append({"Experiment": "Detection Simulation", "Metric": "Avg Detections per Frame", "Value": str(det_res["avg_detections_per_frame"])})
        summary_rows.append({"Experiment": "Detection Simulation", "Metric": "Avg Confidence", "Value": str(det_res["avg_confidence"])})
        print("Done.")
    except Exception as e:
        print(f"Error running Detection Simulation: {e}")

    # --- 2. Tracking Simulation ---
    print("\n[2/7] Running Tracking Simulation...")
    try:
        track_res = simulate_tracking.run_experiment(output_dir)
        summary_rows.append({"Experiment": "Tracking Simulation", "Metric": "Total Confirmed Tracks", "Value": str(track_res["confirmed_tracks"])})
        summary_rows.append({"Experiment": "Tracking Simulation", "Metric": "Total ID Switches", "Value": str(track_res["id_switches"])})
        summary_rows.append({"Experiment": "Tracking Simulation", "Metric": "Total Fragmentations", "Value": str(track_res["fragmentations"])})
        summary_rows.append({"Experiment": "Tracking Simulation", "Metric": "Avg Track Length (Frames)", "Value": str(track_res["avg_track_length"])})
        print("Done.")
    except Exception as e:
        print(f"Error running Tracking Simulation: {e}")

    # --- 3. Latency Benchmark ---
    print("\n[3/7] Running Latency Benchmarks...")
    try:
        lat_res = benchmark_latency.run_experiment(output_dir)
        for mode in ["edge_only", "cloud_only", "hybrid"]:
            res_mode = lat_res[mode]
            summary_rows.append({"Experiment": f"Latency Benchmark ({mode})", "Metric": "Mean Latency (ms)", "Value": str(res_mode["mean_latency_ms"])})
            summary_rows.append({"Experiment": f"Latency Benchmark ({mode})", "Metric": "Throughput (FPS)", "Value": str(res_mode["throughput_fps"])})
            summary_rows.append({"Experiment": f"Latency Benchmark ({mode})", "Metric": "ID Switches", "Value": str(res_mode["id_switches"])})
        print("Done.")
    except Exception as e:
        print(f"Error running Latency Benchmark: {e}")

    # --- 4. Scene Complexity Adaptive Orchestration ---
    print("\n[4/7] Running Scene Complexity Adaptive Orchestration...")
    try:
        orch_res = adaptive_orchestrator.run_experiment(output_dir)
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Avg Latency Dynamic (ms)", "Value": str(orch_res["avg_latency_dynamic_ms"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Avg Latency Always-Edge (ms)", "Value": str(orch_res["avg_latency_edge_ms"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Avg Latency Always-Cloud (ms)", "Value": str(orch_res["avg_latency_cloud_ms"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Latency Savings vs Always-Edge (%)", "Value": str(orch_res["latency_savings_vs_edge_pct"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Latency Savings vs Always-Cloud (%)", "Value": str(orch_res["latency_savings_vs_cloud_pct"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Edge Routing Ratio", "Value": str(orch_res["ratio_edge_only"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Hybrid Routing Ratio", "Value": str(orch_res["ratio_hybrid"])})
        summary_rows.append({"Experiment": "Adaptive Orchestration", "Metric": "Cloud Routing Ratio", "Value": str(orch_res["ratio_cloud_only"])})
        print("Done.")
    except Exception as e:
        print(f"Error running Adaptive Orchestration: {e}")

    # --- 5. Thermal vs RGB Performance Comparison ---
    print("\n[5/7] Running Thermal vs RGB Performance Comparison...")
    try:
        therm_res = thermal_comparison.run_experiment(output_dir)
        for config in ["rgb_default", "thermal_default", "thermal_tuned"]:
            cfg_res = therm_res[config]
            summary_rows.append({"Experiment": f"Thermal vs RGB ({config})", "Metric": "Precision", "Value": str(cfg_res["precision"])})
            summary_rows.append({"Experiment": f"Thermal vs RGB ({config})", "Metric": "Recall", "Value": str(cfg_res["recall"])})
            summary_rows.append({"Experiment": f"Thermal vs RGB ({config})", "Metric": "IDF1 Score", "Value": str(cfg_res["idf1"])})
            summary_rows.append({"Experiment": f"Thermal vs RGB ({config})", "Metric": "ID Switches", "Value": str(cfg_res["id_switches"])})
        print("Done.")
    except Exception as e:
        print(f"Error running Thermal Comparison: {e}")

    # --- 6. NMS vs NMS-Free Comparison ---
    print("\n[6/7] Running NMS vs NMS-Free Suppression Comparison...")
    try:
        nms_res = nms_comparison.run_experiment(output_dir)
        for method in ["nms_0.3", "nms_0.45", "nms_0.6", "soft_nms", "learned_supp_proxy"]:
            m_res = nms_res[method]
            summary_rows.append({"Experiment": f"NMS Comparison ({method})", "Metric": "TP Recall Rate", "Value": str(m_res["tp_recall_rate"])})
            summary_rows.append({"Experiment": f"NMS Comparison ({method})", "Metric": "FP Redundancy Ratio", "Value": str(m_res["fp_redundancy_ratio"])})
            summary_rows.append({"Experiment": f"NMS Comparison ({method})", "Metric": "Downstream ID Switches", "Value": str(m_res["downstream_id_switches"])})
        print("Done.")
    except Exception as e:
        print(f"Error running NMS Comparison: {e}")

    # --- 7. Cross-Domain Benchmark Harness ---
    print("\n[7/7] Running Cross-Domain Benchmark Harness...")
    try:
        cd_res = cross_domain_benchmark.run_experiment(output_dir)
        for density in ["sparse", "moderate", "dense"]:
            dens_res = cd_res[density]
            summary_rows.append({"Experiment": f"Cross-Domain ({density})", "Metric": "MOTA", "Value": str(dens_res["mota"])})
            summary_rows.append({"Experiment": f"Cross-Domain ({density})", "Metric": "MOTP", "Value": str(dens_res["motp"])})
            summary_rows.append({"Experiment": f"Cross-Domain ({density})", "Metric": "IDF1 Score", "Value": str(dens_res["idf1"])})
            summary_rows.append({"Experiment": f"Cross-Domain ({density})", "Metric": "Throughput (FPS)", "Value": str(dens_res["fps"])})
        print("Done.")
    except Exception as e:
        print(f"Error running Cross-Domain Benchmark: {e}")

    # --- Compile and Save Summary CSV ---
    elapsed_total = time.time() - t_start
    print(f"\nAll simulations completed in {elapsed_total:.2f} seconds.")
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(output_dir, "results_summary.csv"), index=False)
    
    # Display Consolidated Summary Table
    print("\n" + "=" * 70)
    print("                      CONSOLIDATED METRICS SUMMARY TABLE")
    print("=" * 70)
    
    # Format table for elegant console printing
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.width', 1000)
    print(summary_df.to_string(index=False))
    print("=" * 70)
    print(f"Consolidated results saved to: {output_dir}/results_summary.csv")


if __name__ == "__main__":
    run_all("results")
