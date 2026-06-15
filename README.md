# Intelligent Cloud-Based Video Analytics using YOLO and DeepSORT

## Simulation & Benchmarking Suite

This repository provides a complete simulation and benchmarking system accompanying the research paper *"Intelligent Cloud-Based Video Analytics using YOLO and DeepSORT"*. All experiments use synthetic data and require no GPU, enabling reproducible evaluation of detection, tracking, and deployment strategies.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all experiments at once
python dashboard.py

# 3. Or run individual experiments
python simulate_detection.py
python simulate_tracking.py
python benchmark_latency.py
python adaptive_orchestrator.py
python thermal_comparison.py
python nms_comparison.py
python cross_domain_benchmark.py
```

All results (plots and CSVs) are saved to the `results/` directory.

---

## Project Structure

```
cloud_yolo_deepsort_analytics/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── simulate_detection.py        # YOLO detection simulation (§3.1)
├── simulate_tracking.py         # DeepSORT tracking simulation (§3.2)
├── benchmark_latency.py         # Edge/Cloud/Hybrid latency benchmarks (§4.1)
├── adaptive_orchestrator.py     # Adaptive edge-cloud orchestration (§4.2)
├── thermal_comparison.py        # Thermal vs RGB performance comparison (§4.3)
├── nms_comparison.py            # NMS vs NMS-free suppression comparison (§4.4)
├── cross_domain_benchmark.py    # Cross-domain standardized benchmarks (§4.5)
├── dashboard.py                 # Master orchestrator & results dashboard (§5)
└── results/                     # Auto-generated output directory
    ├── *.png                    # Matplotlib figures (one per experiment)
    └── *.csv                    # Metrics and result summaries
```

---

## Script → Paper Section Mapping

| Script | Paper Section | Research Gap Addressed |
|--------|--------------|----------------------|
| `simulate_detection.py` | §3.1 Object Detection Pipeline | Foundation — Simulates YOLO detection with configurable NMS |
| `simulate_tracking.py` | §3.2 Multi-Object Tracking | Foundation — Implements simplified DeepSORT with Kalman filter |
| `benchmark_latency.py` | §4.1 Deployment Latency Analysis | **Gap 1**: No end-to-end latency benchmarks across deployment modes |
| `adaptive_orchestrator.py` | §4.2 Adaptive Orchestration | **Gap 5**: No adaptive edge-cloud orchestration mechanism |
| `thermal_comparison.py` | §4.3 Modality Robustness | **Gap 4**: Thermal/low-contrast robustness not evaluated |
| `nms_comparison.py` | §4.4 Post-Processing Analysis | **Gap 2**: Reliance on heuristic NMS post-processing |
| `cross_domain_benchmark.py` | §4.5 Cross-Domain Evaluation | **Gap 6**: No cross-domain standardized comparison framework |
| `dashboard.py` | §5 Consolidated Results | Orchestrates all experiments and produces unified results |

---

## Research Gaps Addressed

### Gap 1: No End-to-End Latency Benchmarks
**Script:** `benchmark_latency.py`

Simulates edge-only, cloud-only, and hybrid deployment modes with realistic latency distributions. Measures end-to-end latency, throughput (FPS), and the trade-off between latency and tracking accuracy (ID switch rate).

### Gap 2: Heuristic Post-Processing (NMS)
**Scripts:** `simulate_detection.py`, `nms_comparison.py`

Compares standard NMS, soft-NMS, and a learned suppression proxy across crowded scenes. Evaluates true positive retention, false positive rate, and downstream tracking stability.

### Gap 4: Thermal/Low-Contrast Robustness
**Script:** `thermal_comparison.py`

Simulates RGB and thermal detector confidence distributions and evaluates tracking performance across modalities. Demonstrates domain-specific threshold tuning to recover recall in degraded conditions.

### Gap 5: No Adaptive Edge-Cloud Orchestration
**Script:** `adaptive_orchestrator.py`

Implements scene complexity scoring (object count, overlap, motion variance) and adaptive routing between edge and cloud. Compares against static partitioning baselines and quantifies latency savings.

### Gap 6: No Cross-Domain Standardized Comparison
**Script:** `cross_domain_benchmark.py`

Evaluates tracking across sparse, moderate, and dense synthetic scenes using standardized MOT metrics (MOTA, MOTP, IDF1, FPS) in a unified benchmark harness.

---

## Key Algorithms

### Detection Simulation
- Synthetic bounding boxes with realistic size, position, and confidence distributions
- Class labels sampled from weighted categorical distribution
- Configurable NMS (standard and soft-NMS) with adjustable IoU threshold

### DeepSORT Tracking
- **State estimation:** Kalman filter with 7D state vector `[x, y, s, r, dx, dy, ds]`
- **Data association:** Combined IoU + cosine distance cost matrix, solved via Hungarian algorithm
- **Track lifecycle:** Tentative → Confirmed → Deleted with configurable `n_init` and `max_age`

### Scene Complexity Score
```
complexity = 0.4 × object_count_score + 0.35 × overlap_score + 0.25 × motion_variance
```

### Deployment Latency Models
| Mode | Inference | Network | Batch |
|------|-----------|---------|-------|
| Edge-only | 2–5 ms | 0 ms | 1 |
| Cloud-only | 5–15 ms | 20–80 ms RTT | Unlimited |
| Hybrid | Adaptive | Conditional | Adaptive |

---

## Output Artifacts

### Plots (saved to `results/`)
1. **latency_distribution.png** — Per-frame latency histograms for edge/cloud/hybrid
2. **throughput_comparison.png** — FPS bar chart across deployment modes
3. **latency_vs_idswitches.png** — Latency–accuracy trade-off scatter plot
4. **orchestration_routing.png** — Adaptive routing decisions over time
5. **thermal_comparison.png** — RGB vs thermal detection and tracking performance
6. **nms_comparison.png** — NMS method comparison (TP rate, FP rate, stability)
7. **cross_domain_benchmark.png** — MOT metrics across scene densities

### CSV Files
- `results_summary.csv` — Unified key metrics from all experiments
- Per-experiment CSVs with detailed frame-level data

---

## Requirements

- Python 3.10+
- No GPU required
- ~2 minutes total runtime for all experiments

### Dependencies
```
numpy >= 1.24.0
scipy >= 1.10.0
matplotlib >= 3.7.0
pandas >= 2.0.0
filterpy >= 1.4.5
```

---

## Reproducibility

All experiments use `np.random.seed(42)` for deterministic results. Running any script multiple times will produce identical outputs.

---

## Citation

If you use this simulation suite in your research, please cite:

```bibtex
@article{cloud_yolo_deepsort_2026,
  title={Intelligent Cloud-Based Video Analytics using YOLO and DeepSORT},
  year={2026},
  note={Simulation and benchmarking code available at: [repository URL]}
}
```

---

## License

This project is provided for academic and research purposes.
