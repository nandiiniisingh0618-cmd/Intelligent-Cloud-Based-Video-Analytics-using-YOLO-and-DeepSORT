"""
simulate_tracking.py — DeepSORT Multi-Object Tracking Simulation
=================================================================
Research Gap Addressed: Tracking robustness evaluation
Paper Section: §3.2 Multi-Object Tracking

Implements a simplified DeepSORT-style tracker featuring:
  • Kalman filter for motion prediction (filterpy)
  • IoU + cosine distance for data association (Hungarian algorithm)
  • Track lifecycle management: tentative → confirmed → deleted
  • ID switch and fragmentation logging

No GPU required — uses synthetic detections and appearance embeddings.
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Try to import filterpy; fall back to a minimal inline Kalman filter
# ---------------------------------------------------------------------------
try:
    from filterpy.kalman import KalmanFilter
    _HAS_FILTERPY = True
except ImportError:
    _HAS_FILTERPY = False


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------
def _xyxy_to_xysr(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] → [cx, cy, area, aspect_ratio]."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / (h + 1e-6)
    return np.array([cx, cy, s, r])


def _xysr_to_xyxy(z: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, area, aspect_ratio] → [x1, y1, x2, y2]."""
    w = np.sqrt(z[2] * z[3])
    h = z[2] / (w + 1e-6)
    return np.array([z[0] - w / 2, z[1] - h / 2, z[0] + w / 2, z[1] + h / 2])


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    a_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / (a_a + a_b - inter + 1e-6)


# ---------------------------------------------------------------------------
# Kalman Box Tracker
# ---------------------------------------------------------------------------
class KalmanBoxTracker:
    """Wraps a Kalman filter for bounding-box tracking.

    State vector: [cx, cy, area, aspect_ratio, d_cx, d_cy, d_area]
    Measurement:  [cx, cy, area, aspect_ratio]
    """

    _id_counter = 0

    def __init__(self, bbox: np.ndarray) -> None:
        if _HAS_FILTERPY:
            self.kf = KalmanFilter(dim_x=7, dim_z=4)
            self.kf.F = np.eye(7)
            self.kf.F[0, 4] = self.kf.F[1, 5] = self.kf.F[2, 6] = 1.0
            self.kf.H = np.eye(4, 7)
            self.kf.R *= 10.0
            self.kf.P[4:, 4:] *= 1000.0
            self.kf.P *= 10.0
            self.kf.Q[4:, 4:] *= 0.01
            z = _xyxy_to_xysr(bbox)
            self.kf.x[:4, 0] = z
        else:
            # Minimal tracker — just store last measurement
            self._state = np.zeros(7)
            self._state[:4] = _xyxy_to_xysr(bbox)

        KalmanBoxTracker._id_counter += 1
        self.id = KalmanBoxTracker._id_counter

    def predict(self) -> np.ndarray:
        """Advance state and return predicted bbox [x1,y1,x2,y2]."""
        if _HAS_FILTERPY:
            if self.kf.x[6, 0] + self.kf.x[2, 0] <= 0:
                self.kf.x[6, 0] = 0.0
            self.kf.predict()
            return _xysr_to_xyxy(self.kf.x[:4, 0])
        else:
            self._state[:4] += self._state[4:7].tolist() + [0]
            self._state[:4] = self._state[:4]  # no-op placeholder
            return _xysr_to_xyxy(self._state[:4])

    def update(self, bbox: np.ndarray) -> None:
        """Update the filter with a matched detection bbox."""
        z = _xyxy_to_xysr(bbox)
        if _HAS_FILTERPY:
            self.kf.update(z.reshape(-1, 1))
        else:
            self._state[:4] = z

    def get_state(self) -> np.ndarray:
        """Return current bbox estimate [x1,y1,x2,y2]."""
        if _HAS_FILTERPY:
            return _xysr_to_xyxy(self.kf.x[:4, 0])
        else:
            return _xysr_to_xyxy(self._state[:4])


# ---------------------------------------------------------------------------
# Track (lifecycle management)
# ---------------------------------------------------------------------------
class Track:
    """Single object track with lifecycle: tentative → confirmed → deleted."""

    def __init__(self, bbox: np.ndarray, track_id: int, n_init: int = 3) -> None:
        self.track_id: int = track_id
        self.kalman: KalmanBoxTracker = KalmanBoxTracker(bbox)
        self.hits: int = 1
        self.age: int = 1
        self.time_since_update: int = 0
        self.state: str = "tentative"
        self._n_init: int = n_init
        # Simulated appearance embedding (128-d unit vector)
        emb = np.random.randn(128)
        self.embedding: np.ndarray = emb / (np.linalg.norm(emb) + 1e-6)

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        return self.kalman.predict()

    def update(self, bbox: np.ndarray) -> None:
        self.kalman.update(bbox)
        self.hits += 1
        self.time_since_update = 0
        if self.state == "tentative" and self.hits >= self._n_init:
            self.state = "confirmed"
        # Drift the embedding slightly (simulate appearance update)
        noise = np.random.randn(128) * 0.05
        self.embedding = self.embedding + noise
        self.embedding /= np.linalg.norm(self.embedding) + 1e-6

    @property
    def bbox(self) -> np.ndarray:
        return self.kalman.get_state()


# ---------------------------------------------------------------------------
# DeepSORT Tracker
# ---------------------------------------------------------------------------
class DeepSORTTracker:
    """Simplified DeepSORT multi-object tracker.

    Association uses a combined cost:
        cost = λ · iou_cost + (1-λ) · cosine_cost

    Parameters:
        max_iou_distance: Gate for IoU cost (reject if IoU cost > this).
        max_age: Delete track after this many frames without update.
        n_init: Hits needed to confirm a tentative track.
        lambda_weight: Weighting between IoU and cosine cost.
    """

    def __init__(
        self,
        max_iou_distance: float = 0.7,
        max_age: int = 30,
        n_init: int = 3,
        lambda_weight: float = 0.7,
    ) -> None:
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.lambda_weight = lambda_weight
        self.tracks: List[Track] = []
        self._next_id: int = 0
        self.id_switches: int = 0
        self.fragmentations: int = 0
        # Map from gt_id to last matched track_id for ID switch detection
        self._gt_track_map: Dict[int, int] = {}

    def _cosine_distance(self, emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """Cosine distance between two embedding vectors."""
        dot = np.dot(emb_a, emb_b)
        return 1.0 - dot / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-6)

    def update(
        self,
        detections: List[np.ndarray],
        det_embeddings: Optional[List[np.ndarray]] = None,
        gt_ids: Optional[List[int]] = None,
    ) -> List[Track]:
        """Process one frame of detections.

        Args:
            detections: List of bbox arrays [x1,y1,x2,y2].
            det_embeddings: Optional appearance embeddings per detection.
            gt_ids: Optional ground-truth IDs for ID-switch counting.

        Returns:
            List of currently active (confirmed) tracks.
        """
        # --- Predict existing tracks ---
        for trk in self.tracks:
            trk.predict()

        if len(detections) == 0 and len(self.tracks) == 0:
            return []

        # --- Build cost matrix ---
        n_tracks = len(self.tracks)
        n_dets = len(detections)

        if n_tracks > 0 and n_dets > 0:
            cost_matrix = np.full((n_tracks, n_dets), 1e5)
            for t, trk in enumerate(self.tracks):
                for d, det in enumerate(detections):
                    iou_val = _iou(trk.bbox, det)
                    iou_cost = 1.0 - iou_val
                    if iou_cost > self.max_iou_distance:
                        continue  # gate
                    # Cosine distance (use provided or generate correlated)
                    if det_embeddings is not None:
                        cos_cost = self._cosine_distance(trk.embedding, det_embeddings[d])
                    else:
                        cos_cost = 0.3  # default for synthetic
                    cost_matrix[t, d] = (
                        self.lambda_weight * iou_cost
                        + (1 - self.lambda_weight) * cos_cost
                    )

            # --- Hungarian matching ---
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_t = set()
            matched_d = set()
            for t, d in zip(row_ind, col_ind):
                if cost_matrix[t, d] < 1e4:
                    self.tracks[t].update(detections[d])
                    matched_t.add(t)
                    matched_d.add(d)
                    # ID switch detection
                    if gt_ids is not None and d < len(gt_ids):
                        gt_id = gt_ids[d]
                        if gt_id in self._gt_track_map:
                            if self._gt_track_map[gt_id] != self.tracks[t].track_id:
                                self.id_switches += 1
                        self._gt_track_map[gt_id] = self.tracks[t].track_id
        else:
            matched_t = set()
            matched_d = set()

        # --- Fragmentation: confirmed tracks that miss ---
        for t, trk in enumerate(self.tracks):
            if t not in matched_t and trk.state == "confirmed":
                if trk.time_since_update == 1:
                    self.fragmentations += 1

        # --- Create new tracks for unmatched detections ---
        for d in range(n_dets):
            if d not in matched_d:
                self._next_id += 1
                new_track = Track(detections[d], self._next_id, n_init=self.n_init)
                self.tracks.append(new_track)

        # --- Delete old tracks ---
        self.tracks = [
            t for t in self.tracks
            if t.time_since_update <= self.max_age
            and not (t.state == "tentative" and t.time_since_update > self.n_init)
        ]

        return [t for t in self.tracks if t.state == "confirmed"]


# ---------------------------------------------------------------------------
# Ground-truth trajectory generator
# ---------------------------------------------------------------------------
def generate_ground_truth(
    num_frames: int = 300,
    num_objects: int = 8,
    rng: Optional[np.random.RandomState] = None,
) -> Dict[int, List[Optional[np.ndarray]]]:
    """Generate smooth ground-truth trajectories.

    Each object moves linearly with small Gaussian noise. Objects may
    enter/exit the frame at random frames.

    Returns:
        Dict mapping gt_id → list of bboxes (None if absent in that frame).
    """
    if rng is None:
        rng = np.random.RandomState(42)

    trajectories: Dict[int, List[Optional[np.ndarray]]] = {}

    for obj_id in range(num_objects):
        # Random start/end frame
        start = rng.randint(0, num_frames // 3)
        end = rng.randint(2 * num_frames // 3, num_frames)
        # Start position and velocity
        w, h = rng.uniform(40, 150), rng.uniform(40, 150)
        cx = rng.uniform(w, 1920 - w)
        cy = rng.uniform(h, 1080 - h)
        vx = rng.uniform(-3, 3)
        vy = rng.uniform(-2, 2)

        frames: List[Optional[np.ndarray]] = []
        for fid in range(num_frames):
            if fid < start or fid >= end:
                frames.append(None)
            else:
                # Move with noise
                cx += vx + rng.normal(0, 1)
                cy += vy + rng.normal(0, 1)
                cx = np.clip(cx, w, 1920 - w)
                cy = np.clip(cy, h, 1080 - h)
                bbox = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                frames.append(bbox)
        trajectories[obj_id] = frames

    return trajectories


def gt_to_detections(
    trajectories: Dict[int, List[Optional[np.ndarray]]],
    num_frames: int,
    miss_rate: float = 0.05,
    noise_std: float = 3.0,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[List[List[np.ndarray]], List[List[int]]]:
    """Convert ground-truth trajectories to noisy detections.

    Args:
        trajectories: GT trajectories from generate_ground_truth.
        num_frames: Number of frames.
        miss_rate: Probability of missing a detection.
        noise_std: Pixel noise standard deviation added to bbox coords.
        rng: Random state.

    Returns:
        (per-frame detection lists, per-frame GT ID lists)
    """
    if rng is None:
        rng = np.random.RandomState(42)

    all_dets: List[List[np.ndarray]] = []
    all_ids: List[List[int]] = []

    for fid in range(num_frames):
        dets: List[np.ndarray] = []
        ids: List[int] = []
        for gt_id, frames in trajectories.items():
            bbox = frames[fid]
            if bbox is None:
                continue
            if rng.random() < miss_rate:
                continue  # simulate miss
            noisy = bbox + rng.normal(0, noise_std, size=4)
            noisy = np.clip(noisy, 0, [1920, 1080, 1920, 1080])
            dets.append(noisy)
            ids.append(gt_id)
        all_dets.append(dets)
        all_ids.append(ids)

    return all_dets, all_ids


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------
def run_experiment(output_dir: str = "results") -> Dict:
    """Run the full tracking experiment.

    1. Generate ground-truth trajectories.
    2. Create noisy detections.
    3. Run DeepSORT tracker.
    4. Compute and return metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)
    KalmanBoxTracker._id_counter = 0  # reset
    rng = np.random.RandomState(42)

    num_frames = 300
    num_objects = 8

    t0 = time.time()

    # Ground truth
    gt = generate_ground_truth(num_frames, num_objects, rng)
    dets, gt_ids = gt_to_detections(gt, num_frames, miss_rate=0.05, noise_std=3.0, rng=rng)

    # Tracker
    tracker = DeepSORTTracker(
        max_iou_distance=0.7, max_age=30, n_init=3, lambda_weight=0.7
    )

    track_records: List[Dict] = []
    for fid in range(num_frames):
        active = tracker.update(dets[fid], gt_ids=gt_ids[fid])
        for trk in active:
            bb = trk.bbox
            track_records.append(
                {
                    "frame_id": fid,
                    "track_id": trk.track_id,
                    "x1": bb[0], "y1": bb[1], "x2": bb[2], "y2": bb[3],
                    "age": trk.age,
                    "state": trk.state,
                }
            )

    elapsed = time.time() - t0

    # Compute metrics
    unique_tracks = set(r["track_id"] for r in track_records)
    confirmed = set(
        r["track_id"] for r in track_records if r["state"] == "confirmed"
    )
    track_lengths = {}
    for r in track_records:
        tid = r["track_id"]
        track_lengths[tid] = track_lengths.get(tid, 0) + 1
    avg_length = float(np.mean(list(track_lengths.values()))) if track_lengths else 0

    # Save CSV
    df = pd.DataFrame(track_records)
    csv_path = os.path.join(output_dir, "tracking_results.csv")
    df.to_csv(csv_path, index=False)

    results = {
        "num_frames": num_frames,
        "gt_objects": num_objects,
        "total_tracks_created": len(unique_tracks),
        "confirmed_tracks": len(confirmed),
        "id_switches": tracker.id_switches,
        "fragmentations": tracker.fragmentations,
        "avg_track_length": round(avg_length, 1),
        "runtime_s": round(elapsed, 3),
    }

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("  DeepSORT Tracking Simulation — Tracking Robustness")
    print("=" * 65)

    results = run_experiment("results")

    print(f"\n{'Metric':<30} {'Value':>15}")
    print("-" * 47)
    for k, v in results.items():
        print(f"{k:<30} {str(v):>15}")
    print("-" * 47)
    print("Results saved to results/tracking_results.csv")
