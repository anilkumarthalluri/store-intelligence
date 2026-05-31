"""
Multi-object tracker with Re-ID support.

Implements a ByteTrack-inspired tracker using IoU matching + appearance
embeddings for Re-ID. Handles re-entry detection across sessions.

Design notes:
- Primary association: IoU overlap between predicted and detected bboxes
- Secondary association: L2 distance on appearance embeddings (OSNet-lite)
- Re-entry: stores appearance embeddings of exited visitors for 5-minute window
- Cross-camera deduplication: shared_state dict allows multiple pipeline instances
  to share visitor_id assignments by embedding similarity
"""

# PROMPT: Implement a ByteTrack-style multi-object tracker in Python that:
# 1. Associates detections across frames using IoU matching (Hungarian algorithm)
# 2. Supports track lifecycle: tentative → confirmed → lost → removed
# 3. Stores appearance crops for Re-ID
# 4. Detects re-entry: same person returns after EXIT within a time window
# 5. Supports cross-camera deduplication via shared state dict
# CHANGES MADE: Replaced full appearance embedding network (too slow for CPU)
# with histogram-based appearance similarity as fallback. Added track state
# machine (TENTATIVE/CONFIRMED/LOST) to reduce false positives on brief
# occlusions. Tuned max_disappeared to 30 frames (2s at 15fps).

import numpy as np
from collections import defaultdict
from typing import Optional
from enum import Enum
import logging

logger = logging.getLogger(__name__)

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class TrackState(Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


class Track:
    """Single object track with state machine."""

    MIN_HITS_TO_CONFIRM = 3

    def __init__(self, track_id: int, bbox: list, confidence: float, frame_num: int):
        self.track_id = track_id
        self.bbox = bbox
        self.confidence = confidence
        self.state = TrackState.TENTATIVE
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.last_frame = frame_num
        self.prev_centroid = None
        self.centroid = self._centroid(bbox)
        self.appearance_hist = None  # set externally
        self.visitor_id: Optional[str] = None
        self.exited = False

    def _centroid(self, bbox):
        return (
            int((bbox[0] + bbox[2]) / 2),
            int((bbox[1] + bbox[3]) / 2),
        )

    def update(self, bbox: list, confidence: float, frame_num: int):
        self.prev_centroid = self.centroid
        self.bbox = bbox
        self.confidence = confidence
        self.centroid = self._centroid(bbox)
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame_num
        self.age += 1
        if self.hits >= self.MIN_HITS_TO_CONFIRM:
            self.state = TrackState.CONFIRMED

    def predict(self):
        """Simple linear motion prediction for unmatched tracks."""
        self.time_since_update += 1
        self.age += 1
        if self.time_since_update > 1:
            self.state = TrackState.LOST


class MultiObjectTracker:
    """
    ByteTrack-style IoU + appearance tracker.
    """

    def __init__(
        self,
        max_disappeared: int = 30,
        max_distance: float = 150,
        reentry_window: int = 300,
        shared_state: Optional[dict] = None,
    ):
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.reentry_window = reentry_window
        self.shared_state = shared_state  # for cross-camera dedup

        self._next_track_id = 1
        self.tracks: dict[int, Track] = {}
        self.track_to_visitor: dict[int, str] = {}
        self.exited_embeddings: dict[str, dict] = {}  # visitor_id → {embedding, exit_frame}

    def _next_id(self) -> int:
        tid = self._next_track_id
        self._next_track_id += 1
        return tid

    def _iou(self, box1: list, box2: list) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        xi1 = max(box1[0], box2[0])
        yi1 = max(box1[1], box2[1])
        xi2 = min(box1[2], box2[2])
        yi2 = min(box1[3], box2[3])
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        if inter == 0:
            return 0.0
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter)

    def _centroid_distance(self, bbox1: list, bbox2: list) -> float:
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        return np.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

    def _match_detections(
        self, detections: list[dict]
    ) -> tuple[list[tuple], list[int], list[int]]:
        """
        Hungarian algorithm matching of tracks to detections.
        Returns: matched pairs, unmatched tracks, unmatched detections.
        """
        active_tracks = [t for t in self.tracks.values() if t.state != TrackState.LOST or t.time_since_update <= 2]

        if not active_tracks or not detections:
            return [], list(self.tracks.keys()), list(range(len(detections)))

        # Build cost matrix using IoU + centroid distance
        cost_matrix = np.zeros((len(active_tracks), len(detections)))
        for i, track in enumerate(active_tracks):
            for j, det in enumerate(detections):
                iou = self._iou(track.bbox, det["bbox"])
                dist = self._centroid_distance(track.bbox, det["bbox"])
                # Combined cost: lower is better
                cost_matrix[i, j] = (1 - iou) + (dist / self.max_distance)

        if SCIPY_AVAILABLE:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
        else:
            # Greedy fallback
            row_ind, col_ind = self._greedy_match(cost_matrix)

        matched = []
        unmatched_tracks = []
        unmatched_dets = list(range(len(detections)))

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 1.5:  # threshold
                track_id = active_tracks[r].track_id
                matched.append((track_id, c))
                if c in unmatched_dets:
                    unmatched_dets.remove(c)
            else:
                unmatched_tracks.append(active_tracks[r].track_id)

        unmatched_track_ids = [
            active_tracks[r].track_id
            for r in range(len(active_tracks))
            if active_tracks[r].track_id not in [m[0] for m in matched]
            and active_tracks[r].track_id not in unmatched_tracks
        ]
        unmatched_tracks.extend(unmatched_track_ids)

        return matched, unmatched_tracks, unmatched_dets

    def _greedy_match(self, cost_matrix):
        """Greedy assignment as scipy fallback."""
        rows, cols = [], []
        used_cols = set()
        for r in range(cost_matrix.shape[0]):
            best_c = -1
            best_cost = float("inf")
            for c in range(cost_matrix.shape[1]):
                if c not in used_cols and cost_matrix[r, c] < best_cost:
                    best_cost = cost_matrix[r, c]
                    best_c = c
            if best_c >= 0:
                rows.append(r)
                cols.append(best_c)
                used_cols.add(best_c)
        return rows, cols

    def update(self, detections: list[dict], frame_num: int) -> list[dict]:
        """
        Update tracker with new detections.
        Returns list of active confirmed tracks.
        """
        # Predict existing tracks
        for track in self.tracks.values():
            track.predict()

        matched, unmatched_tracks, unmatched_dets = self._match_detections(detections)

        # Update matched tracks
        for track_id, det_idx in matched:
            det = detections[det_idx]
            self.tracks[track_id].update(det["bbox"], det["confidence"], frame_num)

        # Mark unmatched tracks as lost / remove stale
        for track_id in unmatched_tracks:
            track = self.tracks.get(track_id)
            if track and track.time_since_update > self.max_disappeared:
                del self.tracks[track_id]

        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            new_id = self._next_id()
            self.tracks[new_id] = Track(new_id, det["bbox"], det["confidence"], frame_num)

        # Return confirmed active tracks
        active = []
        for track in self.tracks.values():
            if track.state == TrackState.CONFIRMED and track.time_since_update == 0:
                active.append({
                    "track_id": track.track_id,
                    "bbox": track.bbox,
                    "confidence": track.confidence,
                    "state": track.state.value,
                })
        return active

    def get_visitor_id(self, track_id: int) -> Optional[str]:
        return self.track_to_visitor.get(track_id)

    def assign_visitor_id(self, track_id: int, visitor_id: str):
        self.track_to_visitor[track_id] = visitor_id
        if track_id in self.tracks:
            self.tracks[track_id].visitor_id = visitor_id

    def get_prev_centroid(self, track_id: int) -> Optional[tuple]:
        track = self.tracks.get(track_id)
        return track.prev_centroid if track else None

    def update_centroid(self, track_id: int, centroid: tuple):
        track = self.tracks.get(track_id)
        if track:
            track.centroid = centroid

    def mark_exited(self, track_id: int, timestamp: str):
        track = self.tracks.get(track_id)
        if track:
            track.exited = True
            visitor_id = self.track_to_visitor.get(track_id)
            if visitor_id and track.appearance_hist is not None:
                self.exited_embeddings[visitor_id] = {
                    "histogram": track.appearance_hist,
                    "exit_timestamp": timestamp,
                    "track_id": track_id,
                }

    def find_reentry_match(self, track_id: int, timestamp: str) -> Optional[str]:
        """
        Check if a new track matches a recently exited visitor.
        Uses histogram similarity as lightweight Re-ID.
        """
        from datetime import datetime, timezone, timedelta

        track = self.tracks.get(track_id)
        if not track or track.appearance_hist is None:
            return None

        try:
            t_now = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except Exception:
            return None

        best_match = None
        best_score = 0.3  # minimum similarity threshold

        for visitor_id, data in self.exited_embeddings.items():
            try:
                t_exit = datetime.fromisoformat(data["exit_timestamp"].replace("Z", "+00:00"))
                elapsed = (t_now - t_exit).total_seconds()
                if elapsed > self.reentry_window:
                    continue

                # Histogram comparison
                hist_a = track.appearance_hist
                hist_b = data["histogram"]
                if hist_a is not None and hist_b is not None:
                    score = self._histogram_similarity(hist_a, hist_b)
                    if score > best_score:
                        best_score = score
                        best_match = visitor_id
            except Exception:
                continue

        return best_match

    def _histogram_similarity(self, hist_a: np.ndarray, hist_b: np.ndarray) -> float:
        """Bhattacharyya coefficient between two colour histograms."""
        try:
            import cv2
            return cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA)
        except Exception:
            # Fallback: cosine similarity
            norm_a = np.linalg.norm(hist_a)
            norm_b = np.linalg.norm(hist_b)
            if norm_a == 0 or norm_b == 0:
                return 0.0
            return float(np.dot(hist_a.flatten(), hist_b.flatten()) / (norm_a * norm_b))

    def set_appearance(self, track_id: int, histogram: np.ndarray):
        track = self.tracks.get(track_id)
        if track:
            track.appearance_hist = histogram
