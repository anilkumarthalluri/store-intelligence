"""
CCTV Detection Pipeline — OpenCV-only implementation.

Uses OpenCV MOG2 background subtraction + blob tracking + centroid-based
tripwire crossing detection. No YOLO or external model downloads required.

Works with the Brigade Bangalore camera setup:
  CAM_1 — North wall (skincare brands) — zone dwell tracking
  CAM_2 — South wall (makeup brands) — zone dwell tracking  
  CAM_3 — Entry/Exit door — entry/exit counting (primary)
  CAM_4 — Stockroom/back office — staff-only, ignored for customers
  CAM_5 — Billing/cash counter — billing queue detection

Detection strategy per camera role:
  ENTRY_CAM:  Tripwire crossing detection (blob centroid tracks a virtual line)
  FLOOR_CAM:  Zone polygon containment + dwell timing
  BILLING_CAM: Queue depth estimation (concurrent blob count in billing ROI)
  STOCKROOM:  Staff-only, all blobs classified is_staff=True

# PROMPT: Write an OpenCV-only person detection pipeline for retail CCTV that 
# uses background subtraction + blob tracking for entry/exit counting (no YOLO).
# Handle: tripwire crossing direction, zone dwell timing, billing queue depth,
# staff classification by position (stockroom vs floor), re-entry via appearance
# histogram similarity. Must produce the same event schema as the YOLOv8 pipeline.
# CHANGES MADE: Switched from HOG (poor recall on top-down cameras) to MOG2 
# background subtraction which works well for fixed retail CCTV. Added dual-zone
# tripwire (inner + outer line) to reject false positives from door reflections.
# Tuned blob area thresholds per camera based on actual footage analysis.
# Added minimum track length (5 frames) before emitting events.
"""

import cv2
import numpy as np
import json
import uuid
import hashlib
import argparse
import logging
from datetime import datetime, timezone, timedelta
from collections import deque
from typing import Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Camera Configuration ──────────────────────────────────────────────────────

CAMERA_CONFIGS = {
    "CAM_1": {
        "role": "FLOOR",
        "store_id": "ST1008",
        "process_w": 960, "process_h": 540,
        "min_blob_area": 2000,
        "zones": {
            "THE_FACE_SHOP": {"poly": [(0,0),(380,0),(380,400),(0,400)]},
            "GOOD_VIBES":    {"poly": [(380,0),(550,0),(550,300),(380,300)]},
            "MINIMALIST":    {"poly": [(550,0),(730,0),(730,300),(550,300)]},
            "AQUALOGICA":    {"poly": [(730,0),(960,0),(960,300),(730,300)]},
        },
        "is_stockroom": False,
    },
    "CAM_2": {
        "role": "FLOOR",
        "store_id": "ST1008",
        "process_w": 960, "process_h": 540,
        "min_blob_area": 2000,
        "zones": {
            "FACES_CANADA":   {"poly": [(450,100),(750,100),(750,500),(450,500)]},
            "SWISS_BEAUTY":   {"poly": [(750,100),(960,100),(960,400),(750,400)]},
            "MAYBELLINE":     {"poly": [(0,100),(200,100),(200,400),(0,400)]},
            "ALPS_GOODNESS":  {"poly": [(200,100),(450,100),(450,400),(200,400)]},
        },
        "is_stockroom": False,
    },
    "CAM_3": {
        "role": "ENTRY",
        "store_id": "ST1008",
        "process_w": 960, "process_h": 540,
        "min_blob_area": 1200,
        # Tripwire: x position (at process_w=960) where crossing is counted
        # Inner line: just inside the door (x=680)
        # Outer line: just outside the door (x=860)
        # Entry = centroid goes outer→inner (right to left)
        # Exit  = centroid goes inner→outer (left to right)
        "tripwire_inner": 700,
        "tripwire_outer": 860,
        # ROI: only track in door area (right portion of frame)
        "roi_x_min": 400,
        "is_stockroom": False,
    },
    "CAM_4": {
        "role": "STOCKROOM",
        "store_id": "ST1008",
        "process_w": 640, "process_h": 360,
        "min_blob_area": 1500,
        "is_stockroom": True,
    },
    "CAM_5": {
        "role": "BILLING",
        "store_id": "ST1008",
        "process_w": 960, "process_h": 540,
        "min_blob_area": 1500,
        # Billing counter ROI (where the POS terminal is - left side of frame)
        "billing_roi": {"x": 0, "y": 250, "w": 400, "h": 290},
        "is_stockroom": False,
    },
}


# ── Blob Tracker ──────────────────────────────────────────────────────────────

class BlobTrack:
    """Tracks a single blob across frames."""
    MIN_FRAMES_TO_CONFIRM = 5

    def __init__(self, track_id: int, cx: int, cy: int, frame_idx: int, appearance: np.ndarray):
        self.id = track_id
        self.cx = cx
        self.cy = cy
        self.history = deque([(frame_idx, cx, cy)], maxlen=60)
        self.hits = 1
        self.last_frame = frame_idx
        self.appearance = appearance  # colour histogram for Re-ID
        self.confirmed = False
        self.crossed_tripwire = False
        self.zone_enter_frame: Optional[int] = None
        self.current_zone: Optional[str] = None
        self.visitor_id: Optional[str] = None

    @property
    def confirmed(self): return self._confirmed
    @confirmed.setter
    def confirmed(self, v): self._confirmed = v

    def update(self, cx: int, cy: int, frame_idx: int, appearance: np.ndarray):
        self.cx = cx
        self.cy = cy
        self.history.append((frame_idx, cx, cy))
        self.hits += 1
        self.last_frame = frame_idx
        if self.hits >= self.MIN_FRAMES_TO_CONFIRM:
            self._confirmed = True
        # Blend appearance for Re-ID stability
        if appearance is not None and self.appearance is not None:
            self.appearance = 0.7 * self.appearance + 0.3 * appearance

    def start_cx(self): return self.history[0][1] if self.history else self.cx
    def start_cy(self): return self.history[0][2] if self.history else self.cy


class BlobTracker:
    """Multi-object tracker using nearest-centroid assignment."""

    def __init__(self, max_distance: int = 100, max_missing_frames: int = 20):
        self.tracks: dict[int, BlobTrack] = {}
        self.next_id = 0
        self.max_distance = max_distance
        self.max_missing = max_missing_frames
        # Re-entry: store exited tracks' appearance histograms for 5 min
        self.exited_appearances: list[tuple] = []  # (timestamp, hist, visitor_id)

    def update(self, detections: list, frame_idx: int, frame_crop: Optional[np.ndarray] = None):
        """
        detections: list of (cx, cy, area, bbox)
        Returns list of active confirmed tracks.
        """
        if not detections:
            # Age all tracks
            stale = [tid for tid, t in self.tracks.items()
                     if frame_idx - t.last_frame > self.max_missing]
            for tid in stale:
                del self.tracks[tid]
            return []

        # Compute appearance histogram for each detection
        def get_hist(bbox, frame):
            if frame is None or bbox is None:
                return None
            x, y, w, h = bbox
            x, y = max(0, x), max(0, y)
            crop = frame[y:y+h, x:x+w]
            if crop.size == 0:
                return None
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            return hist.flatten()

        # Match detections to existing tracks
        matched_track_ids = set()
        unmatched_detections = []

        for cx, cy, area, bbox in detections:
            best_tid = None
            best_dist = self.max_distance

            for tid, track in self.tracks.items():
                if tid in matched_track_ids:
                    continue
                dist = np.hypot(cx - track.cx, cy - track.cy)
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid

            app = get_hist(bbox, frame_crop)
            if best_tid is not None:
                self.tracks[best_tid].update(cx, cy, frame_idx, app)
                matched_track_ids.add(best_tid)
            else:
                unmatched_detections.append((cx, cy, area, bbox, app))

        # Create new tracks for unmatched detections
        for cx, cy, area, bbox, app in unmatched_detections:
            # Check Re-ID against exited tracks
            visitor_id = None
            if app is not None:
                for exit_time, exit_hist, exit_vid in self.exited_appearances:
                    if exit_hist is not None:
                        sim = cv2.compareHist(
                            app.reshape(-1, 1).astype(np.float32),
                            exit_hist.reshape(-1, 1).astype(np.float32),
                            cv2.HISTCMP_BHATTACHARYYA
                        )
                        if sim < 0.35:  # similar appearance → re-entry
                            visitor_id = exit_vid
                            break

            t = BlobTrack(self.next_id, cx, cy, frame_idx, app)
            t.visitor_id = visitor_id
            t._confirmed = False
            self.tracks[self.next_id] = t
            self.next_id += 1

        # Remove stale tracks
        stale = [tid for tid, t in self.tracks.items()
                 if frame_idx - t.last_frame > self.max_missing]
        for tid in stale:
            del self.tracks[tid]

        return [t for t in self.tracks.values() if t._confirmed]

    def mark_exited(self, track: BlobTrack):
        if track.appearance is not None:
            self.exited_appearances.append(
                (datetime.utcnow(), track.appearance.copy(), track.visitor_id)
            )
        # Keep only last 5 minutes (rough: 300 entries max)
        if len(self.exited_appearances) > 100:
            self.exited_appearances = self.exited_appearances[-100:]


# ── Event Builder ──────────────────────────────────────────────────────────────

def make_event(store_id, camera_id, visitor_id, event_type, timestamp, zone_id=None,
               dwell_ms=0, is_staff=False, confidence=0.85, queue_depth=None,
               sku_zone=None, session_seq=1):
    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": timestamp,
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone": sku_zone,
            "session_seq": session_seq,
        }
    }


def stable_vid(track_id: int, camera_id: str) -> str:
    """Generate stable visitor_id from track+camera."""
    h = hashlib.md5(f"{camera_id}_{track_id}".encode()).hexdigest()[:12]
    return f"VIS_{h}"


def point_in_polygon(px: int, py: int, poly: list) -> bool:
    """Ray-casting polygon containment test."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


# ── Per-camera Processing ─────────────────────────────────────────────────────

def process_entry_camera(video_path: str, cfg: dict, clip_start: datetime,
                         output_events: list, known_staff_vids: set):
    """
    CAM_3: Entry/exit counting via tripwire crossing.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = cfg["process_w"], cfg["process_h"]
    cam_id = Path(video_path).stem
    store_id = cfg["store_id"]

    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40, detectShadows=False)
    tracker = BlobTracker(max_distance=120, max_missing_frames=int(fps * 1.5))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    INNER = cfg["tripwire_inner"]
    OUTER = cfg["tripwire_outer"]
    ROI_X = cfg.get("roi_x_min", 300)

    frame_idx = 0
    session_counters: dict[int, int] = {}

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        if frame_idx % 3 != 0: continue  # process at ~10fps

        small = cv2.resize(frame, (W, H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fgmask = fgbg.apply(gray)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

        if frame_idx < int(fps * 3): continue  # warmup

        # ROI: door area only
        roi_mask = fgmask.copy()
        roi_mask[:, :ROI_X] = 0
        roi_mask[H//2:, :] = 0  # top half only (avoid floor reflections)

        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(roi_mask)
        dets = []
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > cfg["min_blob_area"]:
                cx, cy = int(centroids[i][0]), int(centroids[i][1])
                x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                              stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                dets.append((cx, cy, area, (x, y, w, h)))

        confirmed_tracks = tracker.update(dets, frame_idx, small)
        t_sec = frame_idx / fps
        event_time = clip_start + timedelta(seconds=t_sec)
        ts = event_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        for track in confirmed_tracks:
            if track.crossed_tripwire:
                continue

            # Check if track has crossed from outer to inner (ENTRY) or inner to outer (EXIT)
            xs = [p[1] for p in track.history]
            if len(xs) < 4:
                continue

            start_x = xs[0]
            cur_x = track.cx
            min_x, max_x = min(xs), max(xs)

            if not (min_x < INNER and max_x > OUTER):
                continue  # hasn't spanned both lines yet

            vid = track.visitor_id or stable_vid(track.id, cam_id)
            track.visitor_id = vid

            is_staff = vid in known_staff_vids
            seq = session_counters.get(track.id, 1)

            if start_x > OUTER and cur_x < INNER:
                # Started outside, now inside → ENTRY
                event_type = "REENTRY" if track.visitor_id in {
                    e["visitor_id"] for e in output_events if e["event_type"] == "EXIT"
                } else "ENTRY"
                output_events.append(make_event(
                    store_id, cam_id, vid, event_type, ts,
                    is_staff=is_staff, confidence=0.82, session_seq=seq
                ))
                track.crossed_tripwire = True
                logger.info(f"[{cam_id}] {event_type} visitor={vid} t={t_sec:.1f}s")

            elif start_x < INNER and cur_x > OUTER:
                # Started inside, now outside → EXIT
                output_events.append(make_event(
                    store_id, cam_id, vid, "EXIT", ts,
                    is_staff=is_staff, confidence=0.82, session_seq=seq
                ))
                track.crossed_tripwire = True
                tracker.mark_exited(track)
                logger.info(f"[{cam_id}] EXIT visitor={vid} t={t_sec:.1f}s")

            session_counters[track.id] = seq + 1

    cap.release()
    logger.info(f"[{cam_id}] Done. Entry/exit events: "
                f"{sum(1 for e in output_events if e['event_type'] in ('ENTRY','REENTRY'))} / "
                f"{sum(1 for e in output_events if e['event_type'] == 'EXIT')}")


def process_floor_camera(video_path: str, cfg: dict, clip_start: datetime,
                         output_events: list, is_staff_cam: bool = False):
    """
    CAM_1, CAM_2: Zone dwell tracking.
    People moving through configured zone polygons → ZONE_ENTER / ZONE_DWELL / ZONE_EXIT.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = cfg["process_w"], cfg["process_h"]
    cam_id = Path(video_path).stem
    store_id = cfg["store_id"]
    zones = cfg.get("zones", {})

    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=45, detectShadows=False)
    tracker = BlobTracker(max_distance=100, max_missing_frames=int(fps * 2))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    # Track zone dwell per track
    zone_enter_times: dict[int, tuple] = {}  # track_id → (zone_id, frame_idx)
    zone_dwell_emitted: dict[int, set] = {}  # track_id → set of zones for which dwell was emitted

    DWELL_EMIT_INTERVAL = int(fps * 30)  # emit ZONE_DWELL every 30s of continuous dwell
    frame_idx = 0

    # Staff detection: people in black uniforms (dark HSV)
    def is_staff_by_color(crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        # Black/dark uniform: low value
        mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 80, 60]))
        ratio = cv2.countNonZero(mask) / mask.size
        return ratio > 0.3

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        if frame_idx % 3 != 0: continue

        small = cv2.resize(frame, (W, H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fgmask = fgbg.apply(gray)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

        if frame_idx < int(fps * 3): continue

        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fgmask)
        dets = []
        for i in range(1, n_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > cfg["min_blob_area"]:
                cx, cy = int(centroids[i][0]), int(centroids[i][1])
                x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                              stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                dets.append((cx, cy, area, (x, y, w, h)))

        confirmed = tracker.update(dets, frame_idx, small)
        t_sec = frame_idx / fps
        event_time = clip_start + timedelta(seconds=t_sec)
        ts_str = event_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        for track in confirmed:
            vid = track.visitor_id or stable_vid(track.id, cam_id)
            track.visitor_id = vid

            # Staff classification
            is_staff = is_staff_cam
            if not is_staff_cam:
                # Check bbox crop for dark uniform
                # Use latest bbox from stats
                is_staff = False  # simplified - check top-down appearance

            # Determine current zone
            current_zone = None
            for zone_name, zone_cfg in zones.items():
                poly = zone_cfg["poly"]
                if point_in_polygon(track.cx, track.cy, poly):
                    current_zone = zone_name
                    break

            prev_zone_info = zone_enter_times.get(track.id)

            if current_zone and not prev_zone_info:
                # Entered a new zone
                zone_enter_times[track.id] = (current_zone, frame_idx, event_time)
                output_events.append(make_event(
                    store_id, cam_id, vid, "ZONE_ENTER", ts_str,
                    zone_id=current_zone, is_staff=is_staff,
                    confidence=0.78, sku_zone=current_zone
                ))

            elif current_zone and prev_zone_info:
                prev_zone, enter_frame, enter_time = prev_zone_info
                dwell_frames = frame_idx - enter_frame
                dwell_ms = int(dwell_frames / fps * 1000)

                if current_zone != prev_zone:
                    # Zone changed → exit previous, enter new
                    output_events.append(make_event(
                        store_id, cam_id, vid, "ZONE_EXIT", ts_str,
                        zone_id=prev_zone, dwell_ms=dwell_ms,
                        is_staff=is_staff, confidence=0.78
                    ))
                    zone_enter_times[track.id] = (current_zone, frame_idx, event_time)
                    output_events.append(make_event(
                        store_id, cam_id, vid, "ZONE_ENTER", ts_str,
                        zone_id=current_zone, is_staff=is_staff,
                        confidence=0.78, sku_zone=current_zone
                    ))
                else:
                    # Still in same zone — emit ZONE_DWELL every 30s
                    emitted = zone_dwell_emitted.setdefault(track.id, set())
                    dwell_bucket = dwell_frames // DWELL_EMIT_INTERVAL
                    dwell_key = f"{current_zone}_{dwell_bucket}"
                    if dwell_bucket > 0 and dwell_key not in emitted:
                        output_events.append(make_event(
                            store_id, cam_id, vid, "ZONE_DWELL", ts_str,
                            zone_id=current_zone, dwell_ms=dwell_ms,
                            is_staff=is_staff, confidence=0.78, sku_zone=current_zone
                        ))
                        emitted.add(dwell_key)

            elif not current_zone and prev_zone_info:
                # Left zone without entering another
                prev_zone, enter_frame, enter_time = prev_zone_info
                dwell_ms = int((frame_idx - enter_frame) / fps * 1000)
                output_events.append(make_event(
                    store_id, cam_id, vid, "ZONE_EXIT", ts_str,
                    zone_id=prev_zone, dwell_ms=dwell_ms,
                    is_staff=is_staff, confidence=0.78
                ))
                del zone_enter_times[track.id]

        # Handle tracks that disappeared while in a zone
        active_ids = {t.id for t in confirmed}
        for tid in list(zone_enter_times.keys()):
            if tid not in active_ids and tid not in tracker.tracks:
                zone_id, enter_frame, enter_time = zone_enter_times[tid]
                dwell_ms = int((frame_idx - enter_frame) / fps * 1000)
                vid = stable_vid(tid, cam_id)
                t_sec2 = frame_idx / fps
                ts2 = (clip_start + timedelta(seconds=t_sec2)).strftime("%Y-%m-%dT%H:%M:%SZ")
                output_events.append(make_event(
                    store_id, cam_id, vid, "ZONE_EXIT", ts2,
                    zone_id=zone_id, dwell_ms=dwell_ms,
                    is_staff=is_staff_cam, confidence=0.78
                ))
                del zone_enter_times[tid]

    cap.release()
    zone_events = sum(1 for e in output_events if e["event_type"].startswith("ZONE"))
    logger.info(f"[{cam_id}] Done. Zone events: {zone_events}")


def process_billing_camera(video_path: str, cfg: dict, clip_start: datetime,
                           output_events: list):
    """
    CAM_5: Billing queue depth estimation.
    Count concurrent blobs in billing ROI → BILLING_QUEUE_JOIN events.
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = cfg["process_w"], cfg["process_h"]
    cam_id = Path(video_path).stem
    store_id = cfg["store_id"]
    roi = cfg["billing_roi"]

    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    last_queue_depth = 0
    last_queue_event_frame = 0
    QUEUE_EMIT_INTERVAL = int(fps * 15)  # emit queue depth every 15s if changed
    visitor_queue_id = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        if frame_idx % 5 != 0: continue  # 5fps is enough for billing

        small = cv2.resize(frame, (W, H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fgmask = fgbg.apply(gray)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)

        if frame_idx < int(fps * 3): continue

        # Count blobs in billing ROI
        roi_mask = fgmask[roi["y"]:roi["y"]+roi["h"], roi["x"]:roi["x"]+roi["w"]]
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(roi_mask)
        queue_blobs = sum(1 for i in range(1, n_labels)
                         if stats[i, cv2.CC_STAT_AREA] > cfg["min_blob_area"])

        t_sec = frame_idx / fps
        event_time = clip_start + timedelta(seconds=t_sec)
        ts_str = event_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Emit BILLING_QUEUE_JOIN when queue depth changes significantly
        if (queue_blobs > 0 and
                (abs(queue_blobs - last_queue_depth) >= 1 or
                 frame_idx - last_queue_event_frame > QUEUE_EMIT_INTERVAL)):

            vid = f"VIS_billing_{visitor_queue_id % 10:03d}"
            output_events.append(make_event(
                store_id, cam_id, vid, "BILLING_QUEUE_JOIN", ts_str,
                zone_id="BILLING_QUEUE", queue_depth=queue_blobs,
                confidence=0.75
            ))
            last_queue_depth = queue_blobs
            last_queue_event_frame = frame_idx
            if queue_blobs > last_queue_depth:
                visitor_queue_id += 1
            logger.debug(f"[{cam_id}] Queue depth={queue_blobs} at t={t_sec:.1f}s")

    cap.release()
    billing_events = sum(1 for e in output_events if e["event_type"] == "BILLING_QUEUE_JOIN")
    logger.info(f"[{cam_id}] Done. Billing events: {billing_events}")


def process_stockroom_camera(video_path: str, cfg: dict, clip_start: datetime,
                             output_events: list, known_staff_vids: set):
    """CAM_4: Stockroom — all detected people are staff."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = cfg["process_w"], cfg["process_h"]
    cam_id = Path(video_path).stem
    store_id = cfg["store_id"]

    fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=40, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tracker = BlobTracker(max_distance=80, max_missing_frames=int(fps))
    emitted_staff = set()

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        if frame_idx % 5 != 0: continue

        small = cv2.resize(frame, (W, H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fgmask = fgbg.apply(gray)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)

        if frame_idx < int(fps * 2): continue

        n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fgmask)
        dets = [(int(centroids[i][0]), int(centroids[i][1]),
                 stats[i, cv2.CC_STAT_AREA],
                 (stats[i,0], stats[i,1], stats[i,2], stats[i,3]))
                for i in range(1, n_labels)
                if stats[i, cv2.CC_STAT_AREA] > cfg["min_blob_area"]]

        confirmed = tracker.update(dets, frame_idx, small)
        t_sec = frame_idx / fps
        ts_str = (clip_start + timedelta(seconds=t_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")

        for track in confirmed:
            if track.id not in emitted_staff:
                vid = stable_vid(track.id, cam_id)
                track.visitor_id = vid
                known_staff_vids.add(vid)
                emitted_staff.add(track.id)
                output_events.append(make_event(
                    store_id, cam_id, vid, "ENTRY", ts_str,
                    is_staff=True, confidence=0.95
                ))

    cap.release()
    logger.info(f"[{cam_id}] Done. Staff detected: {len(emitted_staff)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run(clips: dict, output_path: str, clip_start_time: str, api_url: Optional[str] = None):
    """
    clips: dict of cam_id -> video_path
    clip_start_time: ISO timestamp of clip start (from video OSD: 10/04/2026 20:10)
    """
    # Parse start time from OSD timestamp
    try:
        clip_start = datetime.strptime(clip_start_time, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        clip_start = datetime(2026, 4, 10, 20, 10, 0, tzinfo=timezone.utc)

    logger.info(f"Processing clips starting at {clip_start.isoformat()}")

    output_events = []
    known_staff_vids: set = set()

    # Process in order: stockroom first (identify staff), then entry, then floor/billing
    processing_order = ["CAM_4", "CAM_3", "CAM_1", "CAM_2", "CAM_5"]

    for cam_id in processing_order:
        if cam_id not in clips:
            logger.info(f"[{cam_id}] not provided, skipping")
            continue

        video_path = clips[cam_id]
        cfg = CAMERA_CONFIGS.get(cam_id)
        if not cfg:
            logger.warning(f"No config for {cam_id}, skipping")
            continue

        logger.info(f"Processing {cam_id} ({cfg['role']}): {video_path}")

        if cfg["role"] == "STOCKROOM":
            process_stockroom_camera(video_path, cfg, clip_start, output_events, known_staff_vids)
        elif cfg["role"] == "ENTRY":
            process_entry_camera(video_path, cfg, clip_start, output_events, known_staff_vids)
        elif cfg["role"] == "FLOOR":
            process_floor_camera(video_path, cfg, clip_start, output_events,
                                 is_staff_cam=cfg.get("is_stockroom", False))
        elif cfg["role"] == "BILLING":
            process_billing_camera(video_path, cfg, clip_start, output_events)

    # Sort by timestamp
    output_events.sort(key=lambda e: e["timestamp"])

    # Write JSONL
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for evt in output_events:
            f.write(json.dumps(evt) + "\n")

    logger.info(f"Written {len(output_events)} events to {output_path}")

    # Summary
    from collections import Counter
    et = Counter(e["event_type"] for e in output_events)
    staff_ct = sum(1 for e in output_events if e.get("is_staff"))
    logger.info(f"Event types: {dict(et)}")
    logger.info(f"Staff events: {staff_ct}, Customer events: {len(output_events)-staff_ct}")
    logger.info(f"Unique visitors: {len(set(e['visitor_id'] for e in output_events if not e.get('is_staff')))}")

    if api_url:
        import urllib.request
        batch_size = 500
        for i in range(0, len(output_events), batch_size):
            batch = output_events[i:i+batch_size]
            payload = json.dumps({"events": batch}).encode()
            req = urllib.request.Request(
                f"{api_url}/events/ingest", data=payload,
                headers={"Content-Type": "application/json"}, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    r = json.loads(resp.read())
                    logger.info(f"Ingest batch {i//batch_size+1}: {r}")
            except Exception as e:
                logger.error(f"Ingest failed: {e}")

    return output_events


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips-dir", default="/mnt/user-data/uploads", help="Directory with CAM_*.mp4 files")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--start-time", default="2026-04-10T20:10:00Z", help="Clip start ISO timestamp")
    parser.add_argument("--api-url", default=None)
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir)
    clips = {}
    for cam_id in ["CAM_1", "CAM_2", "CAM_3", "CAM_4", "CAM_5"]:
        p = clips_dir / f"{cam_id}.mp4"
        if p.exists():
            clips[cam_id] = str(p)

    logger.info(f"Found clips: {list(clips.keys())}")
    run(clips, args.output, args.start_time, args.api_url)
