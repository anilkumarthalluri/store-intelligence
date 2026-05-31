"""
Main detection + tracking script for Store Intelligence Pipeline.

Processes CCTV clips using YOLOv8 for person detection and ByteTrack-style
multi-object tracking. Emits structured events per the required schema.

Usage:
    python detect.py --clip path/to/clip.mp4 --store STORE_BLR_002 \
                     --camera CAM_ENTRY_01 --layout store_layout.json \
                     --output events.jsonl
"""

# PROMPT: Write a YOLOv8 + ByteTrack video processing pipeline for retail CCTV.
# It should detect people, track them across frames, classify entry/exit direction,
# assign visitor_ids, detect zone transitions from a layout config, and emit
# structured events in a retail analytics schema. Handle edge cases: groups,
# partial occlusion, staff detection by color, re-entry detection.
# CHANGES MADE: Added confidence graceful degradation (emit low-conf events flagged),
# rewrote staff detection to use HSV color segmentation instead of LLM classification
# (faster, no API cost per frame), added cross-camera deduplication via shared tracker state,
# improved re-entry window from 60s to 300s based on realistic store behavior.

import argparse
import json
import uuid
import cv2
import numpy as np
from datetime import datetime, timezone, timedelta
from pathlib import Path
from collections import defaultdict, deque
from typing import Optional
import logging
import sys

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed. Install with: pip install ultralytics")

from tracker import MultiObjectTracker, TrackState
from emit import EventEmitter
from staff_classifier import StaffClassifier


class DetectionPipeline:
    """
    Full detection pipeline: video → structured events.

    Architecture:
    - YOLOv8n for person detection (fast, accurate enough for retail)
    - Custom ByteTrack-style tracker with Re-ID via appearance embedding
    - Rule-based zone classification using store_layout.json polygons
    - HSV-based staff uniform detection
    - Entry/exit via virtual tripwire line at camera threshold
    """

    def __init__(
        self,
        store_id: str,
        camera_id: str,
        store_layout: dict,
        output_path: str,
        clip_start_time: Optional[str] = None,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.35,
        reentry_window_seconds: int = 300,
        shared_tracker_state: Optional[dict] = None,
    ):
        self.store_id = store_id
        self.camera_id = camera_id
        self.store_layout = store_layout
        self.output_path = output_path
        self.confidence_threshold = confidence_threshold
        self.reentry_window = reentry_window_seconds

        # Parse clip start time
        if clip_start_time:
            self.clip_start = datetime.fromisoformat(clip_start_time.replace("Z", "+00:00"))
        else:
            self.clip_start = datetime.now(timezone.utc)

        # Load model
        if YOLO_AVAILABLE:
            self.model = YOLO(model_path)
            logger.info(f"Loaded YOLO model: {model_path}")
        else:
            self.model = None
            logger.warning("Running without YOLO - will use mock detections for testing")

        # Camera config from layout
        self.camera_config = self._get_camera_config()
        self.zones = self._get_zones()
        self.tripwire = self._get_tripwire()

        # Tracker
        self.tracker = MultiObjectTracker(
            max_disappeared=30,
            max_distance=150,
            reentry_window=reentry_window_seconds,
            shared_state=shared_tracker_state,
        )

        # Staff classifier
        self.staff_classifier = StaffClassifier(store_id=store_id, layout=store_layout)

        # Event emitter
        self.emitter = EventEmitter(output_path=output_path)

        # Per-visitor session state
        self.visitor_sessions: dict[str, dict] = {}
        self.exited_visitors: dict[str, datetime] = {}  # visitor_id → exit_time
        self.zone_dwell_timers: dict[str, dict] = {}    # visitor_id → {zone: entry_time}
        self.last_dwell_emit: dict[str, dict] = {}       # visitor_id → {zone: last_emit_time}

        logger.info(f"Pipeline initialised: {store_id} / {camera_id}")

    def _get_camera_config(self) -> dict:
        cameras = self.store_layout.get("cameras", {})
        return cameras.get(self.camera_id, {
            "type": "main_floor",
            "tripwire": None,
            "zones": []
        })

    def _get_zones(self) -> list[dict]:
        """Get zone polygons applicable to this camera."""
        all_zones = self.store_layout.get("zones", [])
        cam_zones = self.camera_config.get("zones", [z["zone_id"] for z in all_zones])
        return [z for z in all_zones if z["zone_id"] in cam_zones]

    def _get_tripwire(self) -> Optional[dict]:
        """Entry/exit tripwire line for entry cameras."""
        return self.camera_config.get("tripwire", None)

    def _frame_to_timestamp(self, frame_num: int, fps: float) -> str:
        """Convert frame number to ISO-8601 UTC timestamp."""
        offset_seconds = frame_num / fps
        ts = self.clip_start + timedelta(seconds=offset_seconds)
        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _point_in_polygon(self, point: tuple, polygon: list) -> bool:
        """Ray casting algorithm for point-in-polygon test."""
        x, y = point
        n = len(polygon)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        return inside

    def _get_zone_for_centroid(self, cx: int, cy: int) -> Optional[str]:
        """Find which zone (if any) a centroid falls in."""
        for zone in self.zones:
            poly = zone.get("polygon", [])
            if poly and self._point_in_polygon((cx, cy), poly):
                return zone["zone_id"]
        return None

    def _check_tripwire_crossing(
        self,
        track_id: int,
        prev_centroid: Optional[tuple],
        curr_centroid: tuple,
    ) -> Optional[str]:
        """
        Determine if a track crossed the entry/exit tripwire.
        Returns 'ENTRY', 'EXIT', or None.
        """
        if not self.tripwire or prev_centroid is None:
            return None

        wire = self.tripwire
        # Tripwire defined as two points + direction
        x1, y1 = wire["x1"], wire["y1"]
        x2, y2 = wire["x2"], wire["y2"]
        inward_direction = wire.get("inward_y_direction", "down")  # y increases downward

        px, py = prev_centroid
        cx, cy = curr_centroid

        # Check if segment (prev→curr) crosses segment (wire)
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

        A, B = (px, py), (cx, cy)
        C, D = (x1, y1), (x2, y2)
        crossed = (ccw(A, C, D) != ccw(B, C, D)) and (ccw(A, B, C) != ccw(A, B, D))

        if not crossed:
            return None

        # Determine direction from y-delta
        dy = cy - py
        if inward_direction == "down":
            return "ENTRY" if dy > 0 else "EXIT"
        else:
            return "ENTRY" if dy < 0 else "EXIT"

    def _get_or_create_visitor(self, track_id: int, timestamp: str) -> tuple[str, bool]:
        """
        Map internal track_id to a visitor_id.
        Handles re-entry: if this track_id was seen before, check if it's a re-entry.
        Returns (visitor_id, is_reentry).
        """
        existing = self.tracker.get_visitor_id(track_id)
        if existing:
            return existing, False

        # Check if this track matches a recently exited visitor via Re-ID
        reid_match = self.tracker.find_reentry_match(track_id, timestamp)
        if reid_match:
            self.tracker.assign_visitor_id(track_id, reid_match)
            return reid_match, True

        # New visitor
        visitor_id = f"VIS_{uuid.uuid4().hex[:6]}"
        self.tracker.assign_visitor_id(track_id, visitor_id)
        self.visitor_sessions[visitor_id] = {
            "session_seq": 0,
            "current_zone": None,
            "zone_entry_time": None,
            "entered_at": timestamp,
        }
        return visitor_id, False

    def _increment_seq(self, visitor_id: str) -> int:
        if visitor_id not in self.visitor_sessions:
            self.visitor_sessions[visitor_id] = {"session_seq": 0}
        self.visitor_sessions[visitor_id]["session_seq"] += 1
        return self.visitor_sessions[visitor_id]["session_seq"]

    def process_clip(self, clip_path: str) -> int:
        """
        Main processing loop. Returns total events emitted.
        """
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open clip: {clip_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Processing {clip_path}: {total_frames} frames @ {fps:.1f}fps")

        # Process every Nth frame for efficiency (skip frames)
        process_every = max(1, int(fps // 5))  # ~5 detections/second
        frame_num = 0
        events_emitted = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            if frame_num % process_every != 0:
                continue

            timestamp = self._frame_to_timestamp(frame_num, fps)

            # Run detection
            detections = self._detect_frame(frame, frame_num)

            # Update tracker
            active_tracks = self.tracker.update(detections, frame_num)

            # Process each active track
            for track in active_tracks:
                track_id = track["track_id"]
                bbox = track["bbox"]  # x1, y1, x2, y2
                conf = track["confidence"]
                crop = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]

                cx = int((bbox[0] + bbox[2]) / 2)
                cy = int((bbox[1] + bbox[3]) / 2)

                # Staff classification
                is_staff = self.staff_classifier.classify(crop, conf)

                # Get or create visitor
                visitor_id, is_reentry = self._get_or_create_visitor(track_id, timestamp)
                session = self.visitor_sessions.get(visitor_id, {"session_seq": 0, "current_zone": None})

                # Check tripwire crossing
                prev_centroid = self.tracker.get_prev_centroid(track_id)
                crossing = self._check_tripwire_crossing(track_id, prev_centroid, (cx, cy))

                if crossing == "ENTRY" or (is_reentry and crossing == "ENTRY"):
                    evt_type = "REENTRY" if is_reentry else "ENTRY"
                    seq = self._increment_seq(visitor_id)
                    event = self.emitter.build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=visitor_id,
                        event_type=evt_type,
                        timestamp=timestamp,
                        zone_id=None,
                        dwell_ms=0,
                        is_staff=is_staff,
                        confidence=conf,
                        queue_depth=None,
                        sku_zone=None,
                        session_seq=seq,
                    )
                    self.emitter.emit(event)
                    events_emitted += 1

                elif crossing == "EXIT":
                    seq = self._increment_seq(visitor_id)
                    event = self.emitter.build_event(
                        store_id=self.store_id,
                        camera_id=self.camera_id,
                        visitor_id=visitor_id,
                        event_type="EXIT",
                        timestamp=timestamp,
                        zone_id=None,
                        dwell_ms=0,
                        is_staff=is_staff,
                        confidence=conf,
                        queue_depth=None,
                        sku_zone=None,
                        session_seq=seq,
                    )
                    self.emitter.emit(event)
                    events_emitted += 1
                    self.exited_visitors[visitor_id] = datetime.fromisoformat(
                        timestamp.replace("Z", "+00:00")
                    )
                    self.tracker.mark_exited(track_id, timestamp)

                # Zone tracking (for non-entry cameras or floor camera)
                current_zone = self._get_zone_for_centroid(cx, cy)
                prev_zone = session.get("current_zone")

                if current_zone != prev_zone:
                    if prev_zone is not None:
                        # Emit ZONE_EXIT
                        zone_entry = session.get("zone_entry_time")
                        dwell_ms = 0
                        if zone_entry:
                            try:
                                t_entry = datetime.fromisoformat(zone_entry.replace("Z", "+00:00"))
                                t_now = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                                dwell_ms = int((t_now - t_entry).total_seconds() * 1000)
                            except Exception:
                                pass
                        seq = self._increment_seq(visitor_id)
                        sku = self._get_sku_zone(prev_zone)
                        event = self.emitter.build_event(
                            store_id=self.store_id,
                            camera_id=self.camera_id,
                            visitor_id=visitor_id,
                            event_type="ZONE_EXIT",
                            timestamp=timestamp,
                            zone_id=prev_zone,
                            dwell_ms=dwell_ms,
                            is_staff=is_staff,
                            confidence=conf,
                            queue_depth=None,
                            sku_zone=sku,
                            session_seq=seq,
                        )
                        self.emitter.emit(event)
                        events_emitted += 1

                    if current_zone is not None:
                        # Emit ZONE_ENTER
                        seq = self._increment_seq(visitor_id)
                        sku = self._get_sku_zone(current_zone)

                        # Check if billing zone and queue
                        queue_depth = None
                        evt_type = "ZONE_ENTER"
                        if self._is_billing_zone(current_zone):
                            queue_depth = self._estimate_queue_depth(active_tracks, current_zone)
                            if queue_depth and queue_depth > 0:
                                evt_type = "BILLING_QUEUE_JOIN"

                        event = self.emitter.build_event(
                            store_id=self.store_id,
                            camera_id=self.camera_id,
                            visitor_id=visitor_id,
                            event_type=evt_type,
                            timestamp=timestamp,
                            zone_id=current_zone,
                            dwell_ms=0,
                            is_staff=is_staff,
                            confidence=conf,
                            queue_depth=queue_depth,
                            sku_zone=sku,
                            session_seq=seq,
                        )
                        self.emitter.emit(event)
                        events_emitted += 1

                    session["current_zone"] = current_zone
                    session["zone_entry_time"] = timestamp if current_zone else None

                # ZONE_DWELL: emit every 30s of continuous dwell
                if current_zone is not None:
                    zone_entry_str = session.get("zone_entry_time")
                    if zone_entry_str:
                        try:
                            t_entry = datetime.fromisoformat(zone_entry_str.replace("Z", "+00:00"))
                            t_now = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                            elapsed = (t_now - t_entry).total_seconds()

                            last_dwell_key = f"{visitor_id}:{current_zone}"
                            last_emit = self.last_dwell_emit.get(last_dwell_key, t_entry)
                            since_last = (t_now - last_emit).total_seconds()

                            if elapsed >= 30 and since_last >= 30:
                                seq = self._increment_seq(visitor_id)
                                sku = self._get_sku_zone(current_zone)
                                event = self.emitter.build_event(
                                    store_id=self.store_id,
                                    camera_id=self.camera_id,
                                    visitor_id=visitor_id,
                                    event_type="ZONE_DWELL",
                                    timestamp=timestamp,
                                    zone_id=current_zone,
                                    dwell_ms=int(elapsed * 1000),
                                    is_staff=is_staff,
                                    confidence=conf,
                                    queue_depth=None,
                                    sku_zone=sku,
                                    session_seq=seq,
                                )
                                self.emitter.emit(event)
                                events_emitted += 1
                                self.last_dwell_emit[last_dwell_key] = t_now
                        except Exception:
                            pass

                self.tracker.update_centroid(track_id, (cx, cy))

            if frame_num % (process_every * 100) == 0:
                pct = frame_num / total_frames * 100
                logger.info(f"Progress: {pct:.1f}% ({frame_num}/{total_frames}) events={events_emitted}")

        cap.release()
        self.emitter.flush()
        logger.info(f"Done. Total events emitted: {events_emitted}")
        return events_emitted

    def _detect_frame(self, frame: np.ndarray, frame_num: int) -> list[dict]:
        """Run YOLO detection on a frame. Returns list of person bboxes."""
        if self.model is None:
            return self._mock_detections(frame, frame_num)

        results = self.model(frame, classes=[0], verbose=False)  # class 0 = person
        detections = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                # Do NOT drop low-confidence detections — flag them instead
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "low_confidence": conf < self.confidence_threshold,
                })
        return detections

    def _mock_detections(self, frame: np.ndarray, frame_num: int) -> list[dict]:
        """Mock detections for testing without GPU/model."""
        h, w = frame.shape[:2]
        # Simulate 0-3 people moving across frame
        n = (frame_num // 30) % 4
        detections = []
        for i in range(n):
            x = (frame_num * 3 + i * 200) % (w - 80)
            y = h // 2 + i * 40
            detections.append({
                "bbox": [x, y, x + 60, y + 120],
                "confidence": 0.85,
                "low_confidence": False,
            })
        return detections

    def _get_sku_zone(self, zone_id: Optional[str]) -> Optional[str]:
        if zone_id is None:
            return None
        for z in self.zones:
            if z["zone_id"] == zone_id:
                return z.get("sku_zone", zone_id)
        return zone_id

    def _is_billing_zone(self, zone_id: Optional[str]) -> bool:
        if zone_id is None:
            return False
        return "BILLING" in zone_id.upper() or "CHECKOUT" in zone_id.upper()

    def _estimate_queue_depth(self, active_tracks: list, zone_id: str) -> int:
        """Count number of active tracks currently in the billing zone."""
        count = 0
        for track in active_tracks:
            bbox = track["bbox"]
            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)
            if self._get_zone_for_centroid(cx, cy) == zone_id:
                count += 1
        return max(0, count - 1)  # subtract self


def load_layout(layout_path: str) -> dict:
    with open(layout_path) as f:
        return json.load(f)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(description="Store Intelligence Detection Pipeline")
    parser.add_argument("--clip", required=True, help="Path to CCTV clip")
    parser.add_argument("--store", required=True, help="Store ID e.g. STORE_BLR_002")
    parser.add_argument("--camera", required=True, help="Camera ID e.g. CAM_ENTRY_01")
    parser.add_argument("--layout", required=True, help="Path to store_layout.json")
    parser.add_argument("--output", required=True, help="Output events JSONL path")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--start-time", default=None, help="Clip start time ISO-8601")
    parser.add_argument("--confidence", type=float, default=0.35)
    args = parser.parse_args()

    layout = load_layout(args.layout)
    pipeline = DetectionPipeline(
        store_id=args.store,
        camera_id=args.camera,
        store_layout=layout,
        output_path=args.output,
        clip_start_time=args.start_time,
        model_path=args.model,
        confidence_threshold=args.confidence,
    )
    n = pipeline.process_clip(args.clip)
    print(f"Emitted {n} events → {args.output}")


if __name__ == "__main__":
    main()
