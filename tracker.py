"""
tracker.py — Per-track dwell time measurement.

Maintains state for each YOLO track ID:
  - first_seen: timestamp when ID first appeared
  - last_seen:  last frame timestamp (to detect exits)
  - elapsed:    seconds since first_seen
  - alerted:    whether alert has been triggered for this track
  - embedding:  most recent valid embedding
  - bbox:       most recent bounding box

Tracks are pruned after being absent for GRACE_PERIOD seconds.
"""

import time
from typing import Dict, List, Optional
import numpy as np


GRACE_PERIOD = 3.0  # seconds before removing a lost track


class DwellTracker:
    def __init__(self, threshold_seconds: int = 60):
        self.threshold_seconds = threshold_seconds
        self._tracks: Dict[int, Dict] = {}
        self.total_seen: int = 0

    def update(self, detections: List[Dict]):
        """
        Update tracker with current frame detections.
        detections: list from FaceDetector.detect()
        """
        now = time.time()
        seen_ids = set()

        for det in detections:
            tid = det["track_id"]
            seen_ids.add(tid)

            if tid not in self._tracks:
                # New track
                self._tracks[tid] = {
                    "first_seen": now,
                    "last_seen": now,
                    "elapsed": 0.0,
                    "alerted": False,
                    "embedding": det.get("embedding"),
                    "bbox": det.get("bbox"),
                    "conf": det.get("conf", 0.0),
                }
                self.total_seen += 1
            else:
                # Existing track: update timing and data
                track = self._tracks[tid]
                track["last_seen"] = now
                track["elapsed"] = now - track["first_seen"]
                track["bbox"] = det.get("bbox", track["bbox"])
                track["conf"] = det.get("conf", track["conf"])

                # Update embedding only if new one is available
                new_emb = det.get("embedding")
                if new_emb is not None:
                    track["embedding"] = new_emb

        # Prune stale tracks (not seen for GRACE_PERIOD)
        stale = [
            tid for tid, t in self._tracks.items()
            if tid not in seen_ids and (now - t["last_seen"]) > GRACE_PERIOD
        ]
        for tid in stale:
            del self._tracks[tid]

    def get_active(self) -> Dict[int, Dict]:
        """
        Return all currently active (non-pruned) tracks.
        Each track: {first_seen, last_seen, elapsed, alerted, embedding, bbox, conf}
        """
        now = time.time()
        active = {}
        for tid, t in self._tracks.items():
            if (now - t["last_seen"]) <= GRACE_PERIOD:
                # Refresh elapsed for display
                t["elapsed"] = now - t["first_seen"]
                active[tid] = t
        return active

    def mark_alerted(self, track_id: int):
        """Mark a track as having been alerted (prevents duplicate emails)."""
        if track_id in self._tracks:
            self._tracks[track_id]["alerted"] = True

    def reset_track(self, track_id: int):
        """Reset a track's timer (e.g., if person left and returned)."""
        if track_id in self._tracks:
            self._tracks[track_id]["first_seen"] = time.time()
            self._tracks[track_id]["alerted"] = False

    def clear(self):
        """Remove all tracks."""
        self._tracks.clear()

    @property
    def track_count(self) -> int:
        return len(self._tracks)
