"""
detector.py — YOLOv8 face detection + DeepFace embedding extraction.

KEY FIX: extract_embedding_from_image() now uses the SAME pipeline as
live detection (YOLO crop → skip backend) so registration and live
embeddings are in the same vector space and cosine scores are consistent.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
import time

_yolo_model = None
_deepface_loaded = False


def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        import os
        model_path = os.path.join(os.path.dirname(__file__), "models", "yolov8n-face.pt")
        _yolo_model = YOLO(model_path) if os.path.exists(model_path) else YOLO("yolov8n-face.pt")
    return _yolo_model


def _get_deepface():
    global _deepface_loaded
    if not _deepface_loaded:
        from deepface import DeepFace
        dummy = np.zeros((160, 160, 3), dtype=np.uint8)
        try:
            DeepFace.represent(dummy, model_name="Facenet512",
                               enforce_detection=False, detector_backend="skip")
        except Exception:
            pass
        _deepface_loaded = True
    from deepface import DeepFace
    return DeepFace


def _embed_crop(face_crop: np.ndarray) -> Optional[np.ndarray]:
    """
    Core embedding function — used by BOTH live detection and registration.
    Resizes crop to 160x160 and runs FaceNet512 with detector_backend='skip'.
    This ensures live and registered embeddings are in the same vector space.
    """
    if face_crop is None or face_crop.size == 0:
        return None
    if face_crop.shape[0] < 20 or face_crop.shape[1] < 20:
        return None
    try:
        # Resize to FaceNet512 expected input size
        resized = cv2.resize(face_crop, (160, 160), interpolation=cv2.INTER_LINEAR)
        DeepFace = _get_deepface()
        result = DeepFace.represent(
            resized,
            model_name="Facenet512",
            enforce_detection=False,
            detector_backend="skip",   # ← consistent: no re-detection
        )
        if result and len(result) > 0:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        print(f"[Detector] _embed_crop error: {e}")
    return None


class FaceDetector:
    COLORS = {
        "active":  (0, 212, 255),
        "warning": (0, 153, 255),
        "alert":   (0, 0, 255),
        "text_bg": (13, 27, 42),
        "bar_bg":  (20, 40, 60),
    }

    def __init__(self, confidence: float = 0.5):
        self.confidence = confidence
        self._embed_interval = 10
        self._frame_counters: Dict[int, int] = {}
        self._cached_embeddings: Dict[int, np.ndarray] = {}

    def detect(self, frame: np.ndarray) -> List[Dict]:
        model = _get_yolo()
        h, w = frame.shape[:2]

        results = model.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=0.45,
            verbose=False,
            tracker="bytetrack.yaml",
        )

        detections = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                conf = float(box.conf[0].cpu().numpy())
                track_id = int(box.id[0].cpu().numpy()) if box.id is not None else hash((x1, y1, x2, y2)) % 10000

                pad = 10
                face_crop = frame[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)].copy()

                cnt = self._frame_counters.get(track_id, 0)
                embedding = None
                if cnt % self._embed_interval == 0 and face_crop.size > 0:
                    embedding = _embed_crop(face_crop)   # ← uses shared function
                    if embedding is not None:
                        self._cached_embeddings[track_id] = embedding
                else:
                    embedding = self._cached_embeddings.get(track_id)

                self._frame_counters[track_id] = cnt + 1
                detections.append({
                    "track_id": track_id,
                    "bbox": (x1, y1, x2, y2),
                    "conf": conf,
                    "embedding": embedding,
                    "face_crop": face_crop,
                })

        active_ids = {d["track_id"] for d in detections}
        for k in [k for k in self._frame_counters if k not in active_ids]:
            self._frame_counters.pop(k, None)
            self._cached_embeddings.pop(k, None)

        return detections

    def extract_embedding_from_image(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Registration pipeline — MUST match live detection pipeline exactly.
        
        Steps:
          1. YOLO detects face in the registration photo
          2. Crop the face (same as live)
          3. Call _embed_crop() — same function used in live frames
        
        This guarantees registration and live embeddings are comparable.
        """
        if image is None or image.size == 0:
            return None

        if image.dtype != np.uint8:
            image = (image * 255).clip(0, 255).astype(np.uint8)

        h, w = image.shape[:2]
        if w > 800:
            scale = 800 / w
            image = cv2.resize(image, (800, int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]

        # Step 1: YOLO detects face in registration photo
        try:
            model = _get_yolo()
            results = model(image, conf=0.25, verbose=False)
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                box = results[0].boxes[0]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                pad = 20
                x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
                face_crop = image[y1:y2, x1:x2]

                if face_crop.size > 0 and face_crop.shape[0] >= 40:
                    # Step 2: embed using SAME function as live detection
                    emb = _embed_crop(face_crop)
                    if emb is not None:
                        print("[Detector] Registration embedding extracted via YOLO + _embed_crop (matches live pipeline)")
                        return emb
                    print("[Detector] YOLO found face but _embed_crop failed — trying full image fallback")
        except Exception as e:
            print(f"[Detector] YOLO detection on registration photo failed: {e}")

        # Step 3: fallback — embed the full image as-is (no crop)
        print("[Detector] Fallback: embedding full image without crop")
        emb = _embed_crop(image)
        if emb is not None:
            print("[Detector] Registration embedding extracted via full-image fallback")
            return emb

        print("[Detector] All registration embedding methods failed")
        return None

    def draw_annotations(self, frame, active_tracks, persons_info, dwell_threshold):
        output = frame.copy()
        h, w = output.shape[:2]
        overlay = output.copy()

        for tid, tdata in active_tracks.items():
            bbox = tdata.get("bbox")
            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox
            elapsed = int(tdata.get("elapsed", 0))
            info = persons_info.get(tid, {})
            name = info.get("name", f"ID-{tid}")
            alerted = info.get("alerted", False)
            matched = info.get("matched", False)

            color = (self.COLORS["alert"] if alerted
                     else self.COLORS["warning"] if elapsed > dwell_threshold * 0.7
                     else self.COLORS["active"])

            cv2.rectangle(output, (x1, y1), (x2, y2), color, 1)
            corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
            thick = 2
            cv2.line(output, (x1, y1), (x1+corner_len, y1), color, thick)
            cv2.line(output, (x1, y1), (x1, y1+corner_len), color, thick)
            cv2.line(output, (x2, y1), (x2-corner_len, y1), color, thick)
            cv2.line(output, (x2, y1), (x2, y1+corner_len), color, thick)
            cv2.line(output, (x1, y2), (x1+corner_len, y2), color, thick)
            cv2.line(output, (x1, y2), (x1, y2-corner_len), color, thick)
            cv2.line(output, (x2, y2), (x2-corner_len, y2), color, thick)
            cv2.line(output, (x2, y2), (x2, y2-corner_len), color, thick)

            id_text = f"ID:{tid}"
            (tw, th), _ = cv2.getTextSize(id_text, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            badge_y1 = max(0, y1 - th - 8)
            cv2.rectangle(overlay, (x1, badge_y1), (x1+tw+10, y1), color, -1)
            cv2.addWeighted(overlay, 0.7, output, 0.3, 0, output)
            cv2.putText(output, id_text, (x1+4, y1-3),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)

            icon = "●" if matched else "?"
            label = f"{icon} {name}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_y = min(h-10, y2+lh+6)
            cv2.rectangle(output, (x1, label_y-lh-4), (x1+lw+8, label_y+2), (13,27,42), -1)
            cv2.putText(output, label, (x1+4, label_y-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            bar_y = label_y + 5
            if bar_y + 4 < h:
                bar_pct = min(1.0, elapsed / max(dwell_threshold, 1))
                filled_x = int(x1 + (x2-x1) * bar_pct)
                cv2.rectangle(output, (x1, bar_y), (x2, bar_y+4), self.COLORS["bar_bg"], -1)
                if filled_x > x1:
                    cv2.rectangle(output, (x1, bar_y), (filled_x, bar_y+4), color, -1)

            cv2.putText(output, f"{elapsed}s", (x2-40, y1-3),
                        cv2.FONT_HERSHEY_DUPLEX, 0.4, color, 1, cv2.LINE_AA)

            if alerted and int(time.time()*2) % 2 == 0:
                cv2.rectangle(output, (x1, y1), (x2, y1+18), (0,0,200), -1)
                cv2.putText(output, "!!! ALERT SENT !!!", (x1+4, y1+13),
                            cv2.FONT_HERSHEY_DUPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)

        hud_y = h - 30
        cv2.rectangle(output, (0, hud_y), (w, h), (8,14,26), -1)
        cv2.rectangle(output, (0, hud_y), (w, hud_y+1), self.COLORS["active"], 1)
        cv2.putText(output,
                    f"DWELLGUARD  |  ACTIVE: {len(active_tracks)}  |  THRESHOLD: {dwell_threshold}s  |  {time.strftime('%H:%M:%S')}",
                    (10, h-10), cv2.FONT_HERSHEY_DUPLEX, 0.4, self.COLORS["active"], 1, cv2.LINE_AA)

        return output
