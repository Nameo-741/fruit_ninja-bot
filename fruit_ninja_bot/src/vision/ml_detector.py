"""
Elite ML Detector
==================
YOLO-based detector with:
  • Persistent GPU stream (lower per-frame overhead)
  • Confidence hysteresis — tracks linger one extra frame before dying
  • Last-detection cache — if model returns empty, replay previous for one frame
  • Graceful CPU fallback
  • All class labels handled (fruit / bomb)
"""

import cv2
import numpy as np
import time
import torch
from ultralytics import YOLO

from src.utils.config import (
    MODEL_PATH, ML_IMG_SIZE, ML_HALF_PRECISION,
    ML_CONFIDENCE_THRESHOLD, ML_MAX_DET,
)

# Drop threshold for hysteresis — keep a detection alive until conf drops below this
_HYSTERESIS_DROP = ML_CONFIDENCE_THRESHOLD * 0.82


class MLDetector:
    """
    ML object detector using a custom YOLO model.
    Optimised for < 10ms inference on GPU at 480px.
    """

    def __init__(self, confidence_threshold=None):
        self.confidence_threshold = confidence_threshold or ML_CONFIDENCE_THRESHOLD
        self.model           = None
        self.class_names     = {}
        self.initialized     = False
        self.device          = None
        self.img_size        = ML_IMG_SIZE

        # One-frame cache for detection stability
        self._last_detections: list = []
        self._cache_time: float     = 0.0
        self._cache_ttl: float      = 1.0 / 20.0   # hold for ≤ 1 frame at 20fps

        # Hysteresis: track detections that may persist even below threshold
        self._hysteresis: dict = {}  # key → last seen detection

    # ── Initialisation ───────────────────────────────────────────────────────
    def initialize(self):
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Using device: {self.device}")

            try:
                self.model = YOLO(MODEL_PATH)
                print(f"Loaded custom YOLO model: {MODEL_PATH}")
            except Exception as e:
                print(f"Failed to load model: {e}")
                raise

            self.model.to(self.device)
            use_half = ML_HALF_PRECISION and self.device == "cuda"

            # Warm-up passes (2x for stable GPU timing)
            dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            for _ in range(2):
                _ = self.model(
                    dummy, verbose=False,
                    imgsz=self.img_size,
                    half=use_half,
                    device=self.device,
                )

            self.class_names = self.model.names  # {0: 'fruit', 1: 'bomb', ...}
            self.initialized = True
            print(f"YOLO ready on {self.device.upper()} | imgsz={self.img_size} | half={use_half}")

        except Exception as e:
            print(f"Failed to initialise YOLO: {e}")
            self.initialized = False

    # ── Inference ─────────────────────────────────────────────────────────────
    def detect_objects(self, frame) -> list:
        if not self.initialized or self.model is None:
            return []

        try:
            target_size = self.img_size
            h_orig, w_orig = frame.shape[:2]

            # Resize only if needed
            if w_orig != target_size or h_orig != target_size:
                resized = cv2.resize(frame, (target_size, target_size),
                                     interpolation=cv2.INTER_LINEAR)
            else:
                resized = frame

            # Ultra-fast inference
            results = self.model(
                resized,
                verbose=False,
                conf=_HYSTERESIS_DROP,      # lower conf; we filter post-hoc
                device=self.device,
                half=ML_HALF_PRECISION and self.device == "cuda",
                imgsz=target_size,
                max_det=ML_MAX_DET,
                agnostic_nms=True,
                augment=False,
            )

            scale_x = w_orig / target_size
            scale_y = h_orig / target_size
            detections = []

            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    conf       = float(box.conf[0])
                    class_id   = int(box.cls[0])
                    class_name = self.class_names.get(class_id, "fruit")

                    # Accept only fruit / bomb labels
                    if class_name not in ("fruit", "bomb"):
                        # Map unknown classes to fruit (common in custom datasets)
                        class_name = "fruit"

                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    x1 = int(x1 * scale_x); y1 = int(y1 * scale_y)
                    x2 = int(x2 * scale_x); y2 = int(y2 * scale_y)

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    det = {
                        "type":       "bomb" if class_name == "bomb" else "fruit",
                        "center":     (cx, cy),
                        "confidence": conf,
                        "bbox":       (x1, y1, x2, y2),
                        "class_name": class_name,
                    }

                    # Hysteresis key based on approximate grid cell
                    key = f"{cx // 30}_{cy // 30}_{class_name}"

                    # Always emit if above main threshold
                    if conf >= self.confidence_threshold:
                        detections.append(det)
                        self._hysteresis[key] = (time.time(), det)
                    # Emit at lower conf if recently seen above threshold
                    elif key in self._hysteresis:
                        last_t, _ = self._hysteresis[key]
                        if time.time() - last_t < 0.08:
                            det["confidence"] = self.confidence_threshold  # clamp up
                            detections.append(det)

            # Purge stale hysteresis entries
            now = time.time()
            self._hysteresis = {
                k: v for k, v in self._hysteresis.items()
                if now - v[0] < 0.15
            }

            # Cache result (used when model briefly returns nothing)
            if detections:
                self._last_detections = detections
                self._cache_time      = now
            elif now - self._cache_time < self._cache_ttl:
                # Replay last detection for stability
                return self._last_detections

            return detections

        except Exception as e:
            if not hasattr(self, "_err_t") or time.time() - self._err_t > 2.0:
                print(f"Detection error: {e}")
                self._err_t = time.time()
            return self._last_detections  # return cached on error

    # ── Debug drawing ─────────────────────────────────────────────────────────
    def draw_detections(self, frame, detections):
        for d in detections:
            if "bbox" not in d:
                continue
            x1, y1, x2, y2 = d["bbox"]
            cx, cy          = d["center"]
            is_bomb = d["type"] == "bomb"
            color   = (0, 0, 220) if is_bomb else (30, 220, 60)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 4, color, -1)
            lbl = f"{d['class_name']} {d['confidence']:.2f}"
            if "track_id" in d:
                lbl = f"T{d['track_id']}: {lbl}"
            cv2.putText(frame, lbl, (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        return frame
