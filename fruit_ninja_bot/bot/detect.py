"""
detect.py
Hybrid object detection + simple centroid tracking (per spec).

Primary fast path:
  - Multi-color HSV thresholding + contour blob detection for fruits/powerups
Fallback / bomb classifier:
  - Contour properties: area, circularity, color stats, smoke/fuse trail detection
  - Explicitly isolates bombs into "no-fly" objects

Outputs tracked objects with stable IDs so prediction can work on trajectories.
"""
import os
import time
import math
import cv2
import numpy as np
from collections import defaultdict, deque
from typing import List, Dict, Tuple, Optional, Any

from .config import get, load_config

# -------------------- Data structures --------------------

class TrackedObject:
    """Lightweight tracked object with history for prediction."""
    def __init__(self, obj_id: int, obj_type: str, center: Tuple[int, int], bbox: Tuple[int, int, int, int],
                 area: float, confidence: float = 0.8, color_name: str = "unknown"):
        self.id = obj_id
        self.type = obj_type          # "fruit", "bomb", "powerup"
        self.center = center
        self.bbox = bbox              # (x1, y1, x2, y2)
        self.area = area
        self.confidence = confidence
        self.color_name = color_name
        self.history: deque = deque(maxlen=8)  # (t, x, y)
        self.last_seen = time.time()
        self.hits = 1
        self.lost = 0
        self.peak_y: Optional[float] = None   # will be computed by predictor later

    def update(self, center: Tuple[int, int], bbox: Tuple[int, int, int, int], area: float):
        self.center = center
        self.bbox = bbox
        self.area = area
        self.last_seen = time.time()
        self.hits += 1
        self.lost = 0
        self.history.append((self.last_seen, center[0], center[1]))

    def mark_lost(self):
        self.lost += 1

    @property
    def is_alive(self) -> bool:
        return self.lost <= get("tracking.max_lost_frames", 6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "center": self.center,
            "bbox": self.bbox,
            "area": self.area,
            "confidence": self.confidence,
            "color_name": self.color_name,
            "hits": self.hits,
            "lost": self.lost,
            "history": list(self.history),
        }


# -------------------- Core Detection --------------------

def _get_hsv_ranges() -> Dict[str, List]:
    """Load HSV ranges from config."""
    cfg = get("detection.hsv_ranges", {})
    ranges = {}
    for name, bounds in cfg.items():
        if len(bounds) == 2:
            ranges[name] = [(np.array(bounds[0]), np.array(bounds[1]))]
        elif len(bounds) == 4:  # red wrap
            ranges[name] = [
                (np.array(bounds[0]), np.array(bounds[1])),
                (np.array(bounds[2]), np.array(bounds[3])),
            ]
    return ranges


def _contour_features(contour) -> Dict[str, float]:
    area = cv2.contourArea(contour)
    if area < 1:
        return {"circularity": 0, "aspect": 0, "solidity": 0}
    perimeter = cv2.arcLength(contour, True)
    circularity = (4 * math.pi * area) / (perimeter * perimeter + 1e-6)

    x, y, w, h = cv2.boundingRect(contour)
    aspect = max(w, h) / max(1.0, min(w, h))
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull) if hull is not None else area
    solidity = area / (hull_area + 1e-6)
    return {
        "circularity": circularity,
        "aspect": aspect,
        "solidity": solidity,
        "w": w, "h": h
    }


def _compute_color_stats(roi_bgr: np.ndarray) -> Dict[str, float]:
    """Simple stats inside the blob for bomb vs fruit discrimination."""
    if roi_bgr.size == 0:
        return {"mean_v": 0, "std_h": 0, "std_s": 0, "std_v": 0}
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return {
        "mean_v": float(np.mean(v)),
        "std_h": float(np.std(h)),
        "std_s": float(np.std(s)),
        "std_v": float(np.std(v)),
    }


def _has_smoke_trail(frame: np.ndarray, center: Tuple[int, int], bbox: Tuple[int, int, int, int]) -> bool:
    """
    Heuristic: look for a small region of dark pixels "above" or "trailing" the object.
    Bombs often have a thin dark smoke/fuse trail.
    """
    if not get("detection.shape.smoke_trail_check", True):
        return False
    x1, y1, x2, y2 = bbox
    cx, cy = center
    # Sample a small region above the object (where fuse/smoke usually is)
    trail_top = max(0, y1 - 18)
    trail_bottom = max(0, y1 + 4)
    trail_left = max(0, cx - 6)
    trail_right = min(frame.shape[1], cx + 6)
    if trail_bottom <= trail_top or trail_right <= trail_left:
        return False
    roi = frame[trail_top:trail_bottom, trail_left:trail_right]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark_ratio = np.mean(gray < get("detection.shape.smoke_trail_dark_threshold", 70))
    return dark_ratio > 0.22


def _classify_blob(frame: np.ndarray, contour, center: Tuple[int, int], bbox: Tuple[int, int, int, int],
                   area: float, hsv_mean_v: float) -> Tuple[str, float, str]:
    """
    Return (type, confidence, color_or_label)
    Uses shape + color stats to avoid swiping bombs at all costs.
    """
    feats = _contour_features(contour)
    circularity = feats["circularity"]
    aspect = feats["aspect"]

    # Extract small roi for color stats
    x1, y1, x2, y2 = bbox
    roi = frame[y1:y2, x1:x2]
    stats = _compute_color_stats(roi)

    smoke = _has_smoke_trail(frame, center, bbox)

    # Only allow smoke signal to matter for objects that are themselves fairly dark
    # (prevents black test bg + bright fruits from being mislabeled)
    effective_smoke = smoke and stats.get("mean_v", 200) < 130

    # Bomb heuristics (strict — we err on the side of calling something a bomb)
    is_likely_bomb = False
    bomb_conf = 0.0

    if area < get("detection.max_bomb_area", 6000) and area > get("detection.min_bomb_area", 120):
        if circularity > 0.55 and aspect < 1.9:
            dark = stats["mean_v"] < 95
            low_var = stats["std_v"] < get("detection.shape.bomb_max_color_variance", 35)
            if dark or effective_smoke:
                is_likely_bomb = True
                bomb_conf = 0.78
                if effective_smoke:
                    bomb_conf = 0.93
            if low_var and dark:
                is_likely_bomb = True
                bomb_conf = max(bomb_conf, 0.82)

    if is_likely_bomb:
        return "bomb", min(0.98, bomb_conf), "bomb"

    # Fruit / powerup
    # High color variance is a strong fruit signal
    if stats.get("std_v", 0) > 18 or stats.get("std_s", 0) > 15:
        return "fruit", 0.81, "fruit"

    min_circ = get("detection.shape.min_circularity", 0.65)
    if circularity < min_circ * 0.6 and aspect > 2.8:
        pass

    return "fruit", 0.78, "fruit"


def _detect_color_blobs(frame: np.ndarray, hsv: np.ndarray) -> List[Dict]:
    """Primary HSV + contour pipeline."""
    detections = []
    hsv_ranges = _get_hsv_ranges()

    min_area = get("detection.min_fruit_area", 180)
    max_area = get("detection.max_fruit_area", 8500)

    for color_name, range_list in hsv_ranges.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in range_list:
            mask |= cv2.inRange(hsv, lower, upper)

        # Clean up
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            bbox = (x, y, x + w, y + h)

            # Quick pass stats
            roi = frame[y:y+h, x:x+w]
            cstats = _compute_color_stats(roi)

            # Initial label
            obj_type, conf, _ = _classify_blob(frame, cnt, (cx, cy), bbox, area, cstats["mean_v"])

            detections.append({
                "center": (cx, cy),
                "bbox": bbox,
                "area": area,
                "color_name": color_name,
                "type": obj_type,
                "confidence": conf,
                "contour": cnt,
            })
    return detections


def _detect_bombs(frame: np.ndarray, hsv: np.ndarray) -> List[Dict]:
    """Dedicated bomb mask (very dark) + strong shape validation."""
    detections = []
    bcfg = get("detection.bomb_hsv", {})
    lower = np.array(bcfg.get("lower", [0, 0, 0]))
    upper = np.array(bcfg.get("upper", [180, 80, 70]))

    mask = cv2.inRange(hsv, lower, upper)

    # Light morphology to avoid swallowing the whole dark background
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    min_a = get("detection.min_bomb_area", 120)
    max_a = get("detection.max_bomb_area", 6000)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_a or area > max_a:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(cnt)
        bbox = (x, y, x + w, y + h)

        obj_type, conf, _ = _classify_blob(frame, cnt, (cx, cy), bbox, area, 35)
        if obj_type == "bomb":
            detections.append({
                "center": (cx, cy),
                "bbox": bbox,
                "area": area,
                "color_name": "bomb",
                "type": "bomb",
                "confidence": max(conf, 0.75),
                "contour": cnt,
            })

    # Fallback: find very dark round objects via grayscale (helps when background is also dark)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY_INV)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8), iterations=1)

    contours2, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours2:
        a = cv2.contourArea(cnt)
        if a < min_a or a > max_a:
            continue
        if a > 12000:
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0: continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(cnt)
        bbox = (x, y, x+w, y+h)
        roi_g = gray[y:y+h, x:x+w]
        if roi_g.size == 0 or np.mean(roi_g) > 60:
            continue
        obj_type, conf, _ = _classify_blob(frame, cnt, (cx, cy), bbox, a, float(np.mean(roi_g)))
        if obj_type == "bomb":
            if not any(abs(cx - d["center"][0]) < 8 and abs(cy - d["center"][1]) < 8 for d in detections):
                detections.append({
                    "center": (cx, cy), "bbox": bbox, "area": a,
                    "color_name": "bomb", "type": "bomb",
                    "confidence": max(conf, 0.70), "contour": cnt
                })
    return detections


def _detect_powerups(frame: np.ndarray, hsv: np.ndarray) -> List[Dict]:
    detections = []
    pcfg = get("detection.powerup_hsv", {})
    min_a = get("detection.min_powerup_area", 150)

    for pname, bounds in pcfg.items():
        lower = np.array(bounds["lower"])
        upper = np.array(bounds["upper"])
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_a:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            detections.append({
                "center": (cx, cy),
                "bbox": (x, y, x + w, y + h),
                "area": area,
                "color_name": pname,
                "type": "powerup",
                "confidence": 0.78,
                "contour": cnt,
            })
    return detections


def detect_objects(frame: np.ndarray) -> List[Dict]:
    """
    Main entry point.
    Returns raw detections (before tracking):
      [{"center": (x,y), "bbox": ..., "area":, "type": "fruit|bomb|powerup", "color_name":, "confidence":, ...}]
    """
    if frame is None:
        return []

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    color_dets = _detect_color_blobs(frame, hsv)
    bomb_dets = _detect_bombs(frame, hsv)
    power_dets = _detect_powerups(frame, hsv)

    # Combine, with bomb priority (if a blob could be both, keep as bomb)
    all_raw = []
    used_centers = set()

    for d in bomb_dets + color_dets + power_dets:
        cx, cy = d["center"]
        key = (cx // 3, cy // 3)  # coarse dedup
        if key in used_centers:
            continue
        used_centers.add(key)
        all_raw.append(d)

    return all_raw


# -------------------- Simple Centroid Tracker --------------------

class CentroidTracker:
    """
    Lightweight ID-stable tracker (no Kalman — spec asks for simple centroid).
    Assigns by nearest neighbor within max_distance.
    """

    def __init__(self):
        load_config()
        self.next_id = 1
        self.tracks: Dict[int, TrackedObject] = {}
        self.max_dist = get("tracking.max_distance", 65)
        self.min_hits = get("tracking.min_hits_to_confirm", 2)

    def update(self, raw_detections: List[Dict]) -> List[TrackedObject]:
        now = time.time()
        if not raw_detections:
            # age everything
            for t in list(self.tracks.values()):
                t.mark_lost()
                if not t.is_alive:
                    del self.tracks[t.id]
            return [t for t in self.tracks.values() if t.hits >= self.min_hits]

        # Predict current centers from existing tracks (simple: use last known)
        unmatched_dets = list(raw_detections)
        matched = []

        # 1. Match existing tracks
        for tid, track in list(self.tracks.items()):
            best_dist = self.max_dist + 1
            best_idx = -1
            tc = track.center
            for i, det in enumerate(unmatched_dets):
                dist = math.hypot(det["center"][0] - tc[0], det["center"][1] - tc[1])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i
            if best_idx >= 0:
                det = unmatched_dets.pop(best_idx)
                track.update(det["center"], det["bbox"], det["area"])
                # Allow type upgrade (rare)
                if det["type"] == "bomb":
                    track.type = "bomb"
                matched.append(tid)

        # 2. Age unmatched tracks
        for tid, track in list(self.tracks.items()):
            if tid not in matched:
                track.mark_lost()
                if not track.is_alive:
                    del self.tracks[tid]

        # 3. Create new tracks for remaining detections
        for det in unmatched_dets:
            obj = TrackedObject(
                obj_id=self.next_id,
                obj_type=det["type"],
                center=det["center"],
                bbox=det["bbox"],
                area=det["area"],
                confidence=det.get("confidence", 0.75),
                color_name=det.get("color_name", "unknown"),
            )
            obj.history.append((now, det["center"][0], det["center"][1]))
            self.tracks[self.next_id] = obj
            self.next_id += 1

        # Return only reasonably confirmed objects
        confirmed = [t for t in self.tracks.values()
                     if t.hits >= self.min_hits and t.is_alive]
        return confirmed

    def reset(self):
        self.tracks.clear()
        self.next_id = 1


# -------------------- Debug Visualization --------------------

def draw_debug_overlay(frame: np.ndarray, tracked: List[TrackedObject],
                       planned_swipes: List[List[Tuple[int, int]]] = None,
                       bomb_zones: List = None) -> np.ndarray:
    """Draws rich debug view for --debug mode."""
    if frame is None:
        return frame
    vis = frame.copy()

    for obj in tracked:
        x, y = obj.center
        x1, y1, x2, y2 = obj.bbox
        color = (0, 0, 255) if obj.type == "bomb" else (0, 200, 0)
        if obj.type == "powerup":
            color = (255, 200, 0)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.circle(vis, (x, y), 5, color, -1)

        label = f"#{obj.id} {obj.type[:1].upper()}"
        if obj.color_name and obj.color_name != "unknown":
            label += f" {obj.color_name}"
        cv2.putText(vis, label, (x - 18, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

        # Draw short history trail
        if len(obj.history) >= 2:
            pts = [(int(h[1]), int(h[2])) for h in obj.history]
            for i in range(1, len(pts)):
                cv2.line(vis, pts[i-1], pts[i], (180, 180, 180), 1)

    # Planned swipe lines (later filled by planner)
    if planned_swipes:
        for swipe in planned_swipes:
            if len(swipe) >= 2:
                for i in range(1, len(swipe)):
                    cv2.line(vis, swipe[i-1], swipe[i], (0, 140, 255), 2)
                cv2.circle(vis, swipe[0], 4, (0, 255, 255), -1)
                cv2.circle(vis, swipe[-1], 4, (0, 255, 255), -1)

    if bomb_zones:
        for zone in bomb_zones:
            # zone expected as (cx, cy, radius)
            cv2.circle(vis, (int(zone[0]), int(zone[1])), int(zone[2]),
                       (0, 0, 180), 1)

    return vis


# -------------------- Standalone test --------------------
if __name__ == "__main__":
    print("detect.py standalone test — requires a running game + calibrated region.")
    print("Use main.py --debug for full visual loop.")
