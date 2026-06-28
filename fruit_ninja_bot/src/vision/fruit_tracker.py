"""
Elite Fruit Tracker — Kalman Filter + Hungarian Algorithm
=========================================================
Replaces the simple EMA tracker with:
  • One OpenCV KalmanFilter per track (state = [x, y, vx, vy])
  • Adaptive gate: grows proportionally to fruit speed
  • Hungarian algorithm for optimal track-detection assignment
  • Track confidence (min-hits before exposed to the swipe loop)
  • Time-to-exit-screen estimate so the bot can prioritise urgent fruits
"""

import math
import time
import numpy as np
import cv2
from collections import deque

from src.utils.config import (
    TRACKING_BASE_GATE, TRACKING_VEL_GATE_MULT,
    TRACKING_MAX_LOST, TRACKING_MIN_HITS,
    KALMAN_PROCESS_NOISE, KALMAN_MEAS_NOISE,
    MAX_HISTORY, CAPTURE_REGION, PREDICTION_LEAD,
)

# ── screen bounds (used for time-to-exit) ─────────────────────────────────────
_FRAME_H = CAPTURE_REGION[3] - CAPTURE_REGION[1]
_FRAME_W = CAPTURE_REGION[2] - CAPTURE_REGION[0]


def _make_kalman():
    """
    4-state Kalman filter: [x, y, vx, vy]
    Measurement: [x, y]
    """
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix  = np.array([[1, 0, 0, 0],
                                       [0, 1, 0, 0]], dtype=np.float32)
    kf.transitionMatrix   = np.array([[1, 0, 1, 0],
                                       [0, 1, 0, 1],
                                       [0, 0, 1, 0],
                                       [0, 0, 0, 1]], dtype=np.float32)
    q = KALMAN_PROCESS_NOISE
    kf.processNoiseCov    = np.eye(4, dtype=np.float32) * q
    r = KALMAN_MEAS_NOISE
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * r
    kf.errorCovPost       = np.eye(4, dtype=np.float32) * 50.0
    return kf


class Track:
    """Single fruit track with Kalman filter."""

    _next_id = 0

    def __init__(self, detection, now):
        self.id        = Track._next_id
        Track._next_id += 1
        self.kf        = _make_kalman()
        self.hits      = 1          # consecutive frames detected
        self.lost      = 0          # frames without a matching detection
        self.last_seen = now
        self.history   = deque(maxlen=MAX_HISTORY)  # (t, x, y)
        self.bbox      = detection.get("bbox")
        self.confidence = detection.get("confidence", 0.7)
        self.object_type = detection.get("type", detection.get("class_name", "fruit"))
        self.class_name = detection.get("class_name", self.object_type)

        cx, cy = detection["center"]
        self.history.append((now, cx, cy))

        # Initialise Kalman state
        self.kf.statePre = np.array([[cx], [cy], [0.], [0.]], dtype=np.float32)
        self.kf.statePost = self.kf.statePre.copy()

    # ── Kalman step ─────────────────────────────────────────────────────────
    def predict(self, dt=0.04):
        """Predict next position; returns (pred_x, pred_y)."""
        # Update transition matrix with dt
        self.kf.transitionMatrix[0, 2] = np.float32(dt)
        self.kf.transitionMatrix[1, 3] = np.float32(dt)
        state = self.kf.predict()  # shape (4, 1)
        return float(state[0][0]), float(state[1][0])

    def update(self, detection, now):
        """Correct Kalman with new measurement."""
        cx, cy = detection["center"]
        meas = np.array([[np.float32(cx)], [np.float32(cy)]])
        self.kf.correct(meas)

        self.hits       = min(self.hits + 1, 999)
        self.lost       = 0
        self.last_seen  = now
        self.bbox       = detection.get("bbox")
        self.confidence = detection.get("confidence", self.confidence)
        self.object_type = detection.get("type", detection.get("class_name", self.object_type))
        self.class_name = detection.get("class_name", self.object_type)
        self.history.append((now, cx, cy))

    def mark_lost(self):
        self.lost += 1

    # ── Derived properties ───────────────────────────────────────────────────
    @property
    def is_confirmed(self):
        return self.hits >= TRACKING_MIN_HITS

    @property
    def is_dead(self):
        return self.lost > TRACKING_MAX_LOST

    @property
    def is_static(self):
        """
        True if the object has been detected for multiple frames but has barely moved.
        Useful for ignoring static UI icons/decorations.
        """
        if len(self.history) < 3:
            return False
        first_x, first_y = self.history[0][1], self.history[0][2]
        max_dist = 0.0
        for _, x, y in list(self.history)[1:]:
            dist = math.hypot(x - first_x, y - first_y)
            if dist > max_dist:
                max_dist = dist
        return max_dist < 15.0 and self.hits >= 3

    @property
    def velocity(self):
        """Smoothed (vx, vy) in px/s from Kalman state.
        statePost is shape (4,1) — access inner element with [i][0].
        """
        s = self.kf.statePost  # shape (4, 1)
        return float(s[2][0]), float(s[3][0])

    @property
    def position(self):
        """Current best estimate of fruit position."""
        s = self.kf.statePost  # shape (4, 1)
        return float(s[0][0]), float(s[1][0])

    @property
    def speed(self):
        vx, vy = self.velocity
        return math.hypot(vx, vy)

    def predicted_position(self, dt=None):
        """
        Position estimate `dt` seconds in the future.
        Uses Kalman state + velocity + gravity-assist when descending.
        """
        if dt is None:
            dt = PREDICTION_LEAD
        px, py = self.position
        vx, vy = self.velocity
        # Add gravity only when descending (threshold updated for px/sec)
        gravity = 980.0 if vy > 400.0 else 0.0
        pred_x = px + vx * dt
        pred_y = py + vy * dt + 0.5 * gravity * dt * dt
        # Clamp to sensible range
        pred_x = max(5.0, min(_FRAME_W - 5.0, pred_x))
        pred_y = max(5.0, min(_FRAME_H + 60.0, pred_y))  # allow slight below-screen
        return pred_x, pred_y

    def time_to_exit(self):
        """
        Estimate seconds until the fruit exits the bottom of the screen.
        Returns a large number if going up or already near top.
        """
        _, vy = self.velocity
        _, py = self.position
        remaining = _FRAME_H - py
        if vy <= 100.0:  # Threshold updated for px/sec
            return 99.0
        return max(0.0, remaining / vy)

    def to_dict(self):
        """Convert track to the dict format expected by the bot loop."""
        px, py = self.position
        pred_x, pred_y = self.predicted_position()
        vx, vy = self.velocity
        d = {
            "track_id":      self.id,
            "center":        (int(px), int(py)),
            "predicted_pos": (int(pred_x), int(pred_y)),
            "velocity":      (vx, vy),
            "confidence":    self.confidence,
            "class_name":    self.class_name,
            "type":          self.object_type,
            "speed":         self.speed,
            "time_to_exit":  self.time_to_exit(),
            "hits":          self.hits,
            "is_static":     self.is_static,
        }
        if self.bbox is not None:
            d["bbox"] = self.bbox
        return d


# ─── Hungarian / linear assignment (pure numpy — no scipy needed) ─────────────
def _linear_sum_assignment(cost_matrix):
    """
    Greedy row-by-row assignment (good enough for small N < 20 fruits).
    Returns (row_ind, col_ind).
    Falls back to scipy if available for larger sets.
    """
    try:
        from scipy.optimize import linear_sum_assignment as lsa
        return lsa(cost_matrix)
    except ImportError:
        pass
    # Greedy fallback
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    assigned_rows, assigned_cols = [], []
    used_cols = set()
    order = np.argsort(cost_matrix.min(axis=1))
    for r in order:
        best_c, best_v = -1, np.inf
        for c in range(n_cols):
            if c not in used_cols and cost_matrix[r, c] < best_v:
                best_v = cost_matrix[r, c]
                best_c = c
        if best_c != -1:
            assigned_rows.append(r)
            assigned_cols.append(best_c)
            used_cols.add(best_c)
    return np.array(assigned_rows), np.array(assigned_cols)


class FruitTracker:
    """
    Multi-object tracker for Fruit Ninja.
    Manages a pool of Track objects using Kalman prediction + Hungarian assignment.
    """

    def __init__(self):
        self.tracks: dict[int, Track] = {}   # track_id -> Track
        self._last_dt = 1.0 / 60.0

    # ── Main update ─────────────────────────────────────────────────────────
    def update(self, detections: list) -> list:
        """
        Call once per frame with the raw detector output.
        Returns a list of track dicts (only confirmed, alive tracks).
        """
        now = time.time()
        alive_ids = [tid for tid, t in self.tracks.items() if not t.is_dead]
        alive_tracks = [self.tracks[tid] for tid in alive_ids]

        # Calculate time step dt
        if not hasattr(self, "_last_update_t"):
            self._last_update_t = now - 1.0 / 60.0
        dt = now - self._last_update_t
        self._last_update_t = now
        # Clamp dt to sensible bounds to avoid jitter/breaks
        dt = max(0.001, min(dt, 0.100))
        self._last_dt = dt

        # ── Step 1: Predict all existing tracks ─────────────────────────────
        predictions = {}
        for t in alive_tracks:
            px, py = t.predict(dt)
            predictions[t.id] = (px, py)

        # ── Step 2: Build cost matrix (Euclidean distance) ──────────────────
        n_t = len(alive_tracks)
        n_d = len(detections)

        if n_t == 0:
            # Create new tracks for all detections
            for det in detections:
                new_t = Track(det, now)
                self.tracks[new_t.id] = new_t
            return [t.to_dict() for t in self.tracks.values() if t.is_confirmed]

        if n_d == 0:
            for t in alive_tracks:
                t.mark_lost()
            dead = [tid for tid, t in self.tracks.items() if t.is_dead]
            for tid in dead:
                del self.tracks[tid]
            return [t.to_dict() for t in self.tracks.values() if t.is_confirmed]

        cost = np.full((n_t, n_d), fill_value=9999.0, dtype=np.float64)

        for i, t in enumerate(alive_tracks):
            px, py = predictions[t.id]
            vx, vy = t.velocity
            speed = t.speed
            dt = self._last_dt
            # Adaptive gate: faster fruits get more slack
            gate = TRACKING_BASE_GATE + speed * dt * TRACKING_VEL_GATE_MULT
            gate = max(TRACKING_BASE_GATE, min(gate, 180.0))

            for j, det in enumerate(detections):
                dx_t = predictions[t.id][0]
                dy_t = predictions[t.id][1]
                dx, dy = det["center"]
                dist = math.hypot(dx - dx_t, dy - dy_t)
                if dist < gate:
                    cost[i, j] = dist

        # Hungarian assignment
        row_ind, col_ind = _linear_sum_assignment(cost)

        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < 9000:
                alive_tracks[r].update(detections[c], now)
                matched_t.add(r)
                matched_d.add(c)

        # Unmatched tracks → mark lost
        for i, t in enumerate(alive_tracks):
            if i not in matched_t:
                t.mark_lost()

        # Unmatched detections → new tracks
        for j, det in enumerate(detections):
            if j not in matched_d:
                new_t = Track(det, now)
                self.tracks[new_t.id] = new_t

        # ── Step 4: Purge dead tracks ────────────────────────────────────────
        dead = [tid for tid, t in self.tracks.items() if t.is_dead]
        for tid in dead:
            del self.tracks[tid]

        # ── Step 5: Return confirmed tracks ──────────────────────────────────
        result = [t.to_dict() for t in self.tracks.values() if t.is_confirmed]
        return result

    # ── Debug drawing ────────────────────────────────────────────────────────
    def draw_predictions(self, frame, fruits):
        for f in fruits:
            if "predicted_pos" not in f:
                continue
            px, py = f["predicted_pos"]
            cx, cy = f["center"]
            tid     = f.get("track_id", -1)
            tte     = f.get("time_to_exit", 99)
            is_bomb = f.get("type") == "bomb"
            col     = (0, 0, 220) if is_bomb else (0, 230, 60)

            cv2.circle(frame, (cx, cy),  8, col, 2)
            cv2.circle(frame, (px, py),  5, (255, 200, 0), -1)
            cv2.line(frame,   (cx, cy), (px, py), (255, 230, 0), 1)
            lbl = f"T{tid} tte={tte:.2f}s"
            cv2.putText(frame, lbl, (cx - 20, cy - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        return frame
