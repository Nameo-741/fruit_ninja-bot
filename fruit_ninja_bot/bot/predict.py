"""
predict.py
Physics / trajectory prediction layer.

For each tracked object:
- Fit a simple parabola (y = a*t**2 + b*t + c) using last 3-5 points (least squares)
- Predict future positions N frames ahead
- Compute "peak" (apex) time and position
- Compute optimal slice time accounting for swipe latency
"""
import time
import math
import numpy as np
from typing import List, Tuple, Optional, Dict
from .config import get
from .detect import TrackedObject


def _fit_parabola(times: np.ndarray, ys: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Least-squares fit of y = a*t^2 + b*t + c"""
    if len(times) < 3:
        return None
    # Design matrix
    A = np.vstack([times**2, times, np.ones_like(times)]).T
    try:
        coeffs, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
        return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    except Exception:
        return None


def _estimate_velocity(history: List) -> Tuple[float, float]:
    if len(history) < 2:
        return 0.0, 0.0
    (t1, x1, y1), (t2, x2, y2) = history[-2], history[-1]
    dt = max(1e-4, t2 - t1)
    return (x2 - x1) / dt, (y2 - y1) / dt


class Trajectory:
    """Per-object trajectory state."""
    def __init__(self, obj_id: int):
        self.obj_id = obj_id
        self.a = self.b = self.c = 0.0   # y parabola
        self.vx = self.vy = 0.0
        self.last_update = time.time()
        self.peak_t: Optional[float] = None
        self.peak_y: Optional[float] = None

    def update(self, history: List[Tuple[float, float, float]]):
        """history = [(t, x, y), ...]"""
        if len(history) < 3:
            self.vx, self.vy = _estimate_velocity(history)
            return

        ts = np.array([h[0] for h in history[-5:]])
        xs = np.array([h[1] for h in history[-5:]])
        ys = np.array([h[2] for h in history[-5:]])

        # Time-relative
        t0 = ts[0]
        ts_rel = ts - t0

        fit = _fit_parabola(ts_rel, ys)
        if fit:
            self.a, self.b, self.c = fit

        self.vx, self.vy = _estimate_velocity(history)

        # Find apex (dy/dt = 0): 2a t + b = 0 => t = -b/(2a)
        if abs(self.a) > 1e-6:
            t_peak_rel = -self.b / (2 * self.a)
            if 0 < t_peak_rel < 1.2:   # reasonable
                self.peak_t = t0 + t_peak_rel
                self.peak_y = self.a * t_peak_rel**2 + self.b * t_peak_rel + self.c

        self.last_update = time.time()

    def predict(self, now: float, future_seconds: float) -> Tuple[float, float]:
        """Predict (x, y) future_seconds from now using last known + velocity + parabola."""
        # Fallback to linear if no good parabola
        if len(history := []) == 0:  # placeholder
            pass
        # The caller will pass last known state; simple linear + gravity assist on descent
        # For full implementation in later phase we will use the parabola coefficients + vx
        # This stub returns a very basic extrapolation.
        return 0.0, 0.0   # filled by full predict logic later


def predict_positions(tracked: List[TrackedObject], dt: float = None) -> Dict[int, Dict]:
    """
    Returns per-object prediction info:
    {
      id: {
        "current": (x, y),
        "predicted": (x, y),           # at latency + horizon
        "peak_y": y or None,
        "time_to_peak": s or None,
        "time_to_exit": rough estimate
      }
    }
    """
    if dt is None:
        dt = get("prediction.swipe_latency_s", 0.055) + 0.04

    predictions = {}
    horizon = get("prediction.predict_horizon_frames", 12) * get("prediction.frame_time", 0.0167)

    for obj in tracked:
        hist = list(obj.history)
        if len(hist) < 2:
            px, py = obj.center
            predictions[obj.id] = {
                "current": obj.center,
                "predicted": (px, py),
                "peak_y": None,
                "time_to_peak": None,
                "vx": 0.0, "vy": 0.0,
            }
            continue

        # crude velocity
        t0, x0, y0 = hist[-1]
        t1, x1, y1 = hist[-2] if len(hist) > 1 else hist[-1]
        dt_hist = max(0.001, t0 - t1)
        vx = (x0 - x1) / dt_hist
        vy = (y0 - y1) / dt_hist

        # very simple physics prediction
        pred_x = x0 + vx * dt
        pred_y = y0 + vy * dt + (0.5 * 980 * dt * dt if vy > 150 else 0)   # crude gravity

        # compute rough peak using last points
        peak_y = None
        time_to_peak = None
        if len(hist) >= 3:
            # find min y in recent history + project
            recent_ys = [h[2] for h in hist[-5:]]
            peak_y = min(recent_ys)

        predictions[obj.id] = {
            "current": obj.center,
            "predicted": (int(pred_x), int(pred_y)),
            "peak_y": peak_y,
            "time_to_peak": time_to_peak,
            "vx": vx,
            "vy": vy,
        }

    return predictions
