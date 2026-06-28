"""
capture.py
Screen capture module using mss (per spec).
- One-time 4-corner calibration stored in calibration.json
- High-FPS capture loop target (60+)
- Returns BGR numpy arrays
- Region is (left, top, right, bottom) absolute screen coords
"""
import os
import json
import time
import numpy as np
from typing import Optional, Tuple, List

try:
    import mss
    MSS_AVAILABLE = True
except ImportError:
    MSS_AVAILABLE = False

import cv2

from .config import get, load_config

CALIBRATION_FILE = os.path.join(os.path.dirname(__file__), "calibration.json")

Region = Tuple[int, int, int, int]  # left, top, right, bottom


def load_calibration() -> Optional[dict]:
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r") as f:
                data = json.load(f)
            return data
        except Exception:
            pass
    return None


def save_calibration(corners: List[Tuple[int, int]], region: Region, screen_size: Tuple[int, int] = None):
    data = {
        "corners": corners,
        "region": list(region),
        "screen_size": screen_size or (0, 0),
        "saved_at": time.time(),
    }
    with open(CALIBRATION_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[capture] Calibration saved to {CALIBRATION_FILE}")
    print(f"         Region (L,T,R,B): {region}")


def _compute_region_from_corners(corners: List[Tuple[int, int]]) -> Region:
    """Compute axis-aligned bounding rect from 4 clicked corners."""
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    left = min(xs)
    top = min(ys)
    right = max(xs)
    bottom = max(ys)
    # Small safety padding to avoid clipping
    pad = 2
    return (left - pad, top - pad, right + pad, bottom + pad)


class ScreenCapture:
    """
    mss-based screen capturer.
    Always captures the latest frame as fast as possible.
    """

    def __init__(self, region: Optional[Region] = None, target_fps: int = 90):
        if not MSS_AVAILABLE:
            raise RuntimeError("mss is required. pip install mss")

        load_config()

        self.sct = mss.mss()
        self.target_fps = target_fps
        self.frame_interval = 1.0 / max(30, target_fps)

        # Region priority: explicit arg > calibration.json > config default
        self.region: Region = self._resolve_region(region)
        self.monitor = self._region_to_monitor(self.region)

        self._last_capture_t = 0.0
        self._frame_count = 0
        self._start_t = time.time()

    def _resolve_region(self, explicit: Optional[Region]) -> Region:
        if explicit:
            return explicit

        cal = load_calibration()
        if cal and "region" in cal:
            r = cal["region"]
            print(f"[capture] Loaded region from calibration.json: {r}")
            return tuple(r)

        # fallback from yaml
        default = get("capture.default_region", [200, 150, 1100, 750])
        print(f"[capture] Using default region from config: {default}")
        return tuple(default)

    def _region_to_monitor(self, region: Region) -> dict:
        left, top, right, bottom = region
        return {
            "left": int(left),
            "top": int(top),
            "width": int(right - left),
            "height": int(bottom - top),
        }

    def set_region(self, region: Region):
        """Update capture region at runtime (rarely needed)."""
        self.region = region
        self.monitor = self._region_to_monitor(region)

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Grab the latest frame (BGR).
        Returns None on failure.
        """
        try:
            sct_img = self.sct.grab(self.monitor)
            if sct_img is None:
                return None
            # mss returns BGRA
            frame = np.array(sct_img, dtype=np.uint8)
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            self._frame_count += 1
            return frame
        except Exception as e:
            if time.time() % 4 < 0.05:   # rate limit error spam
                print(f"[capture] grab error: {e}")
            return None

    def get_fps(self) -> float:
        if self._frame_count < 2:
            return 0.0
        elapsed = time.time() - self._start_t
        return self._frame_count / max(0.001, elapsed)

    def release(self):
        try:
            self.sct.close()
        except Exception:
            pass

    # ---- Utility for debug / visualization ----
    def get_region(self) -> Region:
        return self.region

    def get_monitor(self) -> dict:
        return self.monitor


# ---------------------- Quick self-test ----------------------
if __name__ == "__main__":
    print("Testing mss capture (press 'q' in window to quit)...")
    cap = ScreenCapture(target_fps=90)
    print(f"Region: {cap.get_region()}")
    print("Monitor:", cap.get_monitor())

    try:
        while True:
            t0 = time.time()
            frame = cap.get_frame()
            if frame is not None:
                h, w = frame.shape[:2]
                cv2.putText(frame, f"{w}x{h}  FPS~{cap.get_fps():.1f}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("capture_test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            # crude rate limit
            dt = time.time() - t0
            if dt < cap.frame_interval:
                time.sleep(cap.frame_interval - dt)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Capture test finished.")
