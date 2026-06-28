"""
calibrate.py
One-time 4-corner calibration tool.

Instructions:
  1. Make sure Fruit Ninja play area is visible.
  2. Click the four corners of the *actual play region* (where fruits fly) in roughly this order:
       top-left → top-right → bottom-right → bottom-left
  3. Press ENTER when done, or 'q' to quit.
  4. The bounding rect + corners will be saved to calibration.json

This replaces any hard-coded pixels.
"""
import sys
import os
import cv2
import numpy as np
import mss
from typing import List, Tuple

from .capture import save_calibration, _compute_region_from_corners


def get_full_screen() -> np.ndarray:
    with mss.mss() as sct:
        mon = sct.monitors[1]  # primary monitor
        img = sct.grab(mon)
        frame = np.array(img)
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


def run_calibration():
    print("=" * 60)
    print("FRUIT NINJA 4-CORNER CALIBRATION")
    print("=" * 60)
    print("Click the four corners of the GAME PLAY AREA (not the whole window).")
    print("Order: top-left, top-right, bottom-right, bottom-left")
    print("Press ENTER when finished, 'r' to reset points, 'q' to abort.")
    print()

    corners: List[Tuple[int, int]] = []
    full_screen = get_full_screen()
    display = full_screen.copy()
    window = "Calibration - click 4 corners of play area"

    def mouse_cb(event, x, y, flags, param):
        nonlocal display
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(corners) < 4:
                corners.append((x, y))
                print(f"Corner {len(corners)}: ({x}, {y})")
                # redraw
                display = full_screen.copy()
                for i, (px, py) in enumerate(corners):
                    cv2.circle(display, (px, py), 6, (0, 255, 0), -1)
                    cv2.putText(display, str(i+1), (px+8, py-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if len(corners) >= 2:
                    # draw preview rect
                    xs = [c[0] for c in corners]
                    ys = [c[1] for c in corners]
                    cv2.rectangle(display, (min(xs), min(ys)), (max(xs), max(ys)), (0, 200, 255), 2)

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_cb)

    while True:
        cv2.imshow(window, display)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 or key == 10:   # ENTER
            if len(corners) >= 2:
                break
            else:
                print("Need at least 2 points (ideally 4).")
        if key == ord('r'):
            corners.clear()
            display = full_screen.copy()
            print("Reset points.")
        if key == ord('q'):
            print("Calibration cancelled.")
            cv2.destroyAllWindows()
            return

    cv2.destroyAllWindows()

    if len(corners) < 2:
        print("Not enough points. Calibration aborted.")
        return

    region = _compute_region_from_corners(corners)
    screen_h, screen_w = full_screen.shape[:2]
    save_calibration(corners, region, (screen_w, screen_h))

    print("\n✅ Calibration complete.")
    print(f"   Corners: {corners}")
    print(f"   Region : {region}")
    print(f"   Saved to bot/calibration.json")
    print("\nYou can now run with:  python -m bot.main --debug")


if __name__ == "__main__":
    run_calibration()
