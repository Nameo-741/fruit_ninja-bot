"""
Game State Detection + Auto-Restart
=====================================
  • is_game_over()   — fast cached template match
  • get_lives()      — count red X icons (approximate)
  • click_restart()  — automatically clicks the replay/play-again button
"""

import cv2
import numpy as np
import time
import math

from src.utils.config import (
    GAME_OVER_TEMPLATE_PATH, GAME_OVER_THRESHOLD,
    START_GAME_TEMPLATE_PATH, MENU_START_FRUIT_COORDS, MENU_SLICE_HALFWIDTH,
    CAPTURE_REGION, AUTO_RESTART, AUTO_RESTART_DELAY,
)


# Template cache
_TPL_CACHE = {"path": None, "img": None, "t": 0.0}

# ── Game-over detection ───────────────────────────────────────────────────────

def is_game_over(frame, template_path=None, threshold=None) -> bool:
    """Fast cached template-match for the Game Over screen."""
    global _TPL_CACHE
    path = template_path or GAME_OVER_TEMPLATE_PATH
    thr  = threshold or GAME_OVER_THRESHOLD

    try:
        if (_TPL_CACHE["img"] is None
                or _TPL_CACHE["path"] != path
                or time.time() - _TPL_CACHE["t"] > 30):
            tpl = cv2.imread(path)
            if tpl is None:
                return False
            _TPL_CACHE.update({"path": path, "img": tpl, "t": time.time()})

        tpl = _TPL_CACHE["img"]

        # Make sure frame is at least as large as the template
        fh, fw = frame.shape[:2]
        th, tw = tpl.shape[:2]
        if fh < th or fw < tw:
            return False

        res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return max_val > thr

    except Exception:
        return False


# ── Auto-restart ──────────────────────────────────────────────────────────────

def click_restart(mouse_controller=None):
    """
    Bypassed blind center clicking.
    We rely on dynamic slicing in the main loop to start games carefully.
    """
    if not AUTO_RESTART:
        return
    print("[Auto-restart] Bypassing blind clicks to avoid accidental payment triggers.")
    time.sleep(AUTO_RESTART_DELAY)


# ── Main Menu Detection & Start ───────────────────────────────────────────────

def is_main_menu(frame, template_path=None, threshold=0.76) -> bool:
    """Fast cached template-match for the main menu screen."""
    global _TPL_CACHE
    path = template_path or START_GAME_TEMPLATE_PATH
    
    try:
        import os
        if not os.path.exists(path):
            return False
            
        tpl_key = f"menu_{path}"
        if (tpl_key not in _TPL_CACHE 
                or _TPL_CACHE[tpl_key]["path"] != path
                or time.time() - _TPL_CACHE[tpl_key]["t"] > 30):
            tpl = cv2.imread(path)
            if tpl is None:
                return False
            _TPL_CACHE[tpl_key] = {"path": path, "img": tpl, "t": time.time()}
            
        tpl = _TPL_CACHE[tpl_key]["img"]
        
        fh, fw = frame.shape[:2]
        th, tw = tpl.shape[:2]
        if fh < th or fw < tw:
            return False
            
        res = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return max_val > threshold
    except Exception:
        return False


def find_menu_start_fruit_dynamic(frame):
    """
    Dynamically find the center of the PLAY GAME button (large red circle)
    in the bottom-left region of the frame.
    """
    try:
        h, w, _ = frame.shape
        # Restrict search to bottom-left quadrant
        roi = frame[h//2:, :w//2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Red color range (PLAY GAME button border is red)
        lower_red1 = np.array([0, 120, 80])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 80])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)
        
        # Clean up mask
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        # We expect a large contour for the circle
        for c in contours:
            area = cv2.contourArea(c)
            if area > 1000: # Threshold adjusted for scaled frame
                M = cv2.moments(c)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    # Adjust back to full frame coordinates
                    return (cx, cy + h//2)
    except Exception as e:
        print(f"[Auto-Play] Dynamic detection error: {e}")
    return None


def slice_start_fruit(mouse_controller, frame=None):
    """
    Slash the golden-crown 'Play Game' button to start a game.
    ONLY performs the slice if the button's red outer circle is dynamically detected.
    """
    if frame is None:
        print("[Auto-Play] No frame provided for dynamic detection. Skipping start fruit slice.")
        return False

    rx, ry = CAPTURE_REGION[0], CAPTURE_REGION[1]
    dynamic_coords = find_menu_start_fruit_dynamic(frame)
    
    if not dynamic_coords:
        print("[Auto-Play] Play Game / Start fruit not detected in frame. Waiting to slice carefully...")
        return False
        
    cx_rel, cy_rel = dynamic_coords
    print(f"[Auto-Play] Dynamically detected Play Game button at relative coords: {dynamic_coords}")
            
    hw = MENU_SLICE_HALFWIDTH
    abs_cx = rx + cx_rel
    abs_cy = ry + cy_rel

    # Straight horizontal slash across the crown center
    sx, sy = abs_cx - hw, abs_cy
    ex, ey = abs_cx + hw, abs_cy

    print(f"[Auto-Play] Slashing crown carefully at ({sx},{sy}) -> ({ex},{ey})")
    try:
        mouse_controller.perform_swipe(sx, sy, ex, ey, duration=0.045)
        time.sleep(1.0)   # wait for the game to respond
        return True
    except Exception as e:
        print(f"[Auto-Play] Crown slash failed: {e}")
        return False