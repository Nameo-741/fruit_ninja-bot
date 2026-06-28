"""
Ultra-Smooth Mouse Controller
==============================
Features:
  • 16-step smooth drag — emulator sees it as a continuous touch-slice
  • Multi-waypoint sweep — one call cuts through a cluster of aligned fruits
  • Instant mode (8 steps) — used in rapid/frenzy
  • Win32 SendInput for reliable low-level mouse events
  • DPI-aware coordinate handling
  • Automatic bounds clamping
"""

import time
import ctypes
from ctypes import wintypes

user32 = ctypes.windll.user32

MOUSEEVENTF_MOVE      = 0x0001
MOUSEEVENTF_LEFTDOWN  = 0x0002
MOUSEEVENTF_LEFTUP    = 0x0004
MOUSEEVENTF_ABSOLUTE  = 0x8000

VK_F8  = 0x77   # F8 virtual key code
VK_ESC = 0x1B   # ESC virtual key code


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx",          wintypes.LONG),
        ("dy",          wintypes.LONG),
        ("mouseData",   wintypes.DWORD),
        ("dwFlags",     wintypes.DWORD),
        ("time",        wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class INPUT(ctypes.Structure):
    class _INPUT(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]
    _anonymous_ = ("_input",)
    _fields_ = [("type", wintypes.DWORD), ("_input", _INPUT)]


# ── Screen metrics ───────────────────────────────────────────────────────────
def _get_screen_size():
    try:
        sw = user32.GetSystemMetrics(0)
        sh = user32.GetSystemMetrics(1)
        return sw, sh
    except Exception:
        return 1920, 1080

_SCREEN_W, _SCREEN_H = _get_screen_size()


def _send_mouse_input(x: int, y: int, flags: int):
    """Send a single low-level mouse event."""
    inp = INPUT()
    inp.type    = 0  # INPUT_MOUSE
    inp.mi.dx   = x
    inp.mi.dy   = y
    inp.mi.mouseData   = 0
    inp.mi.dwFlags     = flags
    inp.mi.time        = 0
    inp.mi.dwExtraInfo = ctypes.pointer(wintypes.ULONG(0))
    ctypes.windll.user32.SendInput(1, ctypes.pointer(inp), ctypes.sizeof(INPUT))


def _to_absolute(x: int, y: int):
    """Convert pixel coords to SendInput absolute (0–65535 range)."""
    ax = int((x * 65536) // _SCREEN_W)
    ay = int((y * 65536) // _SCREEN_H)
    return ax, ay


def _clamp(x: int, y: int):
    x = max(1, min(_SCREEN_W - 1, x))
    y = max(1, min(_SCREEN_H - 1, y))
    return x, y


class MouseController:
    """
    Reliable, high-fidelity mouse controller for Fruit Ninja on emulators.
    All swipes are absolute-coordinate, hardware-level mouse events.
    """

    def __init__(self):
        self._screen_w, self._screen_h = _SCREEN_W, _SCREEN_H
        print(f"✓ Elite mouse controller | screen={self._screen_w}x{self._screen_h}")
        print("  16-step smooth drags | SendInput absolute mode")

    # ── Core primitive: move + hold drag ────────────────────────────────────
    def _smooth_drag(
        self,
        sx: int, sy: int,
        ex: int, ey: int,
        duration: float,
        steps: int,
    ):
        """
        Low-level drag from (sx, sy) to (ex, ey) in `steps` steps over `duration` seconds.
        Mouse button is held down for the full path.
        """
        sx, sy = _clamp(int(sx), int(sy))
        ex, ey = _clamp(int(ex), int(ey))
        steps  = max(4, steps)

        # Move to start
        ax, ay = _to_absolute(sx, sy)
        user32.SetCursorPos(sx, sy)
        time.sleep(0.001)

        # Press left button
        _send_mouse_input(ax, ay, MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.002)

        # Interpolate across the path
        step_sleep = max(0.0003, (duration * 0.75) / steps)
        for i in range(1, steps + 1):
            t  = i / steps
            cx = int(sx + (ex - sx) * t)
            cy = int(sy + (ey - sy) * t)
            cx, cy = _clamp(cx, cy)
            user32.SetCursorPos(cx, cy)
            _send_mouse_input(*_to_absolute(cx, cy), MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_MOVE)
            time.sleep(step_sleep)

        # Short dwell at end for registration
        time.sleep(0.003)

        # Release
        ax2, ay2 = _to_absolute(ex, ey)
        _send_mouse_input(ax2, ay2, MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTUP)
        time.sleep(0.0004)

    # ── Public API ───────────────────────────────────────────────────────────
    def perform_swipe(
        self,
        start_x: int, start_y: int,
        end_x: int,   end_y: int,
        duration: float = 0.025,
        instant: bool = False,
    ):
        """
        Single straight swipe from start → end.
        `instant=True` uses fewer steps for rapid/frenzy mode.
        """
        from src.utils.config import SWIPE_STEPS, INSTANT_SWIPE_STEPS
        steps = INSTANT_SWIPE_STEPS if instant else SWIPE_STEPS
        dur   = max(0.016, min(duration, 0.052))
        try:
            self._smooth_drag(start_x, start_y, end_x, end_y, dur, steps)
        except Exception as e:
            self._fallback(start_x, start_y, end_x, end_y, dur)

    def perform_combo_sweep(self, waypoints: list, duration: float = 0.055):
        """
        Multi-segment sweep through a list of (x, y) waypoints.
        Used for cutting multiple aligned fruits in one continuous motion.
        The button stays down the entire time.
        """
        if len(waypoints) < 2:
            return
        try:
            from src.utils.config import SWIPE_STEPS
            # Start: move to first waypoint, press down
            sx, sy = _clamp(int(waypoints[0][0]), int(waypoints[0][1]))
            user32.SetCursorPos(sx, sy)
            time.sleep(0.001)
            _send_mouse_input(*_to_absolute(sx, sy),
                              MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.002)

            seg_dur = duration / (len(waypoints) - 1)
            steps_per_seg = max(6, SWIPE_STEPS // (len(waypoints) - 1))
            step_sleep = max(0.0003, seg_dur * 0.8 / steps_per_seg)

            for seg in range(1, len(waypoints)):
                x0, y0 = waypoints[seg - 1]
                x1, y1 = waypoints[seg]
                for i in range(1, steps_per_seg + 1):
                    t  = i / steps_per_seg
                    cx = int(x0 + (x1 - x0) * t)
                    cy = int(y0 + (y1 - y0) * t)
                    cx, cy = _clamp(cx, cy)
                    user32.SetCursorPos(cx, cy)
                    _send_mouse_input(*_to_absolute(cx, cy),
                                      MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_MOVE)
                    time.sleep(step_sleep)

            # Dwell + release
            time.sleep(0.003)
            ex, ey = _clamp(int(waypoints[-1][0]), int(waypoints[-1][1]))
            _send_mouse_input(*_to_absolute(ex, ey),
                              MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTUP)
            time.sleep(0.0004)

        except Exception as e:
            # Fall back to simple swipe from first to last waypoint
            self._fallback(waypoints[0][0], waypoints[0][1],
                           waypoints[-1][0], waypoints[-1][1], duration)

    def _fallback(self, sx, sy, ex, ey, duration):
        """pyautogui safety fallback."""
        try:
            import pyautogui
            pyautogui.FAILSAFE = False
            pyautogui.moveTo(int(sx), int(sy), duration=0.008)
            pyautogui.mouseDown()
            time.sleep(0.004)
            pyautogui.moveTo(int(ex), int(ey), duration=max(0.01, duration))
            time.sleep(0.003)
            pyautogui.mouseUp()
        except Exception as e2:
            print(f"Fallback also failed: {e2}")

    def click(self, x: int, y: int, delay: float = 0.06):
        """Single left-click at absolute screen coordinate."""
        x, y = _clamp(int(x), int(y))
        user32.SetCursorPos(x, y)
        time.sleep(0.004)
        ax, ay = _to_absolute(x, y)
        _send_mouse_input(ax, ay, MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTDOWN)
        time.sleep(delay)
        _send_mouse_input(ax, ay, MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTUP)
        time.sleep(0.015)

    def emergency_release(self):
        """
        Unconditionally release the left mouse button and move the cursor
        to a safe neutral position (centre of the screen).
        Call this in every exit / cleanup path.
        """
        try:
            # Force LEFTUP regardless of current button state
            ax, ay = _to_absolute(self._screen_w // 2, self._screen_h // 2)
            _send_mouse_input(ax, ay, MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_LEFTUP)
            time.sleep(0.01)
            # Move cursor to centre so it stops visibly flickering
            user32.SetCursorPos(self._screen_w // 2, self._screen_h // 2)
        except Exception:
            pass

    # Legacy alias kept for compatibility
    def safe_swipe(self, target_x, target_y, swipe_length=90, duration=0.025):
        sx = max(0, target_x - swipe_length)
        ex = min(_SCREEN_W - 1, target_x + swipe_length)
        self.perform_swipe(sx, target_y, ex, target_y, duration)
        return True