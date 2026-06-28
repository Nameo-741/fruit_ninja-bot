"""
input_exec.py
Input execution layer.

- Runs swipes in its own thread so perception never blocks.
- Smooth Bezier-curve mouse drags (not teleport).
- Tunable duration and curvature.
- Uses pyautogui or (optionally) pydirectinput.
"""
import time
import math
import threading
import queue
from typing import List, Tuple, Optional
import pyautogui

from .config import get

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0


def _bezier_curve(p0: Tuple[int, int], p1: Tuple[int, int], p2: Tuple[int, int], steps: int) -> List[Tuple[int, int]]:
    """Quadratic Bezier."""
    points = []
    for i in range(steps + 1):
        t = i / steps
        x = (1 - t)**2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0]
        y = (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1]
        points.append((int(x), int(y)))
    return points


class InputExecutor:
    """
    Threaded swipe executor.
    Feed it PlannedAction or raw point lists via queue.
    """

    def __init__(self):
        self.cmd_queue: "queue.Queue" = queue.Queue()
        self._stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.use_direct = get("input.use_pydirectinput", False)
        if self.use_direct:
            try:
                import pydirectinput
                self.pdi = pydirectinput
            except Exception:
                print("[input] pydirectinput not available, falling back to pyautogui")
                self.use_direct = False

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            print("[input] Executor thread started")

    def stop(self):
        self._stop.set()
        if self.thread:
            self.thread.join(timeout=1.0)

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self.cmd_queue.get(timeout=0.08)
                if item is None:
                    continue
                self._execute_swipe(item)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[input] exec error: {e}")

    def _execute_swipe(self, action_or_points):
        if isinstance(action_or_points, list):
            points = action_or_points
            duration = get("input.swipe_duration_max", 0.05)
        else:
            # PlannedAction
            points = action_or_points.points
            duration = getattr(action_or_points, "estimated_duration", 0.045)

        if len(points) < 1:
            return

        # Expand single point to a short slice
        if len(points) == 1:
            cx, cy = points[0]
            length = 42
            points = [(cx - length, cy), (cx + length, cy)]

        # Create control point for curvature
        if len(points) == 2:
            (x0, y0), (x1, y1) = points
            mx, my = (x0 + x1) // 2, (y0 + y1) // 2
            # perpendicular offset
            dx, dy = x1 - x0, y1 - y0
            plen = math.hypot(dx, dy) or 1
            perp_x = -dy / plen * (plen * get("input.bezier_curvature", 0.18))
            perp_y = dx / plen * (plen * get("input.bezier_curvature", 0.18))
            ctrl = (int(mx + perp_x), int(my + perp_y))
            pts = _bezier_curve((x0, y0), ctrl, (x1, y1), get("input.steps", 14))
        else:
            pts = points

        dur = max(get("input.swipe_duration_min", 0.028),
                  min(get("input.swipe_duration_max", 0.065), duration))

        try:
            # Move to start
            pyautogui.moveTo(pts[0][0], pts[0][1], duration=0.0)
            pyautogui.mouseDown()
            step_dur = dur / max(1, len(pts) - 1)
            for pt in pts[1:]:
                pyautogui.moveTo(pt[0], pt[1], duration=step_dur)
            pyautogui.mouseUp()
        except Exception as e:
            # Fail safe
            try:
                pyautogui.mouseUp()
            except:
                pass
            print(f"[input] swipe failed: {e}")

    def submit(self, action_or_points):
        """Non-blocking submit from planner."""
        self.cmd_queue.put(action_or_points)

    def submit_immediate(self, action_or_points):
        """For restart clicks etc (blocking ok)."""
        self._execute_swipe(action_or_points)
