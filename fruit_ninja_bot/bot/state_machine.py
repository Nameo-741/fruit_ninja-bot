"""
state_machine.py
Explicit game state management + auto restart.

States: MENU -> PLAYING -> PAUSED -> GAME_OVER -> RESTART -> PLAYING

Detection:
- Template matching on "Game Over" banner and restart button
- Watchdog: if no objects for long time in PLAYING → recovery

Templates are expected in bot/data/templates/
"""
import os
import time
import cv2
import numpy as np
from enum import Enum, auto
from typing import Optional
from .config import get


class GameState(Enum):
    UNKNOWN = auto()
    MENU = auto()
    PLAYING = auto()
    PAUSED = auto()
    GAME_OVER = auto()
    RESTARTING = auto()


class GameStateMachine:
    def __init__(self):
        self.state = GameState.UNKNOWN
        self.last_transition = time.time()
        self.last_object_time = time.time()
        self.templates = {}
        self._load_templates()
        self.log_path = os.path.join(os.path.dirname(__file__), "logs", "state.log")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _load_templates(self):
        tdir = get("state.templates_dir", "data/templates")
        base = os.path.join(os.path.dirname(__file__), tdir)
        candidates = {
            "game_over": ["game_over.png", "gameover.png", "GameOver.png"],
            "restart": ["restart.png", "play_again.png", "replay.png", "playagain.png"],
        }
        for key, names in candidates.items():
            for n in names:
                path = os.path.join(base, n)
                if os.path.exists(path):
                    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        self.templates[key] = img
                        print(f"[state] Loaded template: {key} <- {n}")
                        break

    def _match(self, frame_gray: np.ndarray, key: str, thresh: float) -> bool:
        tpl = self.templates.get(key)
        if tpl is None or frame_gray is None:
            return False
        if frame_gray.shape[0] < tpl.shape[0] or frame_gray.shape[1] < tpl.shape[1]:
            return False
        res = cv2.matchTemplate(frame_gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, maxv, _, _ = cv2.minMaxLoc(res)
        return maxv >= thresh

    def update(self, frame: np.ndarray, num_objects: int) -> GameState:
        if frame is None:
            return self.state

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        now = time.time()

        prev = self.state

        # --- Detect states ---
        go_thresh = get("state.game_over_threshold", 0.72)
        is_go = self._match(gray, "game_over", go_thresh)

        if is_go:
            new_state = GameState.GAME_OVER
        elif num_objects > 1:
            new_state = GameState.PLAYING
        else:
            # Heuristic: if we have very few objects for a while, could be menu or paused
            if self.state in (GameState.PLAYING, GameState.UNKNOWN):
                new_state = GameState.MENU if now - self.last_object_time > 2.5 else self.state
            else:
                new_state = self.state

        # Watchdog
        if self.state == GameState.PLAYING and num_objects == 0:
            if now - self.last_object_time > get("state.no_object_timeout_s", 3.2):
                print("[state] WATCHDOG: no objects for long time in PLAYING. Forcing GAME_OVER check.")
                new_state = GameState.GAME_OVER

        if new_state != self.state:
            self.state = new_state
            self.last_transition = now
            self._log_transition(prev, new_state)

        if num_objects > 0:
            self.last_object_time = now

        return self.state

    def _log_transition(self, old, new):
        line = f"{time.strftime('%H:%M:%S')}  {old.name} -> {new.name}\n"
        try:
            with open(self.log_path, "a") as f:
                f.write(line)
        except:
            pass
        print(f"[state] {old.name} -> {new.name}")

    def should_restart(self) -> bool:
        return self.state == GameState.GAME_OVER

    def mark_restarting(self):
        self.state = GameState.RESTARTING
        self.last_transition = time.time()
