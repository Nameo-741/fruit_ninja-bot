"""
planner.py
The "intelligence" layer.

Every cycle:
- Takes current tracked objects + their predictions
- Computes best straight-line swipe(s) that hit max fruits while strictly avoiding bomb predicted positions
- Prioritizes fruits about to leave screen or at apex (slowest = easiest)
- Maintains a short action queue
- Supports "safe" vs "max-score" aggressiveness
"""
import math
import time
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from .config import get
from .detect import TrackedObject
from .predict import predict_positions


@dataclass
class PlannedAction:
    """A single swipe action to be executed."""
    points: List[Tuple[int, int]]     # list of (x, y) for the drag (start -> end, possibly curved)
    target_ids: List[int]
    priority: float
    estimated_duration: float
    created_at: float


class Planner:
    def __init__(self):
        self.aggressiveness = get("planner.aggressiveness", "max-score")
        self.action_queue: List[PlannedAction] = []
        self.last_plan_time = 0.0

    def set_aggressiveness(self, mode: str):
        if mode in ("safe", "max-score"):
            self.aggressiveness = mode
            print(f"[planner] Aggressiveness set to {mode}")

    def _bomb_safety_margin(self) -> int:
        if self.aggressiveness == "safe":
            return get("planner.safe_bomb_margin_px", 85)
        return get("planner.max_score_bomb_margin_px", 42)

    def _is_line_safe(self, p1: Tuple[int, int], p2: Tuple[int, int],
                      bomb_preds: List[Tuple[float, float, float]]) -> bool:
        """Check if line segment p1->p2 comes too close to any bomb predicted pos."""
        margin = self._bomb_safety_margin()
        for bx, by, br in bomb_preds:
            # distance from point to infinite line, clamped to segment
            dist = self._point_to_segment_dist((bx, by), p1, p2)
            if dist < margin + br:
                return False
        return True

    @staticmethod
    def _point_to_segment_dist(pt, a, b):
        ax, ay = a
        bx, by = b
        px, py = pt
        abx = bx - ax
        aby = by - ay
        apx = px - ax
        apy = py - ay
        ab2 = abx * abx + aby * aby
        if ab2 < 1e-6:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab2))
        projx = ax + t * abx
        projy = ay + t * aby
        return math.hypot(px - projx, py - projy)

    def plan(self, tracked: List[TrackedObject], frame_shape: Tuple[int, int]) -> List[PlannedAction]:
        """
        Main planning call. Returns list of new PlannedAction(s) to append to queue.
        """
        if not tracked:
            return []

        preds = predict_positions(tracked)

        fruits = [o for o in tracked if o.type == "fruit"]
        bombs = [o for o in tracked if o.type == "bomb"]
        powerups = [o for o in tracked if o.type == "powerup"]

        bomb_preds = []
        margin = self._bomb_safety_margin()
        for b in bombs:
            p = preds.get(b.id, {})
            cx, cy = p.get("predicted", b.center)
            bomb_preds.append((cx, cy, margin * 0.6))   # smaller core radius

        # === Attempt a single great combo line ===
        best_line = None
        best_score = -1
        best_targets = []

        # Consider pairs + greedy extension for straight-ish lines
        candidates = fruits + powerups
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                p1 = candidates[i].center
                p2 = candidates[j].center
                if not self._is_line_safe(p1, p2, bomb_preds):
                    continue

                # count how many other fruits lie near this line
                line_targets = [candidates[i], candidates[j]]
                for k, f in enumerate(candidates):
                    if k == i or k == j:
                        continue
                    d = self._point_to_segment_dist(f.center, p1, p2)
                    if d < 38:   # tolerance for "on the line"
                        line_targets.append(f)

                score = len(line_targets)
                if score > best_score and len(line_targets) >= get("planner.min_combo_fruits", 2):
                    best_score = score
                    best_line = (p1, p2)
                    best_targets = line_targets

        actions: List[PlannedAction] = []

        if best_line and best_score >= get("planner.min_combo_fruits", 2):
            # expand points a little for good slice
            (x1, y1), (x2, y2) = best_line
            # make swipe a bit longer
            dx = x2 - x1
            dy = y2 - y1
            length = math.hypot(dx, dy) or 1
            ext = 35
            start = (int(x1 - dx/length*ext), int(y1 - dy/length*ext))
            end = (int(x2 + dx/length*ext), int(y2 + dy/length*ext))

            pts = [start, end]   # planner will curve this later in input_exec
            ids = [t.id for t in best_targets]
            actions.append(PlannedAction(
                points=pts,
                target_ids=ids,
                priority=10.0 + len(ids),
                estimated_duration=0.045,
                created_at=time.time()
            ))
        else:
            # === Fallback: individual prioritized swipes ===
            # Sort by urgency (low time-to-exit or near peak)
            def urgency(obj):
                p = preds.get(obj.id, {})
                vy = p.get("vy", 0)
                # lower y + positive vy = about to fall off
                return -obj.center[1] * 0.6 + vy * 0.4

            sorted_fruits = sorted(fruits, key=urgency, reverse=True)

            for f in sorted_fruits[:get("planner.plan_ahead_swipes", 2)]:
                if any(bomb_preds) and not self._is_line_safe(f.center, f.center, bomb_preds):
                    continue  # too close to bomb
                actions.append(PlannedAction(
                    points=[f.center],
                    target_ids=[f.id],
                    priority=5.0,
                    estimated_duration=0.032,
                    created_at=time.time()
                ))

        # Add powerups with high priority if safe
        for p in powerups[:1]:
            actions.append(PlannedAction(
                points=[p.center],
                target_ids=[p.id],
                priority=12.0,
                estimated_duration=0.035,
                created_at=time.time()
            ))

        return actions

    def get_next_action(self) -> Optional[PlannedAction]:
        if self.action_queue:
            return self.action_queue.pop(0)
        return None

    def enqueue(self, actions: List[PlannedAction]):
        self.action_queue.extend(actions)
        # Keep queue short
        self.action_queue = self.action_queue[:4]
