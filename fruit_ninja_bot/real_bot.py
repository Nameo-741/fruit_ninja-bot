"""
🍉 Fruit Ninja Bot — PRECISION EDITION
=========================================
Design principles:
  • Sequential: capture → detect → track → decide → swipe (one clean pipeline)
  • SWIPE_COOLDOWN=60ms: the game needs time to register each slice
  • FRUIT_COOLDOWN=500ms: never spam the same fruit
  • TRACKING_MIN_HITS=2: only target confirmed tracks (no ghost detections)
  • Bomb path-checking: swipe line checked against every bomb before firing
  • Combo sweeps: only when ≥2 confirmed, cooldown-ready fruits are aligned
  • No threading: sequential eliminates stale-detection spam

STOP CONTROLS:
  F8         — clean stop (press once, bot exits gracefully)
  ESC        — clean stop
  Ctrl+C     — clean stop
  Mouse to top-left (0,0) — emergency stop
"""

import cv2
import time
import math
import ctypes
import numpy as np
import pyautogui

from src.vision.screen_capture import GameCapture
from src.vision.object_detection import find_targets, detect_special_objects
from src.vision.game_state import is_game_over, click_restart, is_main_menu, slice_start_fruit
from src.vision.ml_detector import MLDetector
from src.vision.fruit_tracker import FruitTracker
from src.control.mouse_controller import MouseController, VK_F8, VK_ESC
from src.utils.config import *

# Win32 key-state helper (no extra packages needed)
_user32 = ctypes.windll.user32

def _key_pressed(vk_code: int) -> bool:
    """True if the given virtual key is currently held down."""
    return bool(_user32.GetAsyncKeyState(vk_code) & 0x8000)


# ─────────────────────────────────────────────────────────────────────────────
#  Geometry
# ─────────────────────────────────────────────────────────────────────────────
def _seg_pt_dist(x1, y1, x2, y2, px, py):
    """Minimum distance from point (px,py) to line segment (x1,y1)→(x2,y2)."""
    dx, dy = x2-x1, y2-y1
    if dx == 0 and dy == 0:
        return math.hypot(px-x1, py-y1)
    t = max(0.0, min(1.0, ((px-x1)*dx + (py-y1)*dy) / (dx*dx + dy*dy)))
    return math.hypot(px-(x1+t*dx), py-(y1+t*dy))


# ─────────────────────────────────────────────────────────────────────────────
#  Combo planning
# ─────────────────────────────────────────────────────────────────────────────
def _fit_line(points):
    """PCA principal axis through a set of (x,y) points."""
    pts = np.array(points, dtype=np.float32)
    cx, cy = pts.mean(axis=0)
    if len(pts) < 2:
        return cx, cy, 1.0, 0.0
    _, _, vt = np.linalg.svd(pts - [cx, cy])
    dx, dy = vt[0]
    n = math.hypot(dx, dy) or 1.0
    return cx, cy, dx/n, dy/n


def plan_combo(cluster, bombs, frame_w, frame_h):
    """
    Compute (abs_start, abs_end) waypoints to sweep through a fruit cluster.
    Returns None if:
      - any fruit in the cluster is inside the bomb danger zone
      - the sweep line passes within BOMB_PATH_BUFFER of any bomb
      - either endpoint is within BOMB_ENDPOINT_BUFFER of any bomb
    Checks BOTH current and predicted positions for both fruits and bombs.
    """
    # Reject the whole combo if any individual fruit is bomb-adjacent
    if bombs:
        for f in cluster:
            f_positions = [f["center"]]
            if "predicted_pos" in f:
                f_positions.append(f["predicted_pos"])
            for fx, fy in f_positions:
                for b in bombs:
                    b_positions = [b["center"]]
                    if "predicted_pos" in b:
                        b_positions.append(b["predicted_pos"])
                    for bx, by in b_positions:
                        if (abs(fx-bx) < BOMB_HORIZONTAL_DANGER_DISTANCE
                                and abs(fy-by) < BOMB_VERTICAL_DANGER_DISTANCE):
                            return None  # fruit too close to bomb — skip combo

    points = [f.get("predicted_pos", f["center"]) for f in cluster]
    cx, cy, dx, dy = _fit_line(points)
    ts = [(p[0]-cx)*dx + (p[1]-cy)*dy for p in points]
    margin = COMBO_SWIPE_MARGIN
    sx = max(5, min(frame_w-5, cx + (min(ts)-margin)*dx))
    sy = max(5, min(frame_h-5, cy + (min(ts)-margin)*dy))
    ex = max(5, min(frame_w-5, cx + (max(ts)+margin)*dx))
    ey = max(5, min(frame_h-5, cy + (max(ts)+margin)*dy))

    ep_buf = BOMB_PATH_BUFFER + 20   # endpoint clearance
    for b in bombs:
        b_positions = [b["center"]]
        if "predicted_pos" in b:
            b_positions.append(b["predicted_pos"])
        for bx, by in b_positions:
            # Line clearance
            if _seg_pt_dist(sx, sy, ex, ey, bx, by) < BOMB_PATH_BUFFER + 20:
                return None
            # Start-point clearance
            if math.hypot(sx-bx, sy-by) < ep_buf:
                return None
            # End-point clearance
            if math.hypot(ex-bx, ey-by) < ep_buf:
                return None

    rx, ry = CAPTURE_REGION[0], CAPTURE_REGION[1]
    return (int(rx+sx), int(ry+sy)), (int(rx+ex), int(ry+ey))



def find_clusters(fruits, bombs):
    """
    Group fruits that are close + roughly collinear.
    Only fruits NOT blocked by a bomb are included.
    Returns list-of-lists, largest first.
    """
    if not COMBO_SWEEP_ENABLED or len(fruits) < COMBO_MIN_FRUITS:
        return []

    used, clusters = set(), []
    for i, f1 in enumerate(fruits):
        if i in used:
            continue
        p1 = f1.get("predicted_pos", f1["center"])
        cluster = [f1]
        for j, f2 in enumerate(fruits):
            if j == i or j in used:
                continue
            p2 = f2.get("predicted_pos", f2["center"])
            if math.hypot(p1[0]-p2[0], p1[1]-p2[1]) > COMBO_MAX_CLUSTER_DIST:
                continue
            if len(cluster) >= 2:
                cpts = [c.get("predicted_pos", c["center"]) for c in cluster]
                ccx, ccy, cdx, cdy = _fit_line(cpts)
                perp = abs((p2[0]-ccx)*(-cdy) + (p2[1]-ccy)*cdx)
                if perp > COMBO_ALIGNMENT_TOLERANCE:
                    continue
            cluster.append(f2)
            used.add(j)
        if len(cluster) >= COMBO_MIN_FRUITS:
            used.add(i)
            clusters.append(cluster)

    return sorted(clusters, key=len, reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Bot
# ─────────────────────────────────────────────────────────────────────────────
class FruitNinjaBot:

    def __init__(self):
        self._banner()
        time.sleep(1.5)

        self.capture  = GameCapture(CAPTURE_REGION, target_fps=CAPTURE_FPS_TARGET,
                                    use_dxcam=USE_DXCAM)
        self.mouse    = MouseController()
        self.detector = MLDetector()
        self.tracker  = FruitTracker()

        if USE_ML_DETECTION:
            self.detector.initialize()

        self.frame_w = CAPTURE_REGION[2] - CAPTURE_REGION[0]
        self.frame_h = CAPTURE_REGION[3] - CAPTURE_REGION[1]

        # Timing
        self.last_swipe_t   = 0.0
        self.fruit_hit_t    = {}    # track_id → last hit timestamp
        self.game_start_time = None  # time when the gameplay starts

        # Stats
        self.frame_count  = 0
        self.total_swipes = 0
        self.total_combos = 0
        self.sliced       = 0
        self.consecutive  = 0
        self.best_streak  = 0
        self.state        = 1 if AUTO_PLAY_ENABLED else 0
        self.menu_sliced  = False   # ensures we slash the crown on the very first menu frame

        # Perf
        self.frame_times = []
        self.det_times   = []

        print(f"Region: {CAPTURE_REGION} | Frame: {self.frame_w}×{self.frame_h}")

    # ── Banner ────────────────────────────────────────────────────────────────
    def _banner(self):
        print("\n" + "═"*58)
        print("🍉  FRUIT NINJA BOT — PRECISION EDITION")
        print("═"*58)
        print("  Kalman tracking | Combo sweeps | Strict bomb avoidance")
        print("  Sequential | 38ms cooldown | 280ms per-fruit | 10-step drag")
        print()
        print("  ⏹  STOP: Press F8 or ESC to exit cleanly")
        print("  ⏹  STOP: Ctrl+C in this terminal")
        print("  ⚠️  EMERGENCY: move mouse to top-left corner (0,0)")
        print("═"*58)

    # ── Bomb safety ───────────────────────────────────────────────────────────
    def _safety_score(self, fruit, bombs):
        """
        0.0  = fruit is inside the hard-reject bomb zone (never target)
        0..1 = distance-based score (higher = safer)
        Checks BOTH current center AND predicted position for BOTH fruit and bomb
        for maximum safety.
        """
        if not bombs:
            return 1.0

        f_positions = [fruit["center"]]
        if "predicted_pos" in fruit:
            f_positions.append(fruit["predicted_pos"])

        for fx, fy in f_positions:
            for b in bombs:
                b_positions = [b["center"]]
                if "predicted_pos" in b:
                    b_positions.append(b["predicted_pos"])
                
                for bx, by in b_positions:
                    if (abs(fx-bx) < BOMB_HORIZONTAL_DANGER_DISTANCE
                            and abs(fy-by) < BOMB_VERTICAL_DANGER_DISTANCE):
                        return 0.0

        min_dist = 9999.0
        for fx, fy in f_positions:
            for b in bombs:
                b_positions = [b["center"]]
                if "predicted_pos" in b:
                    b_positions.append(b["predicted_pos"])
                for bx, by in b_positions:
                    dist = math.hypot(fx-bx, fy-by)
                    if dist < min_dist:
                        min_dist = dist
                        
        return min(1.0, min_dist / BOMB_SAFETY_DISTANCE)

    def _point_safe(self, x, y, bombs):
        """True if point (x,y) is not within BOMB_ENDPOINT_BUFFER of any bomb's current or predicted positions."""
        buf = globals().get("BOMB_ENDPOINT_BUFFER", BOMB_PATH_BUFFER + 15)
        for b in bombs:
            b_positions = [b["center"]]
            if "predicted_pos" in b:
                b_positions.append(b["predicted_pos"])
            for bx, by in b_positions:
                if math.hypot(x-bx, y-by) < buf:
                    return False
        return True

    def _path_clear(self, sx, sy, ex, ey, bombs):
        """
        True if the swipe path AND both endpoints are clear of all bombs' current and predicted positions.
        """
        if not bombs:
            return True
        buf = globals().get("BOMB_ENDPOINT_BUFFER", BOMB_PATH_BUFFER + 15)
        for b in bombs:
            b_positions = [b["center"]]
            if "predicted_pos" in b:
                b_positions.append(b["predicted_pos"])
            for bx, by in b_positions:
                if _seg_pt_dist(sx, sy, ex, ey, bx, by) < BOMB_PATH_BUFFER:
                    return False
                if math.hypot(sx-bx, sy-by) < buf:
                    return False
                if math.hypot(ex-bx, ey-by) < buf:
                    return False
        return True

    # ── Swipe geometry ────────────────────────────────────────────────────────
    def _half_len(self, fruit):
        if "bbox" in fruit:
            bx1, _, bx2, _ = fruit["bbox"]
            return max(int((bx2-bx1)*0.50)+10, 35)  # tighter for mobile/scrcpy
        vx, vy = fruit.get("velocity", (0, 80))
        return max(35, min(60, int(SWIPE_LENGTH_BASE + min(15, math.hypot(vx, vy)*0.03))))

    def _v_span(self, fruit):
        if "bbox" in fruit:
            _, by1, _, by2 = fruit["bbox"]
            return max(int((by2-by1)*0.40), 12)
        return SWIPE_VERTICAL_SPAN

    def _is_special(self, fruit):
        ftype = fruit.get("type", "")
        cname = fruit.get("class_name", "")
        return ftype in SPECIAL_BANANA_TYPES or "banana" in cname

    def _swipe_candidates(self, fruit):
        px, py = fruit.get("predicted_pos", fruit["center"])
        vx, vy = fruit.get("velocity", (0, 50))

        speed = math.hypot(vx, vy)
        lead = min(0.020, speed * 0.00005)
        px += vx * lead
        py += vy * lead

        sw = self._half_len(fruit)
        vs = self._v_span(fruit)
        raw = [
            (px - sw, py - vs, px + sw, py + vs),
            (px - sw, py + vs, px + sw, py - vs),
            (px - sw, py,      px + sw, py),
            (px,      py - sw, px,      py + sw),
        ]

        W, H = self.frame_w, self.frame_h
        candidates = []
        for sx, sy, ex, ey in raw:
            candidates.append((
                max(3, min(int(sx), W - 3)),
                max(3, min(int(sy), H - 3)),
                max(3, min(int(ex), W - 3)),
                max(3, min(int(ey), H - 3)),
            ))
        return candidates

    def _best_swipe_for(self, fruit, bombs):
        for sx, sy, ex, ey in self._swipe_candidates(fruit):
            if self._path_clear(sx, sy, ex, ey, bombs):
                rx, ry = CAPTURE_REGION[0], CAPTURE_REGION[1]
                return rx + sx, ry + sy, rx + ex, ry + ey
        return None

    def _best_special_target(self, fruits, bombs, now):
        if self.game_start_time is not None and now - self.game_start_time >= GAME_DURATION:
            return None, 0.0
        if not fruits or now - self.last_swipe_t < SWIPE_COOLDOWN:
            return None, 0.0

        best, best_score = None, -999.0
        for f in fruits:
            if not self._is_special(f):
                continue

            tid = f.get("track_id", -1)
            if tid >= 0 and now - self.fruit_hit_t.get(tid, 0.0) < FRUIT_COOLDOWN * 0.45:
                continue

            px, py = f.get("predicted_pos", f["center"])
            h = py / self.frame_h
            if not (SPECIAL_HEIGHT_SAFE_MIN < h < SPECIAL_HEIGHT_SAFE_MAX):
                continue

            safety = self._safety_score(f, bombs)
            if safety < MIN_SAFETY_SCORE:
                continue

            planned = self._best_swipe_for(f, bombs)
            if planned is None:
                continue

            f["_planned_swipe"] = planned
            conf = f.get("confidence", 0.75)
            tte = f.get("time_to_exit", 99.0)
            urgency = URGENCY_SCORE_BONUS if tte < URGENCY_TIME_THRESHOLD * 1.6 else 0.0
            score = SPECIAL_BANANA_SCORE_BONUS + safety + conf + urgency
            if score > best_score:
                best_score, best = score, f

        return best, best_score

    # ── Target selection ──────────────────────────────────────────────────────
    def _best_target(self, fruits, bombs, now):
        """
        Score each fruit. Return (best_fruit, score) or (None, 0).
        Priorities: safety > urgency > confidence > position.
        """
        # Exceeded 10-minute game duration check
        if self.game_start_time is not None and now - self.game_start_time >= GAME_DURATION:
            return None, 0.0

        if not fruits:
            return None, 0.0
        if now - self.last_swipe_t < SWIPE_COOLDOWN:
            return None, 0.0

        best, best_score = None, -999.0

        for f in fruits:
            tid = f.get("track_id", -1)

            # Per-fruit cooldown
            if tid >= 0 and now - self.fruit_hit_t.get(tid, 0.0) < FRUIT_COOLDOWN:
                continue

            # Static object exclusion (ignore UI decorations/icons)
            if f.get("is_static", False):
                continue

            # Height filter
            px, py = f.get("predicted_pos", f["center"])
            h = py / self.frame_h
            if not (HEIGHT_SAFE_MIN < h < HEIGHT_SAFE_MAX):
                continue

            # Bomb proximity
            safety = self._safety_score(f, bombs)
            if safety < MIN_SAFETY_SCORE:
                continue

            planned = self._best_swipe_for(f, bombs)
            if planned is None:
                continue
            f["_planned_swipe"] = planned

            # Score
            conf  = f.get("confidence", 0.65)
            tte   = f.get("time_to_exit", 99.0)
            _, vy = f.get("velocity", (0, 0))

            special_bonus = SPECIAL_BANANA_SCORE_BONUS if self._is_special(f) else 0.0

            urgency   = URGENCY_SCORE_BONUS if tte < URGENCY_TIME_THRESHOLD else 0.0
            falling   = 0.18 if (vy > 200.0 and h > 0.50) else 0.0
            pos_score = 1.0 - abs(h - 0.52)

            score = safety*0.40 + conf*0.22 + pos_score*0.10 + urgency + falling + special_bonus

            if score > best_score:
                best_score, best = score, f

        return best, best_score

    # ── Execute single swipe ──────────────────────────────────────────────────
    def _swipe_single(self, fruit, now, bombs=None):
        planned = fruit.get("_planned_swipe")
        if planned is None:
            planned = self._best_swipe_for(fruit, bombs or [])
        if planned is None:
            return False

        abs_sx, abs_sy, abs_ex, abs_ey = planned
        _, vy = fruit.get("velocity", (0, 50))

        self.mouse.perform_swipe(abs_sx, abs_sy, abs_ex, abs_ey,
                                 duration=MIN_SWIPE_DURATION)
        self._register_swipe([fruit], now)

        conf = fruit.get("confidence", 0)
        tte  = fruit.get("time_to_exit", 99)
        class_name = fruit.get("class_name", "fruit")
        emoji = "🍌" if "banana" in class_name else "🍉"
        print(f"\n{emoji} SLICE {class_name.upper()} T{fruit.get('track_id','?')}  "
              f"conf={conf:.2f}  vy={vy:.0f}  tte={tte:.2f}s")
        return True

    # ── Execute combo sweep ───────────────────────────────────────────────────
    def _swipe_combo(self, cluster, waypoints, now):
        n   = len(cluster)
        dur = min(MAX_SWIPE_DURATION, MIN_SWIPE_DURATION + n * 0.006)
        s, e = waypoints
        self.mouse.perform_swipe(s[0], s[1], e[0], e[1], duration=dur)
        self._register_swipe(cluster, now)
        self.total_combos += 1
        print(f"\n🔥 COMBO ×{n}  [{n} fruits in one slash]  best={self.best_streak}")

    # ── Stats ─────────────────────────────────────────────────────────────────
    def _register_swipe(self, fruits, now):
        count = len(fruits)
        for fruit in fruits:
            tid = fruit.get("track_id", -1)
            if tid >= 0:
                self.fruit_hit_t[tid] = now
        self.total_swipes += 1
        self.sliced       += count
        self.last_swipe_t  = now
        self.consecutive  += count
        if self.consecutive > self.best_streak:
            self.best_streak = self.consecutive

    def _miss(self):
        if self.consecutive > 0:
            self.consecutive = 0

    # ── CV fallback ───────────────────────────────────────────────────────────
    def _cv_detect(self, frame):
        f1 = find_targets(frame, LOWER_RED,  UPPER_RED,  MIN_FRUIT_AREA)
        f2 = find_targets(frame, LOWER_RED2, UPPER_RED2, MIN_FRUIT_AREA)
        b  = find_targets(frame, LOWER_BOMB, UPPER_BOMB, MIN_BOMB_AREA)
        out  = [
            {"type": "fruit", "class_name": "fruit", "center": x["center"], "confidence": 0.65}
            for x in f1 + f2
        ]
        out += [
            {"type": "bomb", "class_name": "bomb", "center": x["center"], "confidence": 0.65}
            for x in b
        ]
        return out

    # ── Debug overlay ─────────────────────────────────────────────────────────
    def _overlay(self, frame, fruits, bombs, wp):
        if frame is None:
            return
        vis = frame.copy()
        self.tracker.draw_predictions(vis, fruits)
        self.detector.draw_detections(vis, fruits + bombs)
        if wp:
            s, e = wp
            rx, ry = CAPTURE_REGION[0], CAPTURE_REGION[1]
            cv2.line(vis, (s[0]-rx, s[1]-ry), (e[0]-rx, e[1]-ry), (0,80,255), 3)
        hud = (f"FPS:{self._fps():.0f}  SW:{self.total_swipes}  "
               f"CMB:{self.total_combos}  STREAK:{self.consecutive}  BEST:{self.best_streak}")
        cv2.putText(vis, hud, (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, (30, 255, 120), 2)
        cv2.imshow("FruitNinja-Precision", vis)
        cv2.waitKey(1)

    def _fps(self):
        if not self.frame_times:
            return 0.0
        return 1.0 / (sum(self.frame_times) / len(self.frame_times))

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        print("\n🚀 Bot running — start the game NOW.")
        print("   Press F8 or ESC to stop cleanly.\n")
        wp = None

        try:
            while True:
                t0  = time.time()
                now = t0

                # Emergency stop — top-left corner
                pos = pyautogui.position()
                if pos[0] < 8 and pos[1] < 8:
                    raise pyautogui.FailSafeException()

                # ——— F8 / ESC clean stop (no exception needed) —————————————
                if _key_pressed(VK_F8) or _key_pressed(VK_ESC):
                    print("\n⏹  Stop key pressed — exiting cleanly…")
                    break

                # ── 1. Capture ────────────────────────────────────────────────
                frame = self.capture.get_frame()
                if frame is None:
                    time.sleep(0.003)
                    continue

                # ── 2. Detect ─────────────────────────────────────────────────
                tdet = time.time()
                if USE_ML_DETECTION and self.detector.initialized:
                    raw = self.detector.detect_objects(frame)
                else:
                    raw = self._cv_detect(frame)

                # Merge color-segmented special bananas
                specials = detect_special_objects(frame)
                for s in specials:
                    sc = s["center"]
                    merged = False
                    for r in raw:
                        rc = r["center"]
                        if (r["type"] == "fruit"
                                and math.hypot(sc[0] - rc[0], sc[1] - rc[1]) < SPECIAL_MERGE_DISTANCE):
                            r["type"] = s["type"]
                            r["class_name"] = s["class_name"]
                            r["bbox"] = s["bbox"]
                            merged = True
                            break
                    if not merged:
                        raw.append(s)

                self.det_times.append(time.time() - tdet)

                # Filter out detections in the top-left score exclusion zone
                raw = [
                    d for d in raw
                    if not (d["center"][0] < SCORE_ZONE_EXCLUDE_X and d["center"][1] < SCORE_ZONE_EXCLUDE_Y)
                ]

                raw_fruits = [d for d in raw if d["type"] != "bomb"]
                raw_bombs  = [d for d in raw if d["type"] == "bomb"]

                # ── 3. Track ──────────────────────────────────────────────────
                tracked = self.tracker.update(raw_fruits + raw_bombs)
                fruits  = [f for f in tracked if f["type"] != "bomb"]
                bombs   = [f for f in tracked if f["type"] == "bomb"]

                # ── 4. Purge stale cooldowns ──────────────────────────────────
                self.fruit_hit_t = {
                    tid: t for tid, t in self.fruit_hit_t.items()
                    if now - t < FRUIT_COOLDOWN
                }

                # ── 5. State Machine & Checks ─────────────────────────────────
                if self.frame_count % GAME_OVER_CHECK_INTERVAL == 0:
                    if is_game_over(frame):
                        if self.state != 2:
                            print("\n[State] Transition to GAME OVER")
                            self.state = 2
                            self.game_start_time = None
                    elif AUTO_PLAY_ENABLED and is_main_menu(frame):
                        if self.state != 1:
                            print("\n[State] Transition to MAIN MENU")
                            self.state = 1
                            self.game_start_time = None

                # Execute state behaviors
                if self.state == 2:  # GAME_OVER
                    print("\n[GameOver] Auto-restarting…")
                    self.consecutive = 0
                    click_restart(self.mouse)
                    self.state = 1        # go to MENU state so we slash the crown
                    self.menu_sliced = False  # allow immediate re-slash
                    self.frame_count += 1
                    time.sleep(1.0)       # slow down bot during transitions
                    continue

                elif self.state == 1:  # MAIN MENU — slash the golden crown to start
                    # Slash immediately on entry, then every MENU_CHECK_INTERVAL frames
                    if not self.menu_sliced or self.frame_count % MENU_CHECK_INTERVAL == 0:
                        if slice_start_fruit(self.mouse, frame):
                            self.menu_sliced = True
                            self.state = 0   # transition to playing state
                            self.game_start_time = time.time()
                        else:
                            self.menu_sliced = False
                    self.frame_count += 1
                    time.sleep(1.0)       # slow down bot during transitions
                    continue

                # ── 6. Decide & act ───────────────────────────────────────────
                acted = False
                wp    = None
                cooldown_ok = (now - self.last_swipe_t >= SWIPE_COOLDOWN)

                if cooldown_ok:
                    special, score = self._best_special_target(fruits, bombs, now)
                    if special and score > SPECIAL_BANANA_SCORE_BONUS:
                        acted = self._swipe_single(special, now, bombs)

                if not acted and cooldown_ok and COMBO_SWEEP_ENABLED and len(fruits) >= COMBO_MIN_FRUITS:
                    # Only consider fruits that are ready (not on cooldown)
                    ready = [f for f in fruits
                             if now - self.fruit_hit_t.get(
                                 f.get("track_id", -1), 0.0) >= FRUIT_COOLDOWN]
                    if len(ready) >= COMBO_MIN_FRUITS:
                        clusters = find_clusters(ready, bombs)
                        for cluster in clusters:
                            waypoints = plan_combo(cluster, bombs,
                                                   self.frame_w, self.frame_h)
                            if waypoints:
                                wp = waypoints
                                self._swipe_combo(cluster, wp, now)
                                acted = True
                                break

                if not acted and cooldown_ok:
                    target, score = self._best_target(fruits, bombs, now)
                    if target and score > 0.28:
                        acted = self._swipe_single(target, now, bombs)

                if not acted and fruits and cooldown_ok:
                    self._miss()

                # ── 7. Stats ──────────────────────────────────────────────────
                ft = time.time() - t0
                self.frame_times.append(ft)
                if len(self.frame_times) > 40: self.frame_times.pop(0)
                if len(self.det_times)   > 40: self.det_times.pop(0)

                avg_det = sum(self.det_times)/len(self.det_times) if self.det_times else 1
                det_fps = 1.0 / avg_det if avg_det > 0 else 0

                # Compute remaining game timer
                if self.state == 0 and self.game_start_time is not None:
                    elapsed = time.time() - self.game_start_time
                    time_left = max(0.0, GAME_DURATION - elapsed)
                    timer_str = f"{int(time_left)//60:02d}:{int(time_left)%60:02d}"
                else:
                    timer_str = "10:00"

                special_count = sum(1 for f in fruits if self._is_special(f))

                print(
                    f"FPS:{self._fps():5.1f}  DET:{det_fps:5.1f}  "
                    f"TMR:{timer_str}  "
                    f"F={len(fruits):2d} S={special_count:1d} B={len(bombs):1d}  "
                    f"SW:{self.total_swipes} CMB:{self.total_combos} "
                    f"STREAK:{self.consecutive:3d} BEST:{self.best_streak}",
                    end="\r", flush=True
                )

                if DEBUG_OVERLAY:
                    self._overlay(frame, fruits, bombs, wp)

                self.frame_count += 1

        except pyautogui.FailSafeException:
            print("\n⚠️  Emergency stop (top-left corner)")
        except KeyboardInterrupt:
            print("\n⏹  Stopped by user (Ctrl+C)")
        except Exception as e:
            import traceback
            print(f"\n❌ ERROR: {e}")
            traceback.print_exc()
        finally:
            # ——— ALWAYS release mouse + park cursor ————————————————————
            print("\nReleasing mouse…", end=" ", flush=True)
            self.mouse.emergency_release()
            print("done.")
            self.capture.release()
            if DEBUG_OVERLAY:
                cv2.destroyAllWindows()
            self._stats()

    def _stats(self):
        print("\n" + "═"*52)
        print("🏁  SESSION STATS")
        print("═"*52)
        print(f"  Total swipes  : {self.total_swipes}")
        print(f"  Fruits sliced : {self.sliced}")
        print(f"  Combo sweeps  : {self.total_combos}")
        print(f"  Best streak   : {self.best_streak}")
        if self.total_swipes:
            print(f"  Fruits/swipe  : {self.sliced/self.total_swipes:.2f}")
        print("═"*52)


if __name__ == "__main__":
    bot = FruitNinjaBot()
    bot.run()
