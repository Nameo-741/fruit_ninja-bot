# Fruit Ninja Bot — Clean Modular Implementation (Spec-driven)

This is a **new** implementation built exactly to the detailed requirements you provided.

## Module Structure & Data Flow

```
bot/
├── __init__.py
├── config.py          # YAML loader + dot access
├── config.yaml        # ALL tunables (HSV, margins, timings, aggressiveness...)
├── capture.py         # mss screen capture + calibration.json support
├── detect.py          # Hybrid HSV+contour detection + bomb classifier + CentroidTracker
├── predict.py         # Parabola fitting + future position + apex calculation
├── planner.py         # The intelligence: best combo line OR prioritized swipes + bomb avoidance
├── input_exec.py      # Threaded Bezier swipe execution (never blocks perception)
├── state_machine.py   # MENU/PLAYING/GAME_OVER/RESTART + watchdog + template matching
├── calibrate.py       # 4-corner click tool (writes calibration.json)
├── debug_overlay.py   # Standalone visual verification of capture+detect
└── main.py            # Orchestrator (threads, state machine, planning loop)
```

### Data Flow (real-time perception + control)

```
Screen
   │
   ▼
capture.get_frame()  ──►  raw BGR
   │
   ▼
detect.detect_objects() + CentroidTracker.update()  ──►  list[TrackedObject]  (stable IDs)
   │
   ├─► state_machine.update()  ──►  GameState
   │
   ├─► predict_positions()  ──►  predicted coords + apex info per object
   │
   ▼
planner.plan()  ──►  best straight swipe line(s) OR individual swipes
   │                 (avoids current + predicted bomb positions)
   ▼
action queue  (thread-safe)
   │
   ▼  (separate thread)
input_exec.submit()  ──►  smooth Bezier mouse drag
```

Perception loop and input execution are decoupled.

## Getting Started (Phase 1)

1. **Install deps**
   ```bash
   pip install mss opencv-python numpy pyyaml pyautogui
   ```

2. **Calibrate (one time)**
   ```bash
   python -m bot.calibrate
   ```
   Click the four corners of the **play area** where fruits actually fly.

3. **Verify detection visually (what you asked for first)**
   ```bash
   python -m bot.debug_overlay
   # or with override
   python -m bot.debug_overlay --region 180,120,1050,720
   ```

4. **Run the bot (vision + basic planning only for now)**
   ```bash
   python -m bot.main --debug --mode max-score
   ```

   Add `--no-input` if you only want to watch planning without moving the mouse.

## What is implemented right now (as requested)

- capture.py + calibration.json
- detect.py (full hybrid color + shape bomb classifier + centroid tracker)
- debug_overlay.py
- Full skeleton for predict / planner / input / state / main

## Next (when you are happy with detection)

Tell me to wire:
- Full least-squares parabola in predict.py
- True optimal combo line search + action queue in planner
- Full threaded input + latency compensated slice points
- Complete state machine + auto-restart with button template matching + watchdog

## Important Assumptions (please confirm / recalibrate)

1. **Game layout**: Assumes axis-aligned rectangular play area. 4-corner calibration computes bounding box.
2. **Fruit colors**: Current HSV ranges target bright saturated reds/oranges/yellows/greens/purples/pinks typical of classic Fruit Ninja.
   - You almost certainly need to tune `detection.hsv_ranges` in config.yaml for your exact game version / lighting / emulator.
3. **Bombs**: Detected as very dark low-value regions + high circularity + optional smoke trail above the object. This is the most critical classifier — we bias heavily toward calling uncertain things "bomb".
4. **UI elements**: Score, lives, pause icons may trigger false "fruits". You can add exclusion zones later or use the static check in tracker.
5. **Input registration**: Bezier swipe duration/curvature must be tuned per game (too fast = ignored, too slow = misses fast fruit).
6. **State templates**: You need to provide `data/templates/game_over.png` and a "Restart/Play Again" button image for full auto-restart. Grab them with a screenshot tool from your game.
7. **Coordinate system**: All positions are in **capture region** pixel space (not full screen). Input execution currently uses absolute screen coords — future version should convert properly using the calibrated region offset.
8. **mss performance**: On Windows, mss is decent but dxcam (already in the old project) is often 2-3x faster. We followed the spec using mss.

## Safety

- pyautogui FAILSAFE is enabled (move mouse to 0,0 to abort).
- Always test first with `--no-input` + `--debug`.

This structure lets us improve any subsystem (especially the planner) independently.
