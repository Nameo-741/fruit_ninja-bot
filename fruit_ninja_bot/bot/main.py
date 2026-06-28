"""
main.py
Orchestrator for the Fruit Ninja bot.

Current status (Phase 1):
  - Capture + Hybrid Detect + Centroid Tracker + Debug Overlay
  - State machine (basic)
  - Ready for predict.py + planner.py + input_exec.py wiring

Run examples:
    python -m bot.main --debug
    python -m bot.main --debug --mode safe
    python -m bot.calibrate          # first time only
"""
import argparse
import time
import sys
import signal

from .capture import ScreenCapture
from .detect import detect_objects, CentroidTracker, draw_debug_overlay
from .state_machine import GameStateMachine, GameState
from .planner import Planner
from .input_exec import InputExecutor
from .config import load_config, get, set_runtime
from .predict import predict_positions


def parse_args():
    p = argparse.ArgumentParser(description="Fruit Ninja Super Bot")
    p.add_argument("--debug", action="store_true", help="Show live cv2 debug overlay")
    p.add_argument("--mode", choices=["safe", "max-score"], default=None,
                   help="Aggressiveness (overrides config)")
    p.add_argument("--config", default=None)
    p.add_argument("--no-input", action="store_true", help="Disable actual mouse input (vision only)")
    return p.parse_args()


def main():
    args = parse_args()
    load_config(args.config)

    if args.mode:
        set_runtime("planner.aggressiveness", args.mode)

    print("=== SUPERHUMAN FRUIT NINJA BOT (Phase 1) ===")
    print(f"Debug overlay: {args.debug}")
    print(f"Aggressiveness: {get('planner.aggressiveness')}")
    print("Press Ctrl+C or move mouse top-left (failsafe) to stop.\n")

    capture = ScreenCapture(target_fps=get("capture.target_fps", 90))
    tracker = CentroidTracker()
    state_machine = GameStateMachine()
    planner = Planner()
    executor = InputExecutor()

    if not args.no_input:
        executor.start()

    frame_shape = None
    loop_count = 0
    t_start = time.time()

    def handle_sigint(*_):
        print("\nShutting down...")
        executor.stop()
        capture.release()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        while True:
            loop_start = time.time()

            frame = capture.get_frame()
            if frame is None:
                time.sleep(0.003)
                continue

            if frame_shape is None:
                frame_shape = frame.shape[:2]

            # 1. Detect + Track
            raw_dets = detect_objects(frame)
            tracked = tracker.update(raw_dets)

            # 2. State
            current_state = state_machine.update(frame, len(tracked))

            # 3. Predict (for future planner)
            predictions = predict_positions(tracked)

            # 4. Planner (currently only enqueues when in PLAYING)
            actions = []
            if current_state == GameState.PLAYING:
                actions = planner.plan(tracked, frame_shape)
                if actions:
                    planner.enqueue(actions)

            # 5. Execute (if enabled)
            if not args.no_input:
                while True:
                    act = planner.get_next_action()
                    if not act:
                        break
                    executor.submit(act)

            # 6. Debug
            if args.debug:
                planned = [a.points for a in planner.action_queue] if planner.action_queue else []
                bomb_zones = []
                for obj in tracked:
                    if obj.type == "bomb":
                        bomb_zones.append((*obj.center, 55))
                vis = draw_debug_overlay(frame, tracked, planned, bomb_zones)

                # state + fps
                fps = capture.get_fps()
                txt = f"STATE:{current_state.name}  FPS:{fps:.1f}  objs:{len(tracked)}"
                cv2.putText(vis, txt, (10, frame.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                cv2.imshow("Fruit Ninja Bot - DEBUG (Phase 1)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

            loop_count += 1

            # Performance pacing
            target_ms = get("performance.target_loop_ms", 14) / 1000.0
            elapsed = time.time() - loop_start
            if elapsed < target_ms:
                time.sleep(target_ms - elapsed)

    finally:
        executor.stop()
        capture.release()
        if args.debug:
            cv2.destroyAllWindows()
        elapsed = time.time() - t_start
        print(f"\nSession ended. {loop_count} loops in {elapsed:.1f}s")
        print(f"Avg loop rate: {loop_count / max(0.1, elapsed):.1f} Hz")


if __name__ == "__main__":
    main()
