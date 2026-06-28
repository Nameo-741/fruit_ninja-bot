"""
debug_overlay.py
Visual verification tool for capture.py + detect.py only.

Run:
    python -m bot.debug_overlay
    python -m bot.debug_overlay --region 200,150,1100,750

This shows:
  - Raw captured region
  - Detected objects with type (fruit / bomb / powerup)
  - Tracker IDs and trails
  - FPS

Use this to validate HSV ranges and bomb rejection BEFORE wiring prediction/planner.
"""
import argparse
import time
import sys
import cv2

# Allow running as script
if __package__ is None or __package__ == "":
    sys.path.insert(0, ".")

from bot.capture import ScreenCapture
from bot.detect import detect_objects, CentroidTracker, draw_debug_overlay


def parse_region(s: str):
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("Region must be left,top,right,bottom")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=str, default=None,
                        help="Override region as left,top,right,bottom")
    parser.add_argument("--fps", type=int, default=70)
    args = parser.parse_args()

    region = parse_region(args.region) if args.region else None

    print("=== Fruit Ninja Detection Debug Overlay ===")
    print("Controls:")
    print("  q     - quit")
    print("  r     - reset tracker")
    print("  s     - save current frame as debug_frame.png")
    print()
    print("IMPORTANT: If you see bombs labeled as fruit, tune detection.bomb_hsv or shape params in config.yaml")
    print()

    cap = ScreenCapture(region=region, target_fps=args.fps)
    tracker = CentroidTracker()

    print(f"Capture region: {cap.get_region()}")

    frame_count = 0
    t0 = time.time()

    try:
        while True:
            loop_start = time.time()
            frame = cap.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue

            raw = detect_objects(frame)
            tracked = tracker.update(raw)

            # Prepare planned_swipes=None for now
            vis = draw_debug_overlay(frame, tracked)

            # HUD
            fps = cap.get_fps()
            hud = f"FPS:{fps:5.1f}  Objects:{len(tracked)}  (fruit={sum(1 for t in tracked if t.type=='fruit')}, " \
                  f"bomb={sum(1 for t in tracked if t.type=='bomb')})"
            cv2.putText(vis, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

            cv2.imshow("Fruit Ninja - Detection Debug (capture+detect only)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('r'):
                tracker.reset()
                print("[debug] Tracker reset")
            if key == ord('s'):
                cv2.imwrite("debug_frame.png", frame)
                print("[debug] Saved debug_frame.png")

            frame_count += 1

            # crude frame pacing
            dt = time.time() - loop_start
            target = 1.0 / args.fps
            if dt < target:
                time.sleep(target - dt)

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        elapsed = time.time() - t0
        print(f"\nDone. {frame_count} frames in {elapsed:.1f}s → {frame_count/elapsed:.1f} FPS avg")


if __name__ == "__main__":
    main()
