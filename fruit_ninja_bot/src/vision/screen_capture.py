import cv2
import numpy as np
import time

# Prefer dxcam (much lower latency + higher FPS on Windows)
try:
    import dxcam
    DXCAM_AVAILABLE = True
except Exception:
    DXCAM_AVAILABLE = False

try:
    from mss import mss
    MSS_AVAILABLE = True
except Exception:
    MSS_AVAILABLE = False


class GameCapture:
    """
    Ultra-low-latency screen capture.
    Primary: dxcam (when enabled) - designed for gaming, near-zero overhead.
    Fallback: mss
    Always returns the *latest* frame. No artificial dropping for max responsiveness.
    """
    
    def __init__(self, capture_region=None, target_fps=120, use_dxcam=True):
        self.capture_region = capture_region
        self.target_fps = target_fps
        self.use_dxcam = use_dxcam and DXCAM_AVAILABLE
        
        self.camera = None
        self.monitor = None
        
        width = height = None
        left = top = 0
        
        if capture_region:
            left, top, right, bottom = capture_region
            width = right - left
            height = bottom - top
        
        if self.use_dxcam:
            try:
                # dxcam is excellent: region=(left, top, right, bottom)
                region = (left, top, left + width, top + height) if capture_region else None
                self.camera = dxcam.create(output_idx=0, output_color="BGR")
                # Warm up
                _ = self.camera.grab(region=region)
                print(f"✓ DXCAM capture initialized (region={region}) - ULTRA FAST")
                self._dxcam_region = region
                self._using = "dxcam"
            except Exception as e:
                print(f"dxcam init failed ({e}), falling back to mss")
                self.use_dxcam = False
        
        if not self.use_dxcam:
            if not MSS_AVAILABLE:
                raise Exception("Neither dxcam nor mss available for capture")
            self.camera = mss()
            if capture_region:
                self.monitor = {
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height
                }
            else:
                self.monitor = self.camera.monitors[1]
            print("✓ MSS capture initialized (slower fallback)")
            self._using = "mss"
    
    def get_frame(self):
        """Return the absolute latest frame with minimal overhead."""
        try:
            if self.use_dxcam and self.camera:
                frame = self.camera.grab(region=self._dxcam_region)
                if frame is not None:
                    # dxcam already gives BGR (or RGB depending on version)
                    if len(frame.shape) == 3 and frame.shape[2] == 3:
                        return frame
                    # Fallback convert if needed
                    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR) if frame.shape[2] == 4 else frame
                return None
            else:
                # mss path
                sct_img = self.camera.grab(self.monitor)
                if sct_img:
                    frame = np.array(sct_img, dtype=np.uint8)
                    return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        except Exception as e:
            # Silent on hot path except rare prints
            if time.time() % 5 < 0.1:
                print(f"Capture error: {e}")
        return None
    
    def release(self):
        """Clean up."""
        try:
            if self.use_dxcam and self.camera:
                self.camera.stop()
            elif hasattr(self.camera, 'close'):
                self.camera.close()
        except:
            pass

# Test function
if __name__ == "__main__":
    from src.utils.config import CAPTURE_REGION
    
    print("Testing DXCAM / capture speed (ultra mode)...")
    capture = GameCapture(CAPTURE_REGION, target_fps=120, use_dxcam=True)
    
    try:
        frames = 0
        start_time = time.time()
        test_duration = 4.0
        
        while time.time() - start_time < test_duration:
            frame = capture.get_frame()
            if frame is not None:
                frames += 1
                if frames % 15 == 0:
                    current_fps = frames / (time.time() - start_time)
                    print(f"Frames: {frames}, Current FPS: {current_fps:.1f}")
        
        end_time = time.time()
        total_time = end_time - start_time
        fps = frames / total_time if total_time > 0 else 0
        print(f"✅ Final: {frames} frames in {total_time:.2f}s = {fps:.1f} FPS")
        
    except Exception as e:
        print(f"Test error: {e}")
    finally:
        capture.release()