"""
Superhuman Fruit Ninja Bot (new clean implementation per spec)
Modular real-time perception + control system.
"""
from .config import load_config, get
from .capture import ScreenCapture
from .detect import detect_objects, CentroidTracker, TrackedObject, draw_debug_overlay
