import numpy as np
import os

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))   # src/utils
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE_DIR))   # fruit_ninja_bot root

# ==================== SCREEN CAPTURE REGION ====================
# (left, top, right, bottom) — set by calibrate_region.py
CAPTURE_REGION = (59, 147, 664, 439)

# ==================== COLOR RANGES (HSV) — CV fallback only ====================
LOWER_RED  = np.array([0,   150, 150])
UPPER_RED  = np.array([10,  255, 255])
LOWER_RED2 = np.array([170, 150, 150])
UPPER_RED2 = np.array([180, 255, 255])
LOWER_BOMB = np.array([0,   0,   0  ])
UPPER_BOMB = np.array([180, 100, 100])

# ==================== CAPTURE ====================
ULTRA_FAST_MODE    = True
USE_DXCAM          = True
CAPTURE_FPS_TARGET = 120

# ==================== ML DETECTION ====================
USE_ML_DETECTION        = True
ML_CONFIDENCE_THRESHOLD = 0.45   # higher = fewer false positives
ML_IMG_SIZE             = 480
ML_HALF_PRECISION       = True
ML_MAX_DET              = 12

# ==================== KALMAN TRACKING ====================
TRACKING_BASE_GATE     = 60    # px
TRACKING_VEL_GATE_MULT = 2.0
TRACKING_MAX_LOST      = 5    # frames before track is killed
TRACKING_MIN_HITS      = 1    # act on FIRST detection (was 2 — was wasting one frame)
KALMAN_PROCESS_NOISE   = 7.0
KALMAN_MEAS_NOISE      = 5.0
MAX_HISTORY            = 16

# ==================== SWIPE TIMING ====================
FRAME_SKIP         = 0
SWIPE_COOLDOWN     = 0.038   # 38ms — 60% more strikes vs 60ms, still registers cleanly
FRUIT_COOLDOWN     = 0.28    # 280ms per-fruit — re-target much faster
MIN_SWIPE_DURATION = 0.020   # faster drag — still detected as a slice
MAX_SWIPE_DURATION = 0.040
SWIPE_STEPS         = 10     # 10 steps = smooth + faster than 12
INSTANT_SWIPE_STEPS = 5      # rapid/frenzy mode

SWIPE_LENGTH_BASE   = 45     # half-length of single-fruit swipe (px) — reduced for mobile/scrcpy precision
SWIPE_VERTICAL_SPAN = 8      # reduced vertical span for tight, precise slices
PREDICTION_LEAD     = 0.038  # seconds ahead — tuned for 25fps loop

# ==================== COMBO SWEEPS ====================
COMBO_SWEEP_ENABLED       = True
COMBO_MIN_FRUITS          = 2
COMBO_ALIGNMENT_TOLERANCE = 90    # px — wider = more combos triggered
COMBO_SWIPE_MARGIN        = 20    # px extra each side of the cluster — tightened for mobile precision
COMBO_MAX_CLUSTER_DIST    = 320   # px — max spread of a cluster

# ==================== SCORING / URGENCY ====================
URGENCY_TIME_THRESHOLD = 0.45    # seconds
URGENCY_SCORE_BONUS    = 0.50
HEIGHT_SAFE_MIN        = 0.12    # 12% from top
HEIGHT_SAFE_MAX        = 0.88    # 88% from top

# ==================== BOMB AVOIDANCE (MAXIMUM STRICTNESS) ====================
BOMB_SAFETY_DISTANCE            = 280   # px — wide soft-score penalty radius
BOMB_HORIZONTAL_DANGER_DISTANCE = 160   # px — hard reject zone width
BOMB_VERTICAL_DANGER_DISTANCE   = 100   # px — hard reject zone height
MIN_SAFETY_SCORE                = 0.72  # reject anything not clearly away from bombs
BOMB_PATH_BUFFER                = 70    # px — clearance along entire swipe path
BOMB_ENDPOINT_BUFFER            = 80    # px — clearance at swipe START and END points

# ==================== AREA FILTERS ====================
MIN_FRUIT_AREA = 80
MIN_BOMB_AREA  = 45

# ==================== SPECIAL MODES ====================
POMEGRANATE_TIME_THRESHOLD = 1.0
RAPID_MODE_DURATION        = 4.0
SPECIAL_BANANA_TYPES       = ("freeze_banana", "frenzy_banana", "double_banana", "special_banana")
SPECIAL_BANANA_SCORE_BONUS = 4.0
SPECIAL_MERGE_DISTANCE     = 90
SPECIAL_HEIGHT_SAFE_MIN    = 0.05
SPECIAL_HEIGHT_SAFE_MAX    = 0.95

# ==================== COLOR RANGES FOR SPECIAL BANANAS (HSV) ====================
LOWER_FREEZE = np.array([85,  130, 120])
UPPER_FREEZE = np.array([105, 255, 255])
LOWER_FRENZY = np.array([135, 130, 120])
UPPER_FRENZY = np.array([165, 255, 255])
LOWER_DOUBLE = np.array([14,  90, 110])
UPPER_DOUBLE = np.array([44,  255, 255])
MIN_BANANA_AREA = 90

# ==================== AUTO-PLAY & AUTO-RESTART ====================
AUTO_PLAY_ENABLED        = True
AUTO_RESTART             = True
AUTO_RESTART_DELAY       = 1.2
GAME_DURATION            = 600     # 10 minutes game session duration
GAME_OVER_THRESHOLD      = 0.76
GAME_OVER_CHECK_INTERVAL = 12     # check more frequently for responsive state changes
MENU_CHECK_INTERVAL      = 25     # check menu state periodically
# Coords of the golden crown "Play Game" button, relative to the capture frame.
# The crown sits near the bottom-left.
MENU_START_FRUIT_COORDS  = (162, 468)  # (x, y) relative to capture region
MENU_SLICE_HALFWIDTH     = 100         # half-width of the slash across the crown


# ==================== DEBUG ====================
DEBUG_OVERLAY     = False   # True = OpenCV window with live detections
DEBUG_SAVE_FRAMES = False

# ==================== FILE PATHS ====================
GAME_OVER_TEMPLATE_PATH  = os.path.join(PROJECT_ROOT, "data", "game_over_template.png")
START_GAME_TEMPLATE_PATH = os.path.join(PROJECT_ROOT, "data", "start_game_template.png")
MODEL_PATH               = os.path.join(PROJECT_ROOT, "data", "models", "fruit_ninja_yolo.pt")


# ==================== SCORE ZONE EXCLUSION ====================
# Ignore static fruits in the top-left score area (e.g. the watermelon score icon)
SCORE_ZONE_EXCLUDE_X = 260
SCORE_ZONE_EXCLUDE_Y = 130

print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"MODEL_PATH:   {MODEL_PATH}")
print(f"GAME_OVER_TEMPLATE_PATH: {GAME_OVER_TEMPLATE_PATH}")
print(f"ULTRA_FAST={ULTRA_FAST_MODE} | DXCAM={USE_DXCAM} | "
      f"IMG_SZ={ML_IMG_SIZE} | COMBO={COMBO_SWEEP_ENABLED}")
