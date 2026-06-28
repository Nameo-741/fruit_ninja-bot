# 🍉 Fruit Ninja AI Bot Suite

An advanced, AI-powered automation suite for the classic game *Fruit Ninja*, built with Python. This repository contains multiple implementations ranging from deep learning-based object detection (YOLOv8) to high-speed modular HSV computer vision bots. It features low-latency screen capture, physics-based trajectory prediction (parabolic tracking), smart combo planning, bomb avoidance, and smooth human-like mouse gestures.

---

## 🗂️ Repository Structure

This workspace is structured to support different bot engines and modularity:

*   **[`fruit_ninja_bot/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot)**: The primary, high-performance bot implementation.
    *   **[`src/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/src)**: Core codebase utilizing YOLOv8 object detection, Kalman filter tracking, and DirectX-based screen capture.
        *   [`vision/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/src/vision): Real-time capture, ML detection, fruit tracking, and game state recognition.
        *   [`control/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/src/control): Input simulation including mouse controllers and Bezier curves.
        *   [`utils/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/src/utils): Configuration and tuning options.
    *   **[`bot/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/bot)**: A clean, spec-driven modular alternative implementation. It features a standalone HSV + Contour detector, Centroid tracker, and decoupled perception/control loops.
    *   **[`data/`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/data)**: Model weights, training dataset, and templates for game state detection.
    *   [`real_bot.py`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/real_bot.py): Main entry point for the YOLOv8-powered Kalman tracking bot.
    *   [`calibrate_region.py`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/calibrate_region.py): Calibration utility to define the game play window.
    *   [`debug_live.py`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/debug_live.py): Visual debugger showing live bounding boxes, tracking vectors, and state data.
*   **[`fruit-ninja-bot-2-main/`](file:///d:/Chinna%20prog/Agent/fruit-ninja-bot-2-main)**: A lightweight, single-script alternative bot implementation.

---

## ⚡ Key Features

1.  **Ultra-Low Latency Capture**: Uses Windows-optimized **DXCam** (DirectX-based high-speed frame capture) falling back to `mss` for high FPS and sub-millisecond grab times.
2.  **Object Detection (ML & HSV)**:
    *   *YOLOv8*: Real-time inference to detect fruits, special bananas, and bombs.
    *   *HSV Segmentation*: Fast fallback and contour-based shape analysis for speed and CPU-efficiency.
3.  **Kalman & Centroid Tracking**: Tracks fruit trajectories across frames, assigning persistent IDs to maintain history, velocities, and acceleration vectors.
4.  **Parabolic Prediction**: Fits quadratic equations to the tracking history to predict the apex and target slice points ahead of time.
5.  **Smart Swipe Engine**: Calculates optimal swipes to target multiple fruits at once (Combo sweeps) while strictly avoiding bombs using safety radii.
6.  **Human-like Input Simulation**: Employs Bezier curve math and multiple execution steps to swipe at targets smoothly, avoiding typical bot bans.
7.  **Auto-Play & Auto-Restart**: Uses template matching to detect "Game Over" and automatically click restart buttons for continuous training/runs.

---

## ⚙️ Prerequisites

*   **OS**: Windows (preferred for DXCam and Windows API inputs).
*   **Python**: Version 3.8 to 3.14.
*   **Fruit Ninja**: Running inside an emulator (e.g., BlueStacks, LDPlayer) or active on your primary screen.
*   **Hardware**: An NVIDIA GPU (CUDA supported) is highly recommended for running YOLOv8 in real-time.

---

## 🚀 Getting Started

### 1. Setup Virtual Environment

Navigate to the workspace root and activate the pre-configured virtual environment:

```powershell
# Activate .venv
.\.venv\Scripts\Activate.ps1
```

*Note: If you run into script execution restrictions in PowerShell, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` first.*

### 2. Install Dependencies

Install the comprehensive list of required libraries:

```powershell
pip install -r fruit_ninja_bot/requirements.txt
```

### 3. Screen Calibration

Before running the bot, you must tell it where the game window is located on your screen.

1.  Open *Fruit Ninja* and position the window.
2.  Run the calibration script:
    ```powershell
    python fruit_ninja_bot/calibrate_region.py
    ```
3.  Follow the terminal prompts: Hover over the **Top-Left** of your game board and press `ALT`, then hover over the **Bottom-Right** and press `ALT`.
4.  Copy the output `CAPTURE_REGION` line and paste it into [`fruit_ninja_bot/src/utils/config.py`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/src/utils/config.py#L9).

---

## 🎮 Running the Bots

### Option A: Main YOLO + Kalman Bot (Recommended)
This runs the primary bot which combines deep learning detection with Kalman filters and predictive combo swipes:

*   **Live Debug Mode (View what the bot sees without playing)**:
    ```powershell
    python fruit_ninja_bot/debug_live.py
    ```
*   **Active Autoplay**:
    ```powershell
    python fruit_ninja_bot/real_bot.py
    ```

### Option B: Clean Modular Bot (HSV + Action Queue)
This runs the spec-driven alternative which is modular and runs perception and input threads independently:

*   **Calibrate Modular Region**:
    ```powershell
    python -m fruit_ninja_bot.bot.calibrate
    ```
*   **Live Debug Mode**:
    ```powershell
    python -m fruit_ninja_bot.bot.debug_overlay
    ```
*   **Active Autoplay**:
    ```powershell
    python -m fruit_ninja_bot.bot.main --debug
    ```
    *Add `--no-input` to watch the tracking lines and decisions without simulating mouse swipes.*

---

## 🔧 Tuning Configuration

Tunables are located in:
*   Main Bot: [`fruit_ninja_bot/src/utils/config.py`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/src/utils/config.py)
*   Modular Bot: [`fruit_ninja_bot/bot/config.yaml`](file:///d:/Chinna%20prog/Agent/fruit_ninja_bot/bot/config.yaml)

You can adjust confidence thresholds, swipe timings, bomb safety zones, and combos here to optimize for your system's performance and resolution.

---

## ⚠️ Disclaimer & Safety

*   **PyAutoGUI Failsafe**: If the mouse goes out of control, push it to the absolute **top-left corner** of your screen (`0,0`) to trigger the failsafe and stop the script.
*   This software is intended for educational purposes and personal benchmarking. Use responsibly.

---

## 🚧 Current Status & Future Improvements

> [!NOTE]
> **Active Development / Known Limitations:**
> * **Accuracy & Targeting**: The bot currently requires further calibration; slice accuracy on flying fruits is not yet optimal.
> * **Auto-Restart & UI Control**: Menu navigation and the automated "Play Again" cycle are currently inconsistent and may require manual clicks to restart.
> * **Next Steps**: Tuning the Bezier curve speed/latency compensation and refining the template matching for "Game Over" and "Restart" buttons.