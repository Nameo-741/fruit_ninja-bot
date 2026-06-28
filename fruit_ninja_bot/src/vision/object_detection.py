import cv2
import numpy as np
from src.utils.config import (
    LOWER_FREEZE, UPPER_FREEZE,
    LOWER_FRENZY, UPPER_FRENZY,
    LOWER_DOUBLE, UPPER_DOUBLE,
    MIN_BANANA_AREA
)


def _banana_like_contour(contour):
    """Return True for elongated, reasonably filled contours that look banana-sized."""
    area = cv2.contourArea(contour)
    if area < MIN_BANANA_AREA:
        return False

    x, y, w, h = cv2.boundingRect(contour)
    if w < 12 or h < 12:
        return False

    aspect = max(w, h) / max(1, min(w, h))
    fill = area / float(w * h)
    return 1.25 <= aspect <= 6.5 and 0.12 <= fill <= 0.88


def _add_detection(detections, banana_type, contour, confidence):
    if not _banana_like_contour(contour):
        return

    M = cv2.moments(contour)
    if M["m00"] == 0:
        return

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    x, y, w, h = cv2.boundingRect(contour)

    candidate = {
        "type": banana_type,
        "center": (cx, cy),
        "confidence": confidence,
        "bbox": (x, y, x + w, y + h),
        "class_name": banana_type,
    }

    for existing in detections:
        ex, ey = existing["center"]
        if (cx - ex) * (cx - ex) + (cy - ey) * (cy - ey) < 45 * 45:
            if confidence > existing["confidence"]:
                existing.update(candidate)
            return

    detections.append(candidate)


def detect_special_objects(frame) -> list:
    """
    Detect special bananas using HSV color segmentation.
    Returns:
        List of dictionaries with detections:
        [{"type": "freeze_banana", "center": (cx, cy), "confidence": 0.85, "bbox": (x1, y1, x2, y2), "class_name": "freeze_banana"}]
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    detections = []
    
    # Define targets to detect (type, lower, upper). The final generic ranges catch
    # power bananas whose glow/outline shifts outside the narrower class ranges.
    targets = [
        ("freeze_banana", LOWER_FREEZE, UPPER_FREEZE, 0.90),
        ("frenzy_banana", LOWER_FRENZY, UPPER_FRENZY, 0.90),
        ("double_banana", LOWER_DOUBLE, UPPER_DOUBLE, 0.88),
        ("special_banana", np.array([75, 70, 95]), np.array([125, 255, 255]), 0.82),
        ("special_banana", np.array([125, 70, 95]), np.array([175, 255, 255]), 0.82),
        ("special_banana", np.array([10, 70, 100]), np.array([48, 255, 255]), 0.82),
    ]
    
    for banana_type, lower, upper, confidence in targets:
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            _add_detection(detections, banana_type, c, confidence)
    return detections


def find_targets(frame, lower_color, upper_color, min_area):
    """
    Find objects in the frame based on color masking and contour detection.
    
    Args:
        frame: The input BGR image frame from the capture.
        lower_color: Lower bound of the HSV color range.
        upper_color: Upper bound of the HSV color range.
        min_area: Minimum contour area to consider as a valid object.
        
    Returns:
        A list of dictionaries, each containing the center coordinates and area of a detected object.
        Format: [{"center": (cX, cY), "area": area}, ...]
    """
    # Convert frame from BGR to HSV color space
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Create a mask for the given color range
    mask = cv2.inRange(hsv_frame, lower_color, upper_color)
    
    # Optional: Apply morphological operations to reduce noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detected_objects = []
    
    # Process each contour
    for contour in contours:
        # Calculate the area of the contour
        area = cv2.contourArea(contour)
        
        # If the area is large enough, process it
        if area > min_area:
            # Calculate the center of the contour (centroid)
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                
                detected_objects.append({
                    "center": (cX, cY),
                    "area": area
                })
    
    return detected_objects


# Optional: Helper function for debugging to visualize the mask
def show_mask_debug(frame, lower_color, upper_color, window_name="Debug Mask"):
    """
    Helper function to show the mask used for detection for debugging purposes.
    """
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv_frame, lower_color, upper_color)
    cv2.imshow(window_name, mask)
