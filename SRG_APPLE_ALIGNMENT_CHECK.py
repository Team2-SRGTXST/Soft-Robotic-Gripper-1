#!/usr/bin/env python3
"""
SRG Apple Second-Image Alignment Check

- Uses the existing second camera image.
- Detects APPLES ONLY.
- Uses a 20% confidence threshold.
- Draws the apple center and image-center crosshair.
- Does not command the robot or pump.
"""

from pathlib import Path
import math
import cv2
from ultralytics import YOLO

HOME = Path.home()

IMAGE_PATH = HOME / "apple_second_image.jpg"
MODEL_PATH = HOME / "Desktop/peach_apple_detector_v10_best.pt"

OUTPUT_PATH = HOME / "apple_alignment_check.jpg"

CONFIDENCE = 0.20

if not IMAGE_PATH.exists():
    raise SystemExit(
        f"Image not found: {IMAGE_PATH}"
    )

if not MODEL_PATH.exists():
    raise SystemExit(
        f"YOLO model not found: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

results = model.predict(
    source=str(IMAGE_PATH),
    conf=CONFIDENCE,
    imgsz=1280,
    verbose=False,
)

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise SystemExit("Could not load image.")

height, width = image.shape[:2]

reference_x = width / 2
reference_y = height / 2

apples = []

for box in results[0].boxes:

    class_id = int(box.cls.item())

    class_name = str(
        model.names[class_id]
    ).lower()

    if class_name != "apple":
        continue

    confidence = float(box.conf.item())

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    apples.append({
        "confidence": confidence,
        "center_x": center_x,
        "center_y": center_y,
        "box": (x1, y1, x2, y2),
    })

if not apples:
    raise SystemExit(
        "No apple detected at 20% confidence. "
        "No robot movement."
    )

# Choose the highest-confidence APPLE only.
apple = max(
    apples,
    key=lambda item: item["confidence"]
)

cx = apple["center_x"]
cy = apple["center_y"]

dx = cx - reference_x
dy = cy - reference_y

pixel_distance = math.hypot(dx, dy)

x1, y1, x2, y2 = apple["box"]

# Apple bounding box: blue.
cv2.rectangle(
    image,
    (round(x1), round(y1)),
    (round(x2), round(y2)),
    (255, 0, 0),
    3,
)

# Camera image-center crosshair: green.
cv2.drawMarker(
    image,
    (round(reference_x), round(reference_y)),
    (0, 255, 0),
    cv2.MARKER_CROSS,
    65,
    4,
)

# Detected apple center: red.
cv2.circle(
    image,
    (round(cx), round(cy)),
    12,
    (0, 0, 255),
    -1,
)

# Offset line: yellow.
cv2.line(
    image,
    (round(reference_x), round(reference_y)),
    (round(cx), round(cy)),
    (0, 255, 255),
    3,
)

# Detection label.
cv2.putText(
    image,
    f"APPLE {apple['confidence']:.1%}",
    (round(x1), max(40, round(y1) - 15)),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.1,
    (255, 0, 0),
    3,
)

# Reference and offset information.
cv2.putText(
    image,
    f"Offset X: {dx:+.1f} px",
    (35, height - 105),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 0, 0),
    4,
)
cv2.putText(
    image,
    f"Offset X: {dx:+.1f} px",
    (35, height - 105),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (255, 255, 255),
    2,
)

cv2.putText(
    image,
    f"Offset Y: {dy:+.1f} px",
    (35, height - 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 0, 0),
    4,
)
cv2.putText(
    image,
    f"Offset Y: {dy:+.1f} px",
    (35, height - 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (255, 255, 255),
    2,
)

cv2.imwrite(
    str(OUTPUT_PATH),
    image,
)

print("\n=== APPLE SECOND-IMAGE ALIGNMENT ===")
print(f"Apple confidence: {apple['confidence']:.3f}")
print(f"Apple center: ({cx:.1f}, {cy:.1f})")
print(
    f"Image center: "
    f"({reference_x:.1f}, {reference_y:.1f})"
)
print(f"Horizontal offset: {dx:+.1f} pixels")
print(f"Vertical offset: {dy:+.1f} pixels")
print(f"Total offset: {pixel_distance:.1f} pixels")
print(f"Annotated image: {OUTPUT_PATH}")
print("\nPeach detections ignored.")
print("NO ROBOT MOVEMENT OR PUMP ACTIVATION.")
