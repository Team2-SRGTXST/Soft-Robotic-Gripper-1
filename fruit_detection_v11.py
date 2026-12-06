
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import subprocess
import csv
import cv2

# ==========================================
# 1. GENERAL SETTINGS
# ==========================================

HOME = Path.home()

MODEL_PATH = HOME / "Downloads/peach_apple_detector_v10_best.pt"
OUTPUT_DIR = HOME / "peach_results"

CONFIDENCE = 0.70

IMAGE_WIDTH = 2304
IMAGE_HEIGHT = 1296

OUTPUT_DIR.mkdir(exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

photo = OUTPUT_DIR / f"photo_{timestamp}.jpg"
result_path = OUTPUT_DIR / f"result_{timestamp}.jpg"
csv_path = OUTPUT_DIR / f"coordinates_{timestamp}.csv"


# ==========================================
# 2. CAMERA CALIBRATION SETTINGS
# ==========================================

# Fill these in after calibration.
# None means the value has not been measured.

CAMERA_HEIGHT_MM = None

WORKSPACE_WIDTH_MM = None
WORKSPACE_LENGTH_MM = None

# Camera offset relative to gripping center.
# These are assumed zero until measured.
CAMERA_OFFSET_X_MM = 0.0
CAMERA_OFFSET_Y_MM = 0.0

# Calibration scale for a fixed target plane.
# Do not estimate from image resolution alone.
MM_PER_PIXEL_X = None
MM_PER_PIXEL_Y = None

# Calibrated X/Y values will represent offsets
# on the calibration plane, not robot coordinates.


# ==========================================
# 3. CHECK YOLO MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


# ==========================================
# 4. TAKE CAMERA PICTURE
# ==========================================

print("Taking picture...")

subprocess.run([
    "rpicam-still",
    "-n",
    "-o", str(photo),
    "--width", str(IMAGE_WIDTH),
    "--height", str(IMAGE_HEIGHT)
], check=True)


# ==========================================
# 5. LOAD IMAGE AND YOLO MODEL
# ==========================================

print("Running YOLO V11...")

model = YOLO(str(MODEL_PATH))

image = cv2.imread(str(photo))

if image is None:
    raise RuntimeError(
        "Could not open camera picture."
    )

image_height, image_width = image.shape[:2]

# Camera image center
camera_center_x = image_width / 2.0
camera_center_y = image_height / 2.0

results = model.predict(
    source=image,
    conf=CONFIDENCE,
    imgsz=640,
    device="cpu",
    verbose=False
)


# ==========================================
# 6. INITIALIZE DETECTION VARIABLES
# ==========================================

peaches = 0
apples = 0

detections = []

calibrated = (
    MM_PER_PIXEL_X is not None
    and MM_PER_PIXEL_Y is not None
    and MM_PER_PIXEL_X > 0
    and MM_PER_PIXEL_Y > 0
)

# Draw camera center
cv2.drawMarker(
    image,
    (round(camera_center_x), round(camera_center_y)),
    (0, 255, 255),
    cv2.MARKER_CROSS,
    35,
    3
)


# ==========================================
# 7. PROCESS YOLO DETECTIONS
# ==========================================

for box in results[0].boxes:

    cls = int(box.cls[0])
    confidence = float(box.conf[0])

    x1, y1, x2, y2 = map(
        int, box.xyxy[0].tolist()
    )

    if cls == 0:
        label = "PEACH"
        color = (0, 255, 0)
        peaches += 1

    elif cls == 1:
        label = "APPLE"
        color = (255, 0, 0)
        apples += 1

    else:
        continue

    # --------------------------------------
    # Bounding box dimensions (pixels)
    # --------------------------------------

    width_px = x2 - x1
    height_px = y2 - y1

    # Fruit center (pixels)
    center_x_px = (x1 + x2) / 2.0
    center_y_px = (y1 + y2) / 2.0

    # Offset from camera center (pixels)
    offset_x_px = center_x_px - camera_center_x
    offset_y_px = center_y_px - camera_center_y

    # --------------------------------------
    # Convert to millimeters if calibrated
    # --------------------------------------

    if calibrated:

        offset_x_mm = (
            offset_x_px * MM_PER_PIXEL_X
            - CAMERA_OFFSET_X_MM
        )

        offset_y_mm = (
            offset_y_px * MM_PER_PIXEL_Y
            - CAMERA_OFFSET_Y_MM
        )

        width_mm = width_px * MM_PER_PIXEL_X
        height_mm = height_px * MM_PER_PIXEL_Y

    else:
        offset_x_mm = None
        offset_y_mm = None
        width_mm = None
        height_mm = None

    # --------------------------------------
    # Store detection results
    # --------------------------------------

    detection = {
        "fruit": label,
        "confidence": confidence,
        "center_x_px": center_x_px,
        "center_y_px": center_y_px,
        "offset_x_px": offset_x_px,
        "offset_y_px": offset_y_px,
        "width_px": width_px,
        "height_px": height_px,
        "offset_x_mm": offset_x_mm,
        "offset_y_mm": offset_y_mm,
        "width_mm": width_mm,
        "height_mm": height_mm
    }

    detections.append(detection)

    # --------------------------------------
    # Draw bounding box
    # --------------------------------------

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        5
    )

    # Draw fruit center
    cv2.circle(
        image,
        (
            round(center_x_px),
            round(center_y_px)
        ),
        9,
        (0, 0, 255),
        -1
    )

    # Draw line from camera center to fruit
    cv2.line(
        image,
        (
            round(camera_center_x),
            round(camera_center_y)
        ),
        (
            round(center_x_px),
            round(center_y_px)
        ),
        (0, 255, 255),
        2
    )

    # Label fruit
    cv2.putText(
        image,
        f"{label}: {confidence:.2f}",
        (x1, max(35, y1 - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        color,
        3
    )

    # Label coordinates
    coordinate_text = (
        f"X:{center_x_px:.0f} "
        f"Y:{center_y_px:.0f} px"
    )

    cv2.putText(
        image,
        coordinate_text,
        (x1, min(image_height - 15, y2 + 40)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2
    )

    # --------------------------------------
    # Print individual fruit information
    # --------------------------------------

    print("\n------------------------------")
    print(f"FRUIT: {label}")
    print(f"Confidence: {confidence:.3f}")

    print(
        f"Center (px): "
        f"X={center_x_px:.1f}, "
        f"Y={center_y_px:.1f}"
    )

    print(
        f"Offset (px): "
        f"X={offset_x_px:+.1f}, "
        f"Y={offset_y_px:+.1f}"
    )

    print(
        f"Bounding box (px): "
        f"{width_px} x {height_px}"
    )

    if calibrated:
        print(
            f"Plane offset (mm): "
            f"X={offset_x_mm:+.2f}, "
            f"Y={offset_y_mm:+.2f}"
        )

        print(
            f"Projected size (mm): "
            f"{width_mm:.2f} x {height_mm:.2f}"
        )
    else:
        print(
            "Millimeter measurements: "
            "NOT CALIBRATED"
        )


# ==========================================
# 8. SAVE COORDINATES TO CSV
# ==========================================

fieldnames = [
    "fruit",
    "confidence",
    "center_x_px",
    "center_y_px",
    "offset_x_px",
    "offset_y_px",
    "width_px",
    "height_px",
    "offset_x_mm",
    "offset_y_mm",
    "width_mm",
    "height_mm"
]

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(detections)


# ==========================================
# 9. SAVE RESULT IMAGE
# ==========================================

if not cv2.imwrite(str(result_path), image):
    raise RuntimeError(
        "Could not save result image."
    )


# ==========================================
# 10. PRINT FINAL SUMMARY
# ==========================================

print("\n==============================")
print("YOLO V11 RESULTS")
print("==============================")

print("Peaches detected:", peaches)
print("Apples detected:", apples)

print(
    "Decision:",
    "PEACH DETECTED"
    if peaches else "NO PEACH"
)

print(
    "Calibration:",
    "ENABLED" if calibrated
    else "NOT CALIBRATED"
)

print("Camera height (mm):", CAMERA_HEIGHT_MM)
print("Image size:", image_width, "x", image_height)

print("Saved image:", result_path)
print("Saved coordinates:", csv_path)


# ==========================================
# 11. OPEN RESULT IMAGE
# ==========================================

subprocess.Popen([
    "xdg-open",
    str(result_path)
])

