from pathlib import Path
from datetime import datetime
import subprocess
import cv2
import numpy as np
from ultralytics import YOLO

# ==========================================================
# SETTINGS
# ==========================================================

HOME = Path.home()

MODEL_PATH = HOME / "Desktop/peach_apple_detector_v10_best.pt"
CAMERA_CALIBRATION = HOME / "camera_calibration.npz"
AFFINE_CALIBRATION = HOME / "camera_to_robot_affine_final.npz"

OUTPUT_DIR = HOME / "peach_localization_results"
OUTPUT_DIR.mkdir(exist_ok=True)

CONFIDENCE = 0.70

IMAGE_WIDTH = 2304
IMAGE_HEIGHT = 1296

# Previously established pickup boundary (UR7e Base, mm)
PICKUP_BOUNDARY = np.array([
    [-403.26, 751.69],
    [-27.81, 763.99],
    [-27.80, 321.69],
    [-403.27, 319.00]
], dtype=np.float32)

# Previously discussed Z reference (mm)
ROBOT_Z = 178.71

# ==========================================================
# CHECK FILES
# ==========================================================

for file in [MODEL_PATH, CAMERA_CALIBRATION, AFFINE_CALIBRATION]:
    if not file.exists():
        raise FileNotFoundError(f"Required file not found: {file}")

# ==========================================================
# TAKE PICTURE
# ==========================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

photo_path = OUTPUT_DIR / f"peach_{timestamp}.jpg"
result_path = OUTPUT_DIR / f"localized_{timestamp}.jpg"

print("\nTaking picture...")

subprocess.run([
    "rpicam-still",
    "-n",
    "-o", str(photo_path),
    "--width", str(IMAGE_WIDTH),
    "--height", str(IMAGE_HEIGHT)
], check=True)

image = cv2.imread(str(photo_path))

if image is None:
    raise RuntimeError("Could not load camera image.")

# ==========================================================
# LOAD CAMERA CALIBRATION
# ==========================================================

cal = np.load(CAMERA_CALIBRATION)

K = cal["camera_matrix"].copy()
dist = cal["distortion_coefficients"]

height, width = image.shape[:2]

if width != int(cal["image_width"]) or height != int(cal["image_height"]):
    raise RuntimeError("Image resolution does not match camera calibration.")

# ==========================================================
# DETECT CHARUCO BOARD
# ==========================================================

print("Detecting ChArUco board...")

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

board = cv2.aruco.CharucoBoard(
    (8, 12), 0.020, 0.009, dictionary
)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

detector = cv2.aruco.CharucoDetector(board)

corners, ids, _, _ = detector.detectBoard(gray)

if ids is None or len(ids) < 4:
    raise RuntimeError(
        "ChArUco board not detected. Make sure it is visible."
    )

obj_points, img_points = board.matchImagePoints(corners, ids)

ok, rvec, tvec = cv2.solvePnP(
    obj_points, img_points, K, dist
)

if not ok:
    raise RuntimeError("Could not calculate ChArUco board pose.")

R, _ = cv2.Rodrigues(rvec)

# ==========================================================
# LOAD YOLO
# ==========================================================

print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

results = model.predict(
    source=image,
    conf=CONFIDENCE,
    imgsz=640,
    device="cpu",
    verbose=False
)

# ==========================================================
# FIND PEACH
# ==========================================================

peach_detections = []

for box in results[0].boxes:

    cls = int(box.cls[0])
    confidence = float(box.conf[0])

    x1, y1, x2, y2 = map(
        int, box.xyxy[0].tolist()
    )

    if cls == 0:
        peach_detections.append(
            (confidence, x1, y1, x2, y2)
        )

if not peach_detections:
    print("\nNO PEACH DETECTED")
    cv2.putText(
        image, "NO PEACH DETECTED",
        (50, 80), cv2.FONT_HERSHEY_SIMPLEX,
        2, (0, 0, 255), 4
    )

    cv2.imwrite(str(result_path), image)
    subprocess.Popen(["xdg-open", str(result_path)])
    raise SystemExit

# Use highest-confidence peach for this initial test
peach_detections.sort(reverse=True)
confidence, x1, y1, x2, y2 = peach_detections[0]

# Bounding-box bottom center approximates the peach's
# contact location on the board plane.
pixel_x = (x1 + x2) / 2.0
pixel_y = float(y2)

# ==========================================================
# PROJECT CAMERA RAY ONTO CHARUCO BOARD PLANE
# ==========================================================

pixel = np.array(
    [[[pixel_x, pixel_y]]],
    dtype=np.float64
)

undistorted = cv2.undistortPoints(
    pixel, K, dist
)[0, 0]

ray = np.array([
    undistorted[0],
    undistorted[1],
    1.0
])

ray_board = R.T @ ray
origin = -R.T @ tvec.reshape(3)

if abs(ray_board[2]) < 1e-9:
    raise RuntimeError("Camera ray is parallel to board plane.")

scale = -origin[2] / ray_board[2]

if scale <= 0:
    raise RuntimeError("Invalid camera ray intersection.")

board_point = origin + scale * ray_board

board_x = float(board_point[0] * 1000)
board_y = float(board_point[1] * 1000)

# ==========================================================
# APPLY FINAL 17-POINT AFFINE CALIBRATION
# ==========================================================

affine = np.load(AFFINE_CALIBRATION)

coefficients = affine["coefficients"]

camera_workspace_point = np.array([
    board_x,
    board_y,
    1.0
])

robot_xy = camera_workspace_point @ coefficients

robot_x = float(robot_xy[0])
robot_y = float(robot_xy[1])

# ==========================================================
# CHECK PICKUP BOUNDARY
# ==========================================================

robot_point = (
    (robot_x, robot_y)
)

inside = cv2.pointPolygonTest(
    PICKUP_BOUNDARY,
    robot_point,
    False
) >= 0

# ==========================================================
# DRAW RESULTS
# ==========================================================

# Draw peach bounding box
cv2.rectangle(
    image, (x1, y1), (x2, y2),
    (0, 255, 0), 5
)

# Draw localization point
cv2.circle(
    image,
    (int(pixel_x), int(pixel_y)),
    12, (0, 0, 255), -1
)

# Draw label
cv2.putText(
    image,
    f"PEACH {confidence:.2f}",
    (x1, max(40, y1 - 15)),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.3, (0, 255, 0), 3
)

status = (
    "INSIDE PICKUP ZONE"
    if inside else
    "OUTSIDE PICKUP ZONE"
)

color = (0, 255, 0) if inside else (0, 0, 255)

cv2.putText(
    image,
    status,
    (40, 80),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.5, color, 4
)

# ==========================================================
# PRINT RESULTS
# ==========================================================

print("\n========================================")
print("       PEACH LOCALIZATION RESULTS")
print("========================================")

print(f"YOLO confidence: {confidence:.3f}")

print("\nImage coordinates:")
print(f"Pixel X: {pixel_x:.2f}")
print(f"Pixel Y: {pixel_y:.2f}")

print("\nChArUco board coordinates:")
print(f"Board X: {board_x:.2f} mm")
print(f"Board Y: {board_y:.2f} mm")

print("\nPROVISIONAL robot coordinates:")
print(f"Robot X: {robot_x:.2f} mm")
print(f"Robot Y: {robot_y:.2f} mm")
print(f"Robot Z reference: {ROBOT_Z:.2f} mm")

print("\nPickup boundary:")
print("INSIDE" if inside else "OUTSIDE")

print("\nLocalization status:")
print("PROVISIONAL - coordinate frames require verification.")

print("\nImage saved:", result_path)
print("========================================")

# ==========================================================
# SAVE AND OPEN ANNOTATED IMAGE
# ==========================================================

if not cv2.imwrite(str(result_path), image):
    raise RuntimeError("Could not save result image.")

subprocess.Popen(["xdg-open", str(result_path)])

print("\nAnnotated picture opened.")
PY

python3 /home/fbazant/peach_localization_test.py
