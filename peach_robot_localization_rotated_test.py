import cv2
import numpy as np
import os
from ultralytics import YOLO

# ==========================================
# FILES
# ==========================================

MODEL_PATH = os.path.expanduser(
    "~/Desktop/peach_apple_detector_v10_best.pt"
)

IMAGE_PATH = os.path.expanduser(
    "~/peach_no_board.jpg"
)

CAMERA_CAL = os.path.expanduser(
    "~/workspace_calibration.npz"
)

ROBOT_CAL = os.path.expanduser(
    "~/camera_to_robot_affine_ROTATED_7POINT_TEST_ONLY.npz"
)

OUTPUT_PATH = os.path.expanduser(
    "~/peach_robot_coordinates.jpg"
)

# ==========================================
# LOAD MODEL AND IMAGE
# ==========================================

model = YOLO(MODEL_PATH)
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise RuntimeError("Cannot load camera image")

height, width = image.shape[:2]

# ==========================================
# LOAD CAMERA CALIBRATION
# ==========================================

with np.load(CAMERA_CAL) as data:
    K = data["camera_matrix"]
    dist = data["distortion_coefficients"]
    H_inv = data["inverse_homography"]

    cal_width = int(data["image_width"])
    cal_height = int(data["image_height"])

if (width, height) != (cal_width, cal_height):
    raise RuntimeError(
        f"Image resolution mismatch: {width}x{height}; "
        f"calibration requires {cal_width}x{cal_height}"
    )

# ==========================================
# LOAD ROBOT CALIBRATION
# ==========================================

with np.load(ROBOT_CAL) as data:
    coefficients = data["coefficients"]

# ==========================================
# RUN YOLO
# ==========================================

result = model.predict(
    image,
    imgsz=1280,
    conf=0.70,
    verbose=False
)[0]

peaches = [
    b for b in result.boxes
    if model.names[int(b.cls[0])] == "peach"
]

if not peaches:
    raise RuntimeError("No peach detected")

box = max(peaches, key=lambda b: float(b.conf[0]))

x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
confidence = float(box.conf[0])

# ==========================================
# PEACH PIXEL CENTER
# ==========================================

cx = float((x1 + x2) / 2)
cy = float((y1 + y2) / 2)

# ==========================================
# UNDISTORT CENTER
# ==========================================

point = np.array([[[cx, cy]]], dtype=np.float32)

corrected = cv2.undistortPoints(
    point, K, dist, P=K
)

px, py = corrected[0, 0]

# ==========================================
# CAMERA TO WORKSPACE
# ==========================================

projected = H_inv @ np.array([px, py, 1.0])

if abs(projected[2]) < 1e-10:
    raise RuntimeError("Invalid workspace projection")

workspace_x = projected[0] / projected[2] * 1000
workspace_y = projected[1] / projected[2] * 1000

# ==========================================
# WORKSPACE TO ROBOT BASE
# ==========================================

camera_vector = np.array([
    workspace_x,
    workspace_y,
    1.0
])

robot_position = camera_vector @ coefficients

robot_x = float(robot_position[0])
robot_y = float(robot_position[1])

# ==========================================
# WORKSPACE BOUNDARY REJECTION
# ==========================================

WORKSPACE_POLYGON = np.array([
    [-397.95, 731.69],  # A
    [-43.27,  731.69],  # B
    [-17.64,  341.68],  # C
    [-372.32, 341.68]   # D (estimated)
], dtype=np.float32)

target_point = (robot_x, robot_y)

inside_workspace = cv2.pointPolygonTest(
    WORKSPACE_POLYGON,
    target_point,
    False
) >= 0

print(f"CAMERA WORKSPACE: X={workspace_x:.2f}, Y={workspace_y:.2f} mm")
print("\\nWORKSPACE BOUNDARY CHECK")

if not inside_workspace:
    print("REJECTED: Peach center is outside permitted workspace.")
    print(f"Robot X: {robot_x:.2f} mm")
    print(f"Robot Y: {robot_y:.2f} mm")
    print("NO VALID ROBOT TARGET GENERATED.")
    raise SystemExit(1)

print("ACCEPTED: Peach center is inside permitted workspace.")


# ==========================================
# ANNOTATE IMAGE
# ==========================================

annotated = image.copy()

cv2.rectangle(
    annotated,
    (int(x1), int(y1)),
    (int(x2), int(y2)),
    (255, 0, 0), 3
)

cv2.circle(
    annotated,
    (int(cx), int(cy)),
    9, (0, 0, 255), -1
)

cv2.drawMarker(
    annotated,
    (int(cx), int(cy)),
    (0, 255, 255),
    cv2.MARKER_CROSS, 35, 3
)

# Display coordinates
lines = [
    f"Peach confidence: {confidence:.3f}",
    f"Workspace X: {workspace_x:.2f} mm",
    f"Workspace Y: {workspace_y:.2f} mm",
    f"Robot Base X: {robot_x:.2f} mm",
    f"Robot Base Y: {robot_y:.2f} mm",
    "Z: MANUAL INPUT",
    "MOVEMENT DISABLED"
]

for i, line in enumerate(lines):
    cv2.putText(
        annotated,
        line,
        (30, 45 + i * 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

cv2.imwrite(OUTPUT_PATH, annotated)

# ==========================================
# PRINT RESULTS
# ==========================================

print("\n======================================")
print(" PEACH TO UR7e LOCALIZATION")
print("======================================")

print(f"Detection confidence: {confidence:.4f}")

print("\nWORKSPACE COORDINATES")
print(f"X: {workspace_x:.2f} mm")
print(f"Y: {workspace_y:.2f} mm")

print("\nPREDICTED UR7e BASE COORDINATES")
print(f"X: {robot_x:.2f} mm")
print(f"Y: {robot_y:.2f} mm")

print("\nZ: MANUAL INPUT")

print("\nAnnotated image:")
print(OUTPUT_PATH)

print("\nNO ROBOT MOVEMENT COMMANDED.")
