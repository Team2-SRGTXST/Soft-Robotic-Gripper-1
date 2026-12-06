import cv2
import numpy as np
from pathlib import Path

# Calibration image folder
folder = Path.home() / "calibration2"

# ChArUco board specifications
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

board = cv2.aruco.CharucoBoard(
    (8, 12),
    0.020,   # Square size: 20 mm
    0.009,   # Marker size: 14 mm (provisional)
    dictionary
)

detector = cv2.aruco.CharucoDetector(board)

object_points = []
image_points = []
image_size = None

print("\nProcessing calibration images...\n")

for path in sorted(folder.glob("*.jpg")):
    image = cv2.imread(str(path))

    if image is None:
        print(f"Skipped: {path.name}")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    size = (gray.shape[1], gray.shape[0])

    if image_size is None:
        image_size = size
    elif size != image_size:
        print(f"Skipped (different resolution): {path.name}")
        continue

    corners, ids, _, _ = detector.detectBoard(gray)

    if ids is None or len(ids) < 6:
        print(f"Skipped (insufficient corners): {path.name}")
        continue

    obj, img = board.matchImagePoints(corners, ids)

    object_points.append(
        np.asarray(obj, dtype=np.float32).reshape(-1, 3)
    )
    image_points.append(
        np.asarray(img, dtype=np.float32).reshape(-1, 2)
    )

    print(f"{path.name}: {len(ids)} corners")

if len(object_points) < 3:
    raise RuntimeError("Not enough usable calibration images.")

print("\nCalculating camera calibration...")

rms, camera_matrix, distortion, rvecs, tvecs = (
    cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None
    )
)

# Calculate individual image reprojection errors
print("\nIndividual image reprojection errors:")

errors = []

for i, (obj, img) in enumerate(
    zip(object_points, image_points)
):
    projected, _ = cv2.projectPoints(
        obj,
        rvecs[i],
        tvecs[i],
        camera_matrix,
        distortion
    )

    projected = projected.reshape(-1, 2)

    error = np.sqrt(
        np.mean(
            np.sum((img - projected) ** 2, axis=1)
        )
    )

    errors.append(error)
    print(f"Image {i + 1:02d}: {error:.4f} pixels")

# Save results
output = Path.home() / "camera_calibration.npz"

np.savez(
    output,
    camera_matrix=camera_matrix,
    distortion_coefficients=distortion,
    image_width=image_size[0],
    image_height=image_size[1],
    rms_error=rms,
    per_image_errors=np.array(errors)
)

print("\n========== CALIBRATION RESULTS ==========")
print(f"Images used: {len(object_points)}")
print(f"Image resolution: {image_size}")
print(f"RMS reprojection error: {rms:.4f} pixels")

print("\nCamera matrix:")
print(camera_matrix)

print("\nDistortion coefficients:")
print(distortion)

print(f"\nCalibration saved to: {output}")
print("=========================================")
