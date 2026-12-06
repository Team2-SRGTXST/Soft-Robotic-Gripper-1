import numpy as np
import os

# ==========================================
# MANUAL CAMERA-TO-ROBOT CALIBRATION
# All coordinates in millimeters
# ==========================================

camera_points = np.array([
    [89.85, 193.41],
    [189.19, -14.28],
    [223.83, 282.19],
    [-26.75, 269.67]
], dtype=float)

robot_points = np.array([
    [-205.65, 610.00],
    [-284.66, 424.20],
    [-314.97, 699.17],
    [-94.36, 696.94]
], dtype=float)

# ==========================================
# CALCULATE AFFINE TRANSFORMATION
# ==========================================

A = np.column_stack([
    camera_points,
    np.ones(len(camera_points))
])

coefficients, _, _, _ = np.linalg.lstsq(
    A, robot_points, rcond=None
)

predicted = A @ coefficients
errors = predicted - robot_points
distances = np.linalg.norm(errors, axis=1)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n======================================")
print(" CAMERA TO UR7e CALIBRATION")
print("======================================")

print("\nX Robot = a*X Camera + b*Y Camera + c")
print("Y Robot = d*X Camera + e*Y Camera + f")

print("\nTransformation coefficients:")

print(f"a = {coefficients[0,0]:.8f}")
print(f"b = {coefficients[1,0]:.8f}")
print(f"c = {coefficients[2,0]:.8f}")

print(f"d = {coefficients[0,1]:.8f}")
print(f"e = {coefficients[1,1]:.8f}")
print(f"f = {coefficients[2,1]:.8f}")

print("\n======================================")
print(" CALIBRATION POINT ERRORS")
print("======================================")

for i in range(len(camera_points)):
    print(f"\nPoint {i+1}")

    print(
        f"Predicted Robot: "
        f"X={predicted[i,0]:.2f}, "
        f"Y={predicted[i,1]:.2f}"
    )

    print(
        f"Actual Robot: "
        f"X={robot_points[i,0]:.2f}, "
        f"Y={robot_points[i,1]:.2f}"
    )

    print(f"Position error: {distances[i]:.2f} mm")

rmse = np.sqrt(np.mean(distances**2))

print("\n======================================")
print(" OVERALL CALIBRATION")
print("======================================")

print(f"Mean position error: {np.mean(distances):.2f} mm")
print(f"RMS position error: {rmse:.2f} mm")
print(f"Maximum position error: {np.max(distances):.2f} mm")

# ==========================================
# SAVE CALIBRATION
# ==========================================

output = os.path.expanduser(
    "~/camera_to_robot_affine.npz"
)

np.savez(
    output,
    coefficients=coefficients,
    camera_points=camera_points,
    robot_points=robot_points,
    residuals=errors,
    point_errors=distances,
    rmse=rmse
)

print("\nCalibration saved:")
print(output)

print("\nNO ROBOT MOVEMENT COMMANDED.")
