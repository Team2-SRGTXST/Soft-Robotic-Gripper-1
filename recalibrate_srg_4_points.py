import numpy as np
from pathlib import Path

points = np.array([
    [104.62, 302.36, -204.11, 415.89],
    [-43.67, 127.39, -132.61, 499.19],
    [-121.21, -16.95, -255.17, 393.42],
    [28.38, 132.93, -136.68, 570.13],
], dtype=float)

camera = points[:, :2]
robot = points[:, 2:]

A = np.column_stack([camera, np.ones(len(camera))])
coefficients, _, _, _ = np.linalg.lstsq(A, robot, rcond=None)

predicted = A @ coefficients
errors = np.linalg.norm(predicted - robot, axis=1)
rmse = np.sqrt(np.mean(errors**2))

output = Path.home() / "camera_to_robot_affine_NEW_4POINT_TEST_ONLY.npz"

np.savez_compressed(
    output,
    coefficients=coefficients,
    camera_points=camera,
    robot_points=robot,
    point_errors=errors,
    rmse=rmse,
    calibration_version=np.array("NEW_4POINT_TEST_ONLY"),
)

print("New calibration saved:", output)
print("Coefficients:\n", coefficients)
print("RMSE:", round(rmse, 2), "mm")
