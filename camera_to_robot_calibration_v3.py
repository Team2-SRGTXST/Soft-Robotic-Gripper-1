import numpy as np
import csv
import os

# ==========================================
# SRG CAMERA-TO-UR7e CALIBRATION V3
# ==========================================

HOME = os.path.expanduser("~")

V2_PATH = os.path.join(
    HOME, "camera_to_robot_affine_v2.npz"
)

V3_PATH = os.path.join(
    HOME, "camera_to_robot_affine_v3_candidate.npz"
)

CSV_PATH = os.path.join(
    HOME, "calibration_v3_comparison.csv"
)

# ==========================================
# ALL 12 REFERENCE POINTS (mm)
# ==========================================
# Format:
# Point, Camera X, Camera Y, Robot X, Robot Y

points = np.array([
    [1,   89.85, 193.41, -205.65, 610.00],
    [2,  189.19, -14.28, -284.66, 424.20],
    [3,  223.83, 282.19, -314.97, 699.17],
    [4,  -26.75, 269.67,  -94.36, 696.94],
    [5,   19.59,  10.83, -132.29, 438.90],

    # Independent validation points
    [6,  173.75,  99.36, -275.47, 522.00],
    [7,   56.38, 188.16, -172.08, 612.12],

    # New calibration points
    [8,  217.32, 282.15, -303.20, 697.27],
    [9,  -33.02, 281.54,  -73.35, 702.30],
    [10, -44.64, -25.29,  -81.67, 412.40],
    [11, 222.83, -49.13, -322.50, 381.50],
    [12, 236.96, 104.26, -334.08, 529.58]
], dtype=float)

# ==========================================
# DEFINE FIT AND VALIDATION SETS
# ==========================================

fit_ids = [1, 2, 3, 4, 5, 8, 9, 10, 11, 12]
validation_ids = [6, 7]

fit = np.array([
    row for row in points if int(row[0]) in fit_ids
])

validation = np.array([
    row for row in points
    if int(row[0]) in validation_ids
])

camera_fit = fit[:, 1:3]
robot_fit = fit[:, 3:5]

# ==========================================
# FIT AFFINE TRANSFORMATION
# ==========================================

A = np.column_stack((
    camera_fit,
    np.ones(len(camera_fit))
))

coefficients_v3, _, _, _ = np.linalg.lstsq(
    A,
    robot_fit,
    rcond=None
)

# ==========================================
# LOAD EXISTING V2
# ==========================================

if not os.path.exists(V2_PATH):
    raise FileNotFoundError(
        "V2 calibration file missing: " + V2_PATH
    )

with np.load(V2_PATH) as data:
    coefficients_v2 = data["coefficients"].copy()

# ==========================================
# PREDICTION AND ERROR FUNCTIONS
# ==========================================

def predict(camera_points, coefficients):
    A = np.column_stack((
        camera_points,
        np.ones(len(camera_points))
    ))
    return A @ coefficients


def calculate_metrics(actual, predicted):
    differences = actual - predicted

    errors = np.linalg.norm(
        differences, axis=1
    )

    return {
        "mean": np.mean(errors),
        "rms": np.sqrt(np.mean(errors ** 2)),
        "maximum": np.max(errors),
        "errors": errors
    }


def print_metrics(name, actual, predicted):
    result = calculate_metrics(actual, predicted)

    print("\n" + name)
    print("-" * 45)
    print(f"Mean error:    {result['mean']:.3f} mm")
    print(f"RMS error:     {result['rms']:.3f} mm")
    print(f"Maximum error: {result['maximum']:.3f} mm")

    return result


# ==========================================
# COMPARE V2 AND V3
# ==========================================

print("\n======================================")
print(" SRG CALIBRATION V2 vs V3")
print("======================================")

for name, dataset in [
    ("CALIBRATION POINTS", fit),
    ("INDEPENDENT VALIDATION", validation)
]:

    camera = dataset[:, 1:3]
    actual = dataset[:, 3:5]

    pred_v2 = predict(camera, coefficients_v2)
    pred_v3 = predict(camera, coefficients_v3)

    print("\n======================================")
    print(name)
    print("======================================")

    print_metrics("V2 RESULTS", actual, pred_v2)
    print_metrics("V3 RESULTS", actual, pred_v3)

# ==========================================
# DISPLAY INDIVIDUAL POINT ERRORS
# ==========================================

print("\n======================================")
print(" INDIVIDUAL POINT COMPARISON")
print("======================================")

all_camera = points[:, 1:3]
all_robot = points[:, 3:5]

pred_v2_all = predict(
    all_camera, coefficients_v2
)

pred_v3_all = predict(
    all_camera, coefficients_v3
)

errors_v2 = np.linalg.norm(
    all_robot - pred_v2_all, axis=1
)

errors_v3 = np.linalg.norm(
    all_robot - pred_v3_all, axis=1
)

for i, row in enumerate(points):

    point_id = int(row[0])

    role = (
        "VALIDATION"
        if point_id in validation_ids
        else "CALIBRATION"
    )

    print(
        f"P{point_id:02d} [{role}] | "
        f"V2: {errors_v2[i]:.2f} mm | "
        f"V3: {errors_v3[i]:.2f} mm"
    )

# ==========================================
# SAVE V3 CANDIDATE
# ==========================================

v3_fit_predictions = predict(
    camera_fit, coefficients_v3
)

v3_residuals = robot_fit - v3_fit_predictions

v3_errors = np.linalg.norm(
    v3_residuals, axis=1
)

np.savez_compressed(
    V3_PATH,

    coefficients=coefficients_v3,

    camera_points=camera_fit,
    robot_points=robot_fit,

    residuals=v3_residuals,
    point_errors=v3_errors,

    rmse=np.sqrt(np.mean(v3_errors ** 2)),

    fit_point_ids=np.array(fit_ids),
    validation_point_ids=np.array(validation_ids)
)

# ==========================================
# SAVE COMPARISON CSV
# ==========================================

with open(CSV_PATH, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Point",
        "Role",
        "Camera_X",
        "Camera_Y",
        "Actual_Robot_X",
        "Actual_Robot_Y",
        "V2_Predicted_X",
        "V2_Predicted_Y",
        "V2_Error",
        "V3_Predicted_X",
        "V3_Predicted_Y",
        "V3_Error"
    ])

    for i, row in enumerate(points):

        point_id = int(row[0])

        role = (
            "Independent validation"
            if point_id in validation_ids
            else "Calibration"
        )

        writer.writerow([
            point_id,
            role,
            *row[1:],
            *pred_v2_all[i],
            errors_v2[i],
            *pred_v3_all[i],
            errors_v3[i]
        ])

# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n======================================")
print(" V3 COEFFICIENTS")
print("======================================")

print(coefficients_v3)

print("\nV3 candidate saved:")
print(V3_PATH)

print("\nComparison CSV saved:")
print(CSV_PATH)

print("\nOriginal V2 remains unchanged.")

print("\nNO ROBOT MOVEMENT COMMANDED.")
