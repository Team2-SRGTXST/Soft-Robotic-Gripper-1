#!/usr/bin/env python3
"""
SRG_APPLE_SUPERVISED_FULL_CYCLE.py - December 2026

Apple-only variant of the user's updated automation source.
Preserves camera capture, YOLO, rotated seven-point mapping and pump methods.
Only YOLO class apple is accepted; peach detections are ignored.
Changes: nine-point-tested pickup polygon, updated unwrapped HOME wrist,
600 mm approach, 484.95 mm second-photo height, 161.81 mm pickup,
5% planning scaling, joint-space HOME-to-approach move, Cartesian vertical
moves, and stage confirmations.

DEFAULT (NO MOTION):
  python3 ~/SRG_AUTOMATIC_APPLE_UPDATED.py
  python3 ~/SRG_AUTOMATIC_APPLE_UPDATED.py --check-config

SUPERVISED INTEGRATION (NOT VALIDATED END TO END):
  python3 ~/SRG_AUTOMATIC_APPLE_UPDATED.py --execute-full

The nine manually tested robot points do NOT validate the camera calibration,
second-photo centering, or automatically chosen XY for all apple placements.
The saved drop-off motion was individually physically tested without fruit.
The second picture is captured at 484.95 mm. Automatic pixel corrections are
DISABLED because the HOME calibration cannot simply be reused at that height.
V16 adds multi-size YOLO and a two-frame, apple-class-corroborated OpenCV fallback for first-photo localization.
Pneumatic outputs are disabled unless --enable-pump is explicitly provided.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# PROJECT SETTINGS (HOST SIDE)
# ---------------------------------------------------------------------------

HOME = Path.home()

# Use the newly fine-tuned apple model by default. Keep the original
# model unchanged as a backup; do NOT silently fall back to old weights.
MODEL_CANDIDATES = [
    HOME / "srg_apple_retraining/runs/apple_finetune/weights/best.pt",
]

WORKSPACE_CAL = HOME / "workspace_calibration.npz"
ROBOT_CAL = HOME / "camera_to_robot_affine_ROTATED_7POINT_TEST_ONLY.npz"

# These match the dimensions stored in workspace_calibration.npz.
IMAGE_WIDTH = 2048
IMAGE_HEIGHT = 1152

YOLO_CONFIDENCE = 0.50  # first image at HOME
SECOND_IMAGE_YOLO_CONFIDENCE = 0.20  # second image; classification uncertain
SECOND_IMAGE_RETRY_SIZES = (640, 960, 1280)  # only retry when needed
FIRST_IMAGE_RETRY_SIZES = (480, 640, 960, 1280)
FIRST_IMAGE_WEAK_YOLO_MIN = 0.08
FIRST_IMAGE_YOLO_OPENCV_MAX_SEPARATION_PX = 85.0
TARGET_CLASS = "apple"  # Other classes (including peach) never become motion targets
YOLO_IMAGE_SIZE = 1280

OUTPUT_DIR = HOME / "srg_apple_automation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# Visual alignment settings. The camera must retain its calibrated orientation
# and height while the robot makes horizontal corrections at APPROACH_Z_MM.
ALIGN_REFERENCE_PIXEL = (IMAGE_WIDTH / 2.0, IMAGE_HEIGHT / 2.0)
ALIGN_TOLERANCE_MM = 5.0
MAX_ALIGNMENT_CORRECTIONS = 5
ALIGN_CORRECTION_GAIN = 0.75
ALIGN_MAX_STEP_MM = 15.0
MIN_SECOND_IMAGE_CONFIDENCE = 0.35  # empirical observed 0.451, stop on weaker detection
ALIGN_MIN_IMPROVEMENT_MM = 0.5

# Z values recovered from the SRG working plan. Confirm these against the
# actual robot setup and table clearance before allowing motion.
APPROACH_Z_MM = 600.00
SECOND_IMAGE_Z_MM = 484.95
PRE_PICK_Z_MM = SECOND_IMAGE_Z_MM
PICKUP_Z_MM = 161.81

# Saved automatic drop-off position in the UR7e BASE frame (millimeters).
DROPOFF_X_MM = -478.67
DROPOFF_Y_MM = 546.15
DROPOFF_Z_MM = 161.81

# Docker / ROS 2
CONTAINER_NAME = "ur_ros2"
CONTAINER_SCRIPT = "/tmp/SRG_APPLE_AUTOMATIC_NEW_YOLO_V18.py"

# Pickup polygon from the latest peach_robot_localization.py.
# Coordinates are UR7e base X/Y in millimeters.
WORKSPACE_POLYGON = [
    [-395.87, 700.00],  # A - far left
    [-41.19, 700.00],   # B - far right
    [-17.64, 341.68],   # C - near right
    [-372.32, 341.68],  # D - near left
]

# V15: 70% MoveIt velocity scaling on every planned motion.
# Keep acceleration at 10% and an explicit TCP speed ceiling of 100 mm/s.
# These are limits, NOT a promise of 70% physical robot speed. The UR safety
# configuration, MoveIt joint limits, and hardware constraints still apply.
# IMPORTANT: precision pickup / descent motions at this speed are UNVALIDATED.
MOVE_GROUP = "ur_manipulator"
FK_LINK = "tool0"
BASE_FRAME = "base"
CARTESIAN_MAX_STEP_M = 0.005
MAX_CARTESIAN_SPEED_M_S = 0.10
VELOCITY_SCALING = 0.70
ACCELERATION_SCALING = 0.10
JOINT_TRAVEL_VELOCITY_SCALING = 0.70
JOINT_TRAVEL_ACCELERATION_SCALING = 0.10

# Stage-specific loaded pickup -> drop-off transfer at Z=600 mm.
LOADED_TRANSFER_VELOCITY_SCALING = 0.70
LOADED_TRANSFER_ACCELERATION_SCALING = 0.10
LOADED_TRANSFER_MAX_CARTESIAN_SPEED_M_S = 0.10  # 100 mm/s ceiling

# Joint-space HOME based on the UR teach pendant photo (degrees).
# This is BOTH the required starting configuration and final return target.
# IMPORTANT: The photo cannot establish whether real hardware or simulation
# was selected. Confirm on real robot and check MoveIt joint-limit settings.
HOME_JOINT_DEG = {
    "shoulder_pan_joint": 123.57,    # Base
    "shoulder_lift_joint": -96.74,  # Shoulder
    "elbow_joint": -69.49,          # Elbow
    "wrist_1_joint": -72.94,        # Wrist 1
    "wrist_2_joint": 33.94,         # Wrist 2
    "wrist_3_joint": -35.49,        # Wrist 3
}
# Tighten repeatability for the fixed-pose camera calibration.
START_JOINT_TOLERANCE_DEG = 0.25
FINAL_JOINT_TOLERANCE_DEG = 0.25
# Previous live MoveIt FK at essentially the same six joint angles.
# The latest pendant photo uses Feature=View and displays Z=283.30;
# do not substitute that number into base/tool0 motion commands.
EXPECTED_HOME_FK_MM = (-121.36, 573.42, 681.30)
HOME_FK_TOLERANCE_MM = 5.0

# Pump timings and sequence confirmed by the user:
# OPEN: DOUT 1 ON, then DOUT 2 ON, then DOUT 0 ON;
#       hold all three for 1.0 s, then DOUT 0 OFF while
#       DOUT 1 + 2 remain ON to maintain negative pressure.
# VACUUM_OFF: at pickup, switch DOUT 1 + 2 OFF.
# GRIP: DOUT 0 ON for 7.7 s, then OFF.
# RELEASE: use the same one-second opening sequence, then vacuum off.
PUMP_OPEN_SECONDS = 1.5
PUMP_GRIP_SECONDS = 7.7


def check_config():
    print("=== UPDATED SRG APPLE-ONLY CONFIGURATION (NO MOTION) ===")
    print("Required YOLO class:", TARGET_CLASS)
    print("First-image confidence threshold:", YOLO_CONFIDENCE)
    print("First-image YOLO sizes:", FIRST_IMAGE_RETRY_SIZES)
    print("First-image red/circle fallback with 2-frame confirmation: ENABLED")
    print("Second-image confidence threshold:", SECOND_IMAGE_YOLO_CONFIDENCE)
    print("Workspace corners, base frame (mm):")
    for point in WORKSPACE_POLYGON:
        print(" ", point)
    print("HOME degrees:", HOME_JOINT_DEG)
    print("Approach Z:", APPROACH_Z_MM)
    print("Second-image Z:", SECOND_IMAGE_Z_MM)
    print("Pickup Z:", PICKUP_Z_MM)
    print("Cartesian speed/acceleration scaling:", VELOCITY_SCALING, ACCELERATION_SCALING)
    print("Joint travel speed/acceleration scaling:", JOINT_TRAVEL_VELOCITY_SCALING, JOINT_TRAVEL_ACCELERATION_SCALING)
    print("Loaded XY pickup-to-drop-off scaling:", LOADED_TRANSFER_VELOCITY_SCALING, LOADED_TRANSFER_ACCELERATION_SCALING)
    print("Loaded XY cartesian speed ceiling (m/s):", LOADED_TRANSFER_MAX_CARTESIAN_SPEED_M_S)
    print("Drop-off (physical movement tested individually):", (
        DROPOFF_X_MM, DROPOFF_Y_MM, DROPOFF_Z_MM
    ))
    for label, path in (
        ("YOLO", MODEL_CANDIDATES[0]),
        ("Workspace calibration", WORKSPACE_CAL),
        ("Robot affine calibration", ROBOT_CAL),
    ):
        print(f"{label}: {path} - {'PRESENT' if path.exists() else 'MISSING'}")
    print("Second-photo self-alignment: ENABLED (original peach relative mapping)")
    print("Alignment center assumption:", ALIGN_REFERENCE_PIXEL)
    print("Alignment height:", SECOND_IMAGE_Z_MM, "mm")
    print("Max correction moves:", MAX_ALIGNMENT_CORRECTIONS, "max step:", ALIGN_MAX_STEP_MM, "mm")
    print("No robot, pump, or camera actions issued.")


# ---------------------------------------------------------------------------
# HOST: CAMERA, YOLO, CALIBRATION
# ---------------------------------------------------------------------------

def find_model() -> Path:
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "YOLO model not found. Expected one of:\n" +
        "\n".join(str(p) for p in MODEL_CANDIDATES)
    )


def capture_image(tag: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = OUTPUT_DIR / f"{tag}_{timestamp}.jpg"

    if shutil.which("rpicam-still") is None:
        raise RuntimeError("rpicam-still was not found on the Pi host.")

    subprocess.run(
        [
            "rpicam-still", "-n",
            "--timeout", "1000",
            "--width", str(IMAGE_WIDTH),
            "--height", str(IMAGE_HEIGHT),
            "-o", str(path),
        ],
        check=True,
    )
    return path


def load_vision():
    import cv2
    import numpy as np
    from ultralytics import YOLO

    for calibration_file in (WORKSPACE_CAL, ROBOT_CAL):
        if not calibration_file.exists():
            raise FileNotFoundError(
                f"Required calibration file not found: {calibration_file}"
            )

    with np.load(WORKSPACE_CAL) as data:
        camera_matrix = data["camera_matrix"].copy()
        distortion = data["distortion_coefficients"].copy()
        inverse_homography = data["inverse_homography"].copy()
        cal_width = int(data["image_width"])
        cal_height = int(data["image_height"])

    if (cal_width, cal_height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise RuntimeError(
            f"Camera calibration is {cal_width}x{cal_height}, but the "
            f"program is configured for {IMAGE_WIDTH}x{IMAGE_HEIGHT}."
        )

    # Prevent accidentally loading the old, pre-rotation mapping.
    if ROBOT_CAL.name != "camera_to_robot_affine_ROTATED_7POINT_TEST_ONLY.npz":
        raise RuntimeError("Unexpected calibration file; refusing to run.")

    with np.load(ROBOT_CAL) as data:
        coefficients = data["coefficients"].copy()
        version = (
            str(data["calibration_version"])
            if "calibration_version" in data else "unknown"
        )
        rmse = float(data["rmse"]) if "rmse" in data else float("nan")
        fit_ids = (
            data["fit_point_ids"].copy()
            if "fit_point_ids" in data else None
        )
        validation_ids = (
            data["validation_point_ids"].copy()
            if "validation_point_ids" in data else None
        )

    if version != "ROTATED_7POINT_TEST_ONLY":
        raise RuntimeError(f"Expected rotated 7-point calibration, found {version}.")
    if not math.isfinite(rmse) or rmse > 15.0:
        raise RuntimeError(
            f"Calibration fit RMSE {rmse:.2f} mm exceeds 15 mm test threshold."
        )

    model_path = find_model()
    model = YOLO(str(model_path))
    classes = {str(name).strip().lower() for name in model.names.values()}
    if TARGET_CLASS not in classes:
        raise RuntimeError(
            f"YOLO model does not contain the required '{TARGET_CLASS}' class. "
            f"Available classes: {sorted(classes)}. No robot motion."
        )

    print(f"YOLO model: {model_path}")
    print(f"Camera calibration: {cal_width}x{cal_height}")
    print(f"Robot calibration: {version}")
    print(f"Robot calibration RMSE: {rmse:.2f} mm")
    if fit_ids is not None:
        print(f"Affine fit point IDs: {fit_ids.tolist()}")
    if validation_ids is not None:
        print(f"Independent validation point IDs: {validation_ids.tolist()}")

    return (
        cv2, np, model, camera_matrix, distortion,
        inverse_homography, coefficients
    )


def pixel_to_robot_xy(
    pixel_x, pixel_y, cv2, np,
    camera_matrix, distortion, inverse_homography, coefficients
):
    point = np.array(
        [[[float(pixel_x), float(pixel_y)]]],
        dtype=np.float32
    )

    corrected = cv2.undistortPoints(
        point, camera_matrix, distortion, P=camera_matrix
    )
    px, py = corrected[0, 0]

    projected = inverse_homography @ np.array([px, py, 1.0])
    if abs(float(projected[2])) < 1e-10:
        raise RuntimeError("Invalid camera workspace projection.")

    workspace_x = float(projected[0] / projected[2] * 1000.0)
    workspace_y = float(projected[1] / projected[2] * 1000.0)

    camera_vector = np.array([workspace_x, workspace_y, 1.0])
    robot_xy = camera_vector @ coefficients

    return (
        workspace_x, workspace_y,
        float(robot_xy[0]), float(robot_xy[1])
    )



def opencv_red_apple_candidate(image, cv2, np, first_photo=False):
    """Candidate red/pink round fruit only; NOT an object classifier.

    Uses circle geometry and red pixel coverage. Does not identify green apples.
    Returns a bbox compatible with YOLO boxes, plus a measured red fraction.
    """
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blurred = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    # Half-resolution Hough search improves performance on Pi 5.
    small = cv2.resize(blurred, (w // 2, h // 2))
    circles = cv2.HoughCircles(
        small, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=90, param1=110, param2=(25 if first_photo else 35),
        minRadius=45, maxRadius=115,
    )
    if circles is None:
        return None
    red = (
        ((hsv[:, :, 0] <= 18) | (hsv[:, :, 0] >= 165))
        & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 50)
    )
    candidates = []
    for cx0, cy0, r0 in circles[0]:
        cx, cy, r = float(cx0)*2, float(cy0)*2, float(r0)*2
        # Keep entire fruit in frame, with some room for fingers and borders.
        if cx-r < 20 or cy-r < 20 or cx+r >= w-20 or cy+r >= h-20:
            continue
        if r < 90 or r > 230:
            continue
        xlo, xhi = int(cx-r), int(cx+r)+1
        ylo, yhi = int(cy-r), int(cy+r)+1
        yy, xx = np.ogrid[ylo:yhi, xlo:xhi]
        disk = (xx-cx)**2 + (yy-cy)**2 <= r*r
        fraction = float(np.count_nonzero(red[ylo:yhi, xlo:xhi] & disk))/max(1, int(disk.sum()))
        if fraction < 0.24:
            continue
        # Only strong, fairly central circular objects; does not establish fruit identity.
        centrality = 1.0 - min(1.0, abs(cx-w/2)/(w/2)*0.5 + abs(cy-h/2)/(h/2)*0.5)
        score = fraction*0.75 + centrality*0.25
        candidates.append((score, (cx, cy, r, fraction)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.08:
        return None  # ambiguous fruit-like candidates
    _, (cx, cy, r, fraction) = candidates[0]
    return {
        "cx": cx, "cy": cy, "radius": r,
        "bbox": (int(cx-r), int(cy-r), int(cx+r), int(cy+r)),
        "red_fraction": fraction,
    }


def detect_apple(
    tag, cv2, np, model, camera_matrix, distortion,
    inverse_homography, coefficients, check_workspace=True
):
    image_path = capture_image(tag)
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Could not load camera image: {image_path}")

    height, width = image.shape[:2]
    if (width, height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise RuntimeError(
            f"Captured image is {width}x{height}; expected "
            f"{IMAGE_WIDTH}x{IMAGE_HEIGHT}."
        )

    # First image: weak false apple boxes have appeared at the BOTTOM of
    # the frame, while the real fruit is near the TOP. Run several sizes but
    # accept a weak detection ONLY when a red/round OpenCV candidate agrees
    # and a second freshly captured photo corroborates its location.
    # The reference physical robot calibration/workspace checks remain intact.
    if check_workspace:
        image_sizes = FIRST_IMAGE_RETRY_SIZES
        threshold = 0.05   # inference search floor, NOT motion gate
    else:
        image_sizes = SECOND_IMAGE_RETRY_SIZES
        threshold = 0.05

    chosen = None
    detection_source = "yolo"
    attempts = []
    weak_apple_candidates = []
    for inference_size in image_sizes:
        result = model.predict(
            source=image,
            imgsz=inference_size,
            conf=threshold,
            verbose=False,
            device="cpu",
        )[0]

        apple_boxes = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = str(model.names[class_id]).strip().lower()
            if class_name == TARGET_CLASS:
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                apple_boxes.append((confidence, x1, y1, x2, y2))

        candidate = max(apple_boxes, key=lambda item: item[0]) if apple_boxes else None
        if candidate is not None:
            weak_apple_candidates.append(candidate)
        attempts.append((inference_size, candidate[0] if candidate else None))
        label = "First-photo" if check_workspace else "Second-photo"
        print(f"{label} YOLO size={inference_size}: " +
              (f"apple confidence={candidate[0]:.3f}" if candidate else "no apple"))

        # The first valid second-image detection must also meet the
        # existing 0.35 autonomous alignment gate. Otherwise retry.
        if candidate is not None and candidate[0] >= (
            YOLO_CONFIDENCE if check_workspace else MIN_SECOND_IMAGE_CONFIDENCE
        ):
            chosen = candidate
            print(f"YOLO selected inference size: {inference_size}")
            break

    if chosen is None and check_workspace:
        # Weak YOLO alone must never determine robot movement. Match the
        # apple-class box to an actual red/round object, and verify this
        # agreement with a second camera photo before using its center.
        cv_first = opencv_red_apple_candidate(image, cv2, np, first_photo=True)
        matches = []
        if cv_first is not None:
            for weak in weak_apple_candidates:
                if weak[0] < FIRST_IMAGE_WEAK_YOLO_MIN:
                    continue
                weak_cx = (weak[1] + weak[3]) / 2.0
                weak_cy = (weak[2] + weak[4]) / 2.0
                delta = math.hypot(weak_cx - cv_first["cx"],
                                   weak_cy - cv_first["cy"])
                if delta <= FIRST_IMAGE_YOLO_OPENCV_MAX_SEPARATION_PX:
                    matches.append((delta, weak))
            print("First-photo OpenCV candidate:",
                  (round(cv_first["cx"], 1), round(cv_first["cy"], 1))
                  if cv_first is not None else None,
                  "agreeing YOLO boxes:", len(matches))
        else:
            print("First-photo OpenCV: no unique red circular candidate")

        if matches:
            matches.sort(key=lambda item: (item[0], -item[1][0]))
            confirm_path = capture_image(f"{tag}_opencv_verify")
            confirm_image = cv2.imread(str(confirm_path))
            if confirm_image is not None and confirm_image.shape == image.shape:
                cv_second = opencv_red_apple_candidate(
                    confirm_image, cv2, np, first_photo=True
                )
                if cv_second is not None:
                    center_shift = math.hypot(
                        cv_second["cx"] - cv_first["cx"],
                        cv_second["cy"] - cv_first["cy"]
                    )
                    radius_shift = abs(cv_second["radius"] - cv_first["radius"])
                    print(f"First-photo fallback repeat shift={center_shift:.1f}px; "
                          f"radius change={radius_shift:.1f}px")
                    if center_shift <= 15.0 and radius_shift <= 20.0:
                        # Fresh-image YOLO corroboration avoids depending
                        # only on a static red round background object.
                        agreeing_new = False
                        for sz in FIRST_IMAGE_RETRY_SIZES:
                            rr = model.predict(
                                source=confirm_image, imgsz=sz, conf=0.05,
                                device="cpu", verbose=False
                            )[0]
                            for bb in rr.boxes:
                                label_new = str(model.names[int(bb.cls[0])]).strip().lower()
                                if label_new != TARGET_CLASS or float(bb.conf[0]) < FIRST_IMAGE_WEAK_YOLO_MIN:
                                    continue
                                xlo, ylo, xhi, yhi = map(float, bb.xyxy[0].tolist())
                                if math.hypot(
                                    (xlo+xhi)/2 - cv_second["cx"],
                                    (ylo+yhi)/2 - cv_second["cy"]
                                ) <= FIRST_IMAGE_YOLO_OPENCV_MAX_SEPARATION_PX:
                                    agreeing_new = True
                                    break
                            if agreeing_new:
                                break
                        if agreeing_new:
                            chosen = (
                                float(matches[0][1][0]), *cv_second["bbox"]
                            )
                            detection_source = "home_opencv_two_frame_weak_yolo"
                            print("First-photo fallback accepted after TWO images "
                                  "and apple-class YOLO/OpenCV agreement")

    if chosen is None and not check_workspace:
        # Additional evidence when YOLO is weak. This DOES NOT lower the
        # ordinary 35% autonomous YOLO threshold. To use a fallback, we
        # require: (1) strong round/red geometry, (2) agreement with an
        # apple-class YOLO box, even if weak, and (3) a fresh camera image
        # reproducing the candidate at the same position.
        candidate_cv = opencv_red_apple_candidate(image, cv2, np)
        if candidate_cv is not None and weak_apple_candidates:
            weak = max(weak_apple_candidates, key=lambda v: v[0])
            weak_cx, weak_cy = (weak[1] + weak[3])/2, (weak[2] + weak[4])/2
            agreement_px = math.hypot(weak_cx-candidate_cv["cx"], weak_cy-candidate_cv["cy"])
            print(f"OpenCV candidate: center=({candidate_cv['cx']:.1f},"
                  f"{candidate_cv['cy']:.1f}), red_fraction={candidate_cv['red_fraction']:.2f}; "
                  f"weak YOLO/apple agreement={agreement_px:.1f} px")
            if agreement_px <= 65.0:
                confirmation_image = capture_image(f"{tag}_opencv_verify")
                repeat = cv2.imread(str(confirmation_image))
                if repeat is not None and repeat.shape == image.shape:
                    candidate_cv2 = opencv_red_apple_candidate(repeat, cv2, np)
                    if candidate_cv2 is not None:
                        stability_px = math.hypot(
                            candidate_cv2["cx"]-candidate_cv["cx"],
                            candidate_cv2["cy"]-candidate_cv["cy"]
                        )
                        radius_change = abs(candidate_cv2["radius"] - candidate_cv["radius"])
                        print(f"OpenCV second-frame stability={stability_px:.1f} px; "
                              f"radius difference={radius_change:.1f} px")
                        if stability_px <= 15.0 and radius_change <= 20.0:
                            chosen = (float(weak[0]), *candidate_cv2["bbox"])
                            detection_source = "opencv_two_frame_yolo_weak_agreement"
                            print("OpenCV fallback selected with 2-frame confirmation; "
                                  "weak YOLO is corroboration, not high-confidence classification")
    if chosen is None:
        if check_workspace:
            raise RuntimeError("HOME photo: no trustworthy apple position after multi-size YOLO and two-frame OpenCV check. No robot motion.")
        scores = ", ".join(f"{size}: {score:.3f}" if score is not None else f"{size}: none" for size, score in attempts)
        raise RuntimeError(
            "HALT: No sufficiently reliable apple localization by YOLO/OpenCV "
            f"({scores}). No additional robot motion commanded."
        )

    confidence, x1, y1, x2, y2 = chosen

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    workspace_x, workspace_y, robot_x, robot_y = pixel_to_robot_xy(
        center_x, center_y, cv2, np, camera_matrix,
        distortion, inverse_homography, coefficients
    )

    inside = None
    if check_workspace:
        inside = cv2.pointPolygonTest(
            np.asarray(WORKSPACE_POLYGON, dtype=np.float32),
            (float(robot_x), float(robot_y)),
            False,
        ) >= 0

    annotated = image.copy()
    cv2.rectangle(
        annotated, (x1, y1), (x2, y2), (255, 0, 0), 3
    )
    cv2.circle(
        annotated, (int(center_x), int(center_y)), 9, (0, 0, 255), -1
    )
    cv2.drawMarker(
        annotated,
        (int(center_x), int(center_y)),
        (0, 255, 255),
        cv2.MARKER_CROSS, 35, 3
    )
    cv2.drawMarker(
        annotated,
        (int(ALIGN_REFERENCE_PIXEL[0]), int(ALIGN_REFERENCE_PIXEL[1])),
        (255, 255, 0),
        cv2.MARKER_CROSS, 55, 3
    )

    if inside is None:
        status = "ALIGNMENT IMAGE - RELATIVE POSITION CHECK"
        color = (0, 255, 0)
    else:
        status = (
            "INSIDE PICKUP WORKSPACE"
            if inside else "OUTSIDE PICKUP WORKSPACE"
        )
        color = (0, 255, 0) if inside else (0, 0, 255)

    lines = [
        f"Detection: {detection_source}",
        f"YOLO apple confidence: {confidence:.3f}",
        f"Pixel center: {center_x:.1f}, {center_y:.1f}",
        f"Workspace X: {workspace_x:.2f} mm",
        f"Workspace Y: {workspace_y:.2f} mm",
        f"Robot X: {robot_x:.2f} mm",
        f"Robot Y: {robot_y:.2f} mm",
        status,
    ]

    for index, line in enumerate(lines):
        cv2.putText(
            annotated, line, (30, 45 + index * 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
        )

    result_path = OUTPUT_DIR / (
        f"{tag}_annotated_{datetime.now():%Y%m%d_%H%M%S}.jpg"
    )
    if not cv2.imwrite(str(result_path), annotated):
        raise RuntimeError("Could not save annotated image.")

    print("\n=== APPLE LOCALIZATION ===")
    print(f"YOLO confidence: {confidence:.3f}")
    print(f"Detection source: {detection_source}")
    print(f"Pixel center: ({center_x:.1f}, {center_y:.1f})")
    print(
        f"Workspace XY: ({workspace_x:.2f}, {workspace_y:.2f}) mm"
    )
    print(f"Robot-base XY: ({robot_x:.2f}, {robot_y:.2f}) mm")
    if inside is None:
        print("Workspace check: skipped for moved-camera alignment image")
    else:
        print(f"Workspace check: {'PASS' if inside else 'REJECT'}")
    print(f"Annotated image: {result_path}")

    if inside is False:
        raise RuntimeError(
            "Apple is outside the permitted pickup polygon."
        )

    return {
        "pixel_x": center_x,
        "pixel_y": center_y,
        "confidence": confidence,
        "detection_source": detection_source,
        "workspace_x": workspace_x,
        "workspace_y": workspace_y,
        "robot_x": robot_x,
        "robot_y": robot_y,
        "image_path": str(image_path),
        "annotated_path": str(result_path),
    }


# ---------------------------------------------------------------------------
# HOST: BRIDGE TO THE ROS 2 DOCKER WORKER
# ---------------------------------------------------------------------------

class DockerRobot:
    def __init__(self, script_path: Path):
        # Authenticate once, copy this same script into the existing container,
        # and run its ROS worker mode there.
        subprocess.run(["sudo", "-v"], check=True)

        subprocess.run(
            [
                "sudo", "docker", "cp", str(script_path),
                f"{CONTAINER_NAME}:{CONTAINER_SCRIPT}",
            ],
            check=True,
        )

        self.process = subprocess.Popen(
            [
                "sudo", "docker", "exec", "-i", CONTAINER_NAME,
                "bash", "-lc",
                "source /opt/ros/jazzy/setup.bash && exec python3 "
                + CONTAINER_SCRIPT + " --ros-worker",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

        time.sleep(1.0)
        if self.process.poll() is not None:
            raise RuntimeError(
                "ROS worker failed to start in the ur_ros2 container."
            )

    def request(self, command: dict) -> dict:
        if self.process.poll() is not None:
            raise RuntimeError("ROS worker is no longer running.")

        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()

        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("ROS worker closed its response stream.")

        response = json.loads(line)
        if not response.get("ok", False):
            raise RuntimeError(
                response.get("error", "ROS worker command failed.")
            )

        return response.get("data", {})

    def move(self, x_mm, y_mm, z_mm):
        print(
            f"\nMoveIt target: X={x_mm:.2f}, Y={y_mm:.2f}, "
            f"Z={z_mm:.2f} mm"
        )
        return self.request({
            "command": "move",
            "x_mm": float(x_mm),
            "y_mm": float(y_mm),
            "z_mm": float(z_mm),
        })

    def move_to_approach_joint(self, x_mm, y_mm):
        print(f"\nMoveIt joint-space approach: X={x_mm:.2f}, "
              f"Y={y_mm:.2f}, Z={APPROACH_Z_MM:.2f} mm")
        return self.request({
            "command": "move_to_approach_joint",
            "x_mm": float(x_mm),
            "y_mm": float(y_mm),
        })

    def return_home_joints(self):
        return self.request({"command": "return_home_joints"})

    def pump(self, mode):
        return self.request({"command": "pump", "mode": mode})

    def status(self):
        return self.request({"command": "status"})

    def close(self, pump_enabled=False):
        if pump_enabled:
            try:
                self.request({"command": "all_outputs_off"})
            except Exception:
                pass

        try:
            self.request({"command": "shutdown"})
        except Exception:
            pass

        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except Exception:
                self.process.terminate()


# ---------------------------------------------------------------------------
# CONTAINER WORKER: ROS 2 / MOVEIT / UR SETIO
# ---------------------------------------------------------------------------

def ros_worker_main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import (
        QoSProfile, ReliabilityPolicy, DurabilityPolicy
    )
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool
    from geometry_msgs.msg import Pose
    from moveit_msgs.srv import GetPositionFK, GetPositionIK, GetCartesianPath, GetMotionPlan
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.action import ExecuteTrajectory
    from ur_msgs.srv import SetIO

    class WorkerNode(Node):
        def __init__(self):
            super().__init__("srg_automatic_pickup_worker")

            self.joints = None
            self.joint_time = None
            self.program_running = None
            self.pump_touched = False

            qos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )

            self.create_subscription(
                JointState, "/joint_states",
                self.joint_callback, qos
            )
            self.create_subscription(
                Bool,
                "/io_and_status_controller/robot_program_running",
                self.program_callback,
                qos,
            )

            self.fk_client = self.create_client(
                GetPositionFK, "/compute_fk"
            )
            self.cartesian_client = self.create_client(
                GetCartesianPath, "/compute_cartesian_path"
            )
            self.ik_client = self.create_client(
                GetPositionIK, "/compute_ik"
            )
            self.joint_plan_client = self.create_client(
                GetMotionPlan, "/plan_kinematic_path"
            )
            self.execute_client = ActionClient(
                self, ExecuteTrajectory, "/execute_trajectory"
            )
            self.io_client = self.create_client(
                SetIO, "/io_and_status_controller/set_io"
            )

        def joint_callback(self, msg):
            self.joints = msg
            self.joint_time = time.monotonic()

        def program_callback(self, msg):
            self.program_running = bool(msg.data)

        def spin_for_state(self, timeout=20):
            start = time.monotonic()

            while time.monotonic() - start < timeout:
                rclpy.spin_once(self, timeout_sec=0.1)

                fresh_joints = (
                    self.joints is not None
                    and self.joint_time is not None
                    and time.monotonic() - self.joint_time < 1.0
                )

                if fresh_joints and self.program_running is not None:
                    if self.program_running is not True:
                        raise RuntimeError(
                            "UR External Control program is not running."
                        )
                    return

            raise RuntimeError(
                "Timed out waiting for fresh joint states and robot status."
            )

        def wait_future(self, future, timeout=60):
            rclpy.spin_until_future_complete(
                self, future, timeout_sec=timeout
            )

            if not future.done():
                raise RuntimeError("ROS operation timed out.")

            result = future.result()
            if result is None:
                raise RuntimeError("ROS operation returned no result.")

            return result

        def get_pose(self, names, positions):
            if not self.fk_client.wait_for_service(timeout_sec=15):
                raise RuntimeError("MoveIt /compute_fk service unavailable to worker.")
            req = GetPositionFK.Request()
            req.header.frame_id = BASE_FRAME
            req.fk_link_names = [FK_LINK]
            req.robot_state.joint_state.name = list(names)
            req.robot_state.joint_state.position = list(positions)

            result = self.wait_future(
                self.fk_client.call_async(req), timeout=20
            )

            if result.error_code.val != 1 or not result.pose_stamped:
                raise RuntimeError("Forward kinematics failed.")

            return result.pose_stamped[0].pose

        def current_pose(self):
            self.spin_for_state()
            joints = self.joints
            pose = self.get_pose(joints.name, joints.position)

            return joints, pose

        def home_joint_report(self):
            self.spin_for_state()
            measured = dict(zip(self.joints.name, self.joints.position))
            missing = [name for name in HOME_JOINT_DEG if name not in measured]
            if missing:
                raise RuntimeError("Missing joint feedback: " + ", ".join(missing))
            # Preserve actual unwrapped joint angles; HOME wrist1 is -72.94.
            diffs = {
                name: math.degrees(measured[name]) - target_deg
                for name, target_deg in HOME_JOINT_DEG.items()
            }
            return diffs

        def verify_start_home(self):
            differences = self.home_joint_report()
            errors = {
                name: round(diff, 2)
                for name, diff in differences.items()
                if abs(diff) > START_JOINT_TOLERANCE_DEG
            }
            if errors:
                raise RuntimeError(
                    "Robot is NOT at verified updated HOME pose. "
                    "Differences in degrees (measured minus target): "
                    f"{errors}. Set pose using teach pendant and verify "
                    "simulation/real joint feedback. No automatic homing issued."
                )
            return {"within_start_tolerance": True,
                    "joint_differences_deg": differences}

        def move_to_approach_joint(self, x_mm, y_mm):
            """HOME -> target XY, 600 mm: collision-aware joint-space plan.

            Based on the separately successful corner/edge/center trials.
            This does not authorize arbitrary XY without independent clearance.
            """
            self.spin_for_state()
            for client in (self.ik_client, self.joint_plan_client):
                if not client.wait_for_service(timeout_sec=15):
                    raise RuntimeError("MoveIt IK/planner unavailable")
            if not self.execute_client.wait_for_server(timeout_sec=15):
                raise RuntimeError("MoveIt execution unavailable")
            start = self.joints
            current = self.get_pose(start.name, start.position)
            current_xyz = (
                current.position.x * 1000,
                current.position.y * 1000,
                current.position.z * 1000,
            )
            if math.dist(current_xyz, EXPECTED_HOME_FK_MM) > HOME_FK_TOLERANCE_MM:
                raise RuntimeError("Approach must begin at verified HOME")

            r = GetPositionIK.Request()
            q = r.ik_request
            q.group_name = MOVE_GROUP
            q.ik_link_name = FK_LINK
            q.pose_stamped.header.frame_id = BASE_FRAME
            q.pose_stamped.pose.position.x = x_mm / 1000
            q.pose_stamped.pose.position.y = y_mm / 1000
            q.pose_stamped.pose.position.z = APPROACH_Z_MM / 1000
            q.pose_stamped.pose.orientation = current.orientation
            q.robot_state.joint_state = start
            q.avoid_collisions = True
            q.timeout.sec = 10
            ik = self.wait_future(self.ik_client.call_async(r), timeout=20)
            if ik.error_code.val != 1:
                raise RuntimeError(f"Approach IK failed: {ik.error_code.val}")
            jnames = list(HOME_JOINT_DEG)
            mapping = dict(zip(
                ik.solution.joint_state.name,
                ik.solution.joint_state.position,
            ))
            target_angles = [mapping[j] for j in jnames]
            request = GetMotionPlan.Request()
            p = request.motion_plan_request
            p.group_name = MOVE_GROUP
            p.pipeline_id = "ompl"
            p.num_planning_attempts = 10
            p.allowed_planning_time = 30.0
            p.max_velocity_scaling_factor = JOINT_TRAVEL_VELOCITY_SCALING
            p.max_acceleration_scaling_factor = JOINT_TRAVEL_ACCELERATION_SCALING
            p.start_state.joint_state = start
            p.start_state.is_diff = False
            constraints = Constraints()
            for name, angle in zip(jnames, target_angles):
                jc = JointConstraint()
                jc.joint_name = name
                jc.position = angle
                jc.tolerance_above = 0.001
                jc.tolerance_below = 0.001
                jc.weight = 1.0
                constraints.joint_constraints.append(jc)
            p.goal_constraints = [constraints]
            planned = self.wait_future(
                self.joint_plan_client.call_async(request), timeout=45
            ).motion_plan_response
            if planned.error_code.val != 1:
                raise RuntimeError(
                    f"Approach planning failed: {planned.error_code.val}"
                )
            trajectory = planned.trajectory
            jt = trajectory.joint_trajectory
            if len(jt.points) < 2:
                raise RuntimeError("Approach trajectory empty")
            startmap = dict(zip(start.name, start.position))
            names = jt.joint_names
            def joint_map(pt):
                return dict(zip(names, pt.positions))
            first = joint_map(jt.points[0])
            if any(abs(first[j] - startmap[j]) > 0.03 for j in jnames):
                raise RuntimeError("Approach trajectory does not start at HOME")
            last = joint_map(jt.points[-1])
            endpose = self.get_pose(names, jt.points[-1].positions)
            end_xyz = (
                endpose.position.x * 1000,
                endpose.position.y * 1000,
                endpose.position.z * 1000,
            )
            if math.dist(end_xyz, (x_mm, y_mm, APPROACH_Z_MM)) > 2:
                raise RuntimeError(f"Approach endpoint inaccurate: {end_xyz}")

            min_xyz = [float("inf")] * 3
            max_xyz = [-float("inf")] * 3
            max_swing = 0.0
            prior = None
            sx, sy, _ = current_xyz
            dx, dy = x_mm - sx, y_mm - sy
            length2 = dx*dx + dy*dy
            for pt in jt.points:
                current_angles = joint_map(pt)
                if prior is not None and max(
                    abs(current_angles[j] - prior[j]) for j in jnames
                ) > 0.35:
                    raise RuntimeError("Approach joint discontinuity")
                prior = current_angles
                tool = self.get_pose(names, pt.positions)
                px, py, pz = (
                    tool.position.x*1000,
                    tool.position.y*1000,
                    tool.position.z*1000,
                )
                for k, val in enumerate((px, py, pz)):
                    min_xyz[k] = min(min_xyz[k], val)
                    max_xyz[k] = max(max_xyz[k], val)
                t = 0 if length2 == 0 else max(0, min(
                    1, ((px-sx)*dx+(py-sy)*dy)/length2
                ))
                swing = math.hypot(px - (sx+t*dx), py - (sy+t*dy))
                max_swing = max(max_swing, swing)
                if not (-500 <= px <= 100 and 280 <= py <= 800
                        and 550 <= pz <= 730):
                    raise RuntimeError("Approach path outside validated envelope")
                if swing > 60:
                    raise RuntimeError("Approach swings more than 60 mm")
            print("APPROACH PLAN:", len(jt.points), "points",
                  "end", end_xyz, "min", min_xyz, "max", max_xyz,
                  "max XY deviation", round(max_swing,2), "mm",
                  file=sys.stderr)
            self.spin_for_state()
            now = dict(zip(self.joints.name, self.joints.position))
            if any(abs(now[j]-startmap[j]) > 0.02 for j in jnames):
                raise RuntimeError("Robot moved during approach planning")
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory
            handle = self.wait_future(
                self.execute_client.send_goal_async(goal), timeout=20
            )
            if not handle.accepted:
                raise RuntimeError("Approach execution rejected")
            done = self.wait_future(handle.get_result_async(), timeout=180)
            if done.result.error_code.val != 1:
                raise RuntimeError(f"Approach execution error {done.result.error_code.val}")
            _, actual_pose = self.current_pose()
            actual = (
                actual_pose.position.x*1000,
                actual_pose.position.y*1000,
                actual_pose.position.z*1000,
            )
            if math.dist(actual, (x_mm, y_mm, APPROACH_Z_MM)) > 3:
                raise RuntimeError(f"Approach executed but endpoint off: {actual}")
            return {"target_mm": [x_mm, y_mm, APPROACH_Z_MM],
                    "actual_mm": actual, "trajectory_points": len(jt.points),
                    "max_xy_swing_mm": max_swing}

        def return_to_home_joints(self):
            # Plan a JOINT-SPACE motion. Cartesian XYZ alone cannot guarantee
            # returning to the same elbow/wrist configuration.
            self.spin_for_state()
            if not self.joint_plan_client.wait_for_service(timeout_sec=15):
                raise RuntimeError("MoveIt /plan_kinematic_path unavailable.")
            if not self.execute_client.wait_for_server(timeout_sec=15):
                raise RuntimeError("MoveIt execute action unavailable.")
            start_joints = self.joints
            req = GetMotionPlan.Request()
            plan_req = req.motion_plan_request
            plan_req.group_name = MOVE_GROUP
            plan_req.pipeline_id = "ompl"
            plan_req.num_planning_attempts = 5
            plan_req.allowed_planning_time = 15.0
            plan_req.max_velocity_scaling_factor = JOINT_TRAVEL_VELOCITY_SCALING
            plan_req.max_acceleration_scaling_factor = JOINT_TRAVEL_ACCELERATION_SCALING
            plan_req.start_state.joint_state = start_joints
            plan_req.start_state.is_diff = False
            goal = Constraints()
            for name, degrees in HOME_JOINT_DEG.items():
                c = JointConstraint()
                c.joint_name = name
                c.position = math.radians(degrees)
                c.tolerance_above = math.radians(FINAL_JOINT_TOLERANCE_DEG)
                c.tolerance_below = math.radians(FINAL_JOINT_TOLERANCE_DEG)
                c.weight = 1.0
                goal.joint_constraints.append(c)
            plan_req.goal_constraints.append(goal)
            result = self.wait_future(
                self.joint_plan_client.call_async(req), timeout=30
            ).motion_plan_response
            if result.error_code.val != 1:
                raise RuntimeError(
                    "MoveIt could not plan safe return to joint home; "
                    f"planning code {result.error_code.val}. Robot remains "
                    "at its current position."
                )
            trajectory = result.trajectory
            jt = trajectory.joint_trajectory
            if len(jt.points) < 2:
                raise RuntimeError("Home joint plan is empty.")
            endpoint = dict(zip(jt.joint_names, jt.points[-1].positions))
            for name, degrees in HOME_JOINT_DEG.items():
                if name not in endpoint or abs(
                    math.degrees(endpoint[name]) - degrees
                ) > FINAL_JOINT_TOLERANCE_DEG:
                    raise RuntimeError(
                        f"Home joint trajectory endpoint invalid for {name}."
                    )
            previous_joint_map = None
            xyz_min = [float("inf")] * 3
            xyz_max = [-float("inf")] * 3
            for pt in jt.points:
                joint_map = dict(zip(jt.joint_names, pt.positions))
                if previous_joint_map is not None and max(
                    abs(joint_map[n]-previous_joint_map[n])
                    for n in HOME_JOINT_DEG
                ) > 0.35:
                    raise RuntimeError("HOME trajectory joint discontinuity")
                previous_joint_map = joint_map
                tool = self.get_pose(jt.joint_names, pt.positions)
                coords = (
                    tool.position.x*1000,
                    tool.position.y*1000,
                    tool.position.z*1000,
                )
                for i, v in enumerate(coords):
                    xyz_min[i] = min(xyz_min[i], v)
                    xyz_max[i] = max(xyz_max[i], v)
                if not (-500 <= coords[0] <= 100 and
                        280 <= coords[1] <= 800 and
                        500 <= coords[2] <= 800):
                    raise RuntimeError("HOME trajectory leaves checked envelope")
            print("HOME PLAN:", len(jt.points), "points",
                  "min", xyz_min, "max", xyz_max, file=sys.stderr)

            # Recheck feedback before execution: do not run stale plans.
            rclpy.spin_once(self, timeout_sec=0.2)
            if self.program_running is not True or self.joints is None or (
                time.monotonic() - self.joint_time > 1.0
            ):
                raise RuntimeError("Robot status stale before home execution.")
            before = dict(zip(start_joints.name, start_joints.position))
            now = dict(zip(self.joints.name, self.joints.position))
            if any(name not in now or abs(now[name] - pos) > 0.01
                   for name, pos in before.items()):
                raise RuntimeError("Robot moved during home planning.")
            execution_goal = ExecuteTrajectory.Goal()
            execution_goal.trajectory = trajectory
            handle = self.wait_future(
                self.execute_client.send_goal_async(execution_goal), timeout=30
            )
            if not handle.accepted:
                raise RuntimeError("MoveIt rejected home trajectory.")
            execution = self.wait_future(
                handle.get_result_async(), timeout=120
            )
            if execution.result.error_code.val != 1:
                raise RuntimeError(
                    f"Home joint execution failed: {execution.result.error_code.val}"
                )
            differences = self.home_joint_report()
            if any(abs(d) > FINAL_JOINT_TOLERANCE_DEG
                   for d in differences.values()):
                raise RuntimeError(
                    f"Return executed but home joints outside tolerance: {differences}"
                )
            return {"returned_home": True, "joint_differences_deg": differences}

        def move_to_xyz(self, x_mm, y_mm, z_mm):
            self.spin_for_state()

            for client in (self.fk_client, self.cartesian_client):
                if not client.wait_for_service(timeout_sec=15):
                    raise RuntimeError(
                        "Required MoveIt service is unavailable."
                    )

            if not self.execute_client.wait_for_server(timeout_sec=15):
                raise RuntimeError(
                    "MoveIt ExecuteTrajectory action is unavailable."
                )

            start_joints = self.joints
            current = self.get_pose(
                start_joints.name, start_joints.position
            )

            start_xyz = [
                current.position.x,
                current.position.y,
                current.position.z,
            ]
            target_xyz = [
                float(x_mm) / 1000.0,
                float(y_mm) / 1000.0,
                float(z_mm) / 1000.0,
            ]

            req = GetCartesianPath.Request()
            req.header.frame_id = BASE_FRAME
            req.header.stamp = self.get_clock().now().to_msg()
            req.start_state.joint_state = start_joints
            req.start_state.is_diff = False
            req.group_name = MOVE_GROUP
            req.link_name = FK_LINK

            waypoint = Pose()
            waypoint.position.x = target_xyz[0]
            waypoint.position.y = target_xyz[1]
            waypoint.position.z = target_xyz[2]
            waypoint.orientation = current.orientation
            req.waypoints = [waypoint]

            req.max_step = CARTESIAN_MAX_STEP_M
            req.jump_threshold = 0.0
            req.prismatic_jump_threshold = 0.0
            req.revolute_jump_threshold = 0.0
            req.avoid_collisions = True
            # Speed up only the long horizontal leg arriving at the known
            # drop-off approach point from another position at Z=600 mm.
            # Do not change pickup/descent, alignment, or vertical motion.
            loaded_transfer = (
                abs(x_mm - DROPOFF_X_MM) < 0.01
                and abs(y_mm - DROPOFF_Y_MM) < 0.01
                and abs(z_mm - APPROACH_Z_MM) < 0.01
                and abs(start_xyz[2] * 1000 - APPROACH_Z_MM) <= 5.0
                and math.hypot(
                    target_xyz[0] - start_xyz[0],
                    target_xyz[1] - start_xyz[1],
                ) > 0.05
            )
            if loaded_transfer:
                req.max_velocity_scaling_factor = LOADED_TRANSFER_VELOCITY_SCALING
                req.max_acceleration_scaling_factor = LOADED_TRANSFER_ACCELERATION_SCALING
                req.cartesian_speed_limited_link = FK_LINK
                req.max_cartesian_speed = LOADED_TRANSFER_MAX_CARTESIAN_SPEED_M_S
                print(
                    "LOADED DIRECT TRANSFER: 70% velocity scaling, "
                    "10% acceleration scaling, 100 mm/s cartesian limit",
                    file=sys.stderr,
                )
            else:
                req.max_velocity_scaling_factor = VELOCITY_SCALING
                req.max_acceleration_scaling_factor = ACCELERATION_SCALING
                req.cartesian_speed_limited_link = FK_LINK
                req.max_cartesian_speed = MAX_CARTESIAN_SPEED_M_S

            plan = self.wait_future(
                self.cartesian_client.call_async(req),
                timeout=60,
            )

            if plan.error_code.val != 1 or plan.fraction < 0.9999:
                raise RuntimeError(
                    f"Cartesian path incomplete: "
                    f"{plan.fraction * 100:.2f}%."
                )

            trajectory = plan.solution
            joint_trajectory = trajectory.joint_trajectory

            if len(joint_trajectory.points) < 2:
                raise RuntimeError("MoveIt returned an empty trajectory.")

            final_pose = self.get_pose(
                joint_trajectory.joint_names,
                joint_trajectory.points[-1].positions,
            )

            final_xyz = [
                final_pose.position.x,
                final_pose.position.y,
                final_pose.position.z,
            ]

            endpoint_error = [
                final_xyz[i] - target_xyz[i] for i in range(3)
            ]

            if any(abs(value) > 0.002 for value in endpoint_error):
                raise RuntimeError(
                    "Planned endpoint differs from target by more than 2 mm."
                )

            q1 = [
                current.orientation.x, current.orientation.y,
                current.orientation.z, current.orientation.w,
            ]
            q2 = [
                final_pose.orientation.x, final_pose.orientation.y,
                final_pose.orientation.z, final_pose.orientation.w,
            ]

            norm1 = math.sqrt(sum(value * value for value in q1))
            norm2 = math.sqrt(sum(value * value for value in q2))
            dot = abs(
                sum(a * b for a, b in zip(q1, q2)) / (norm1 * norm2)
            )
            orientation_error = 2.0 * math.acos(min(1.0, dot))

            if orientation_error > math.radians(1.0):
                raise RuntimeError(
                    "Planned orientation changed by more than 1 degree."
                )

            # Extra Cartesian-path validation: for vertical stages enforce
            # approximately constant XY throughout the planned joint motion.
            if math.hypot(target_xyz[0]-start_xyz[0],
                          target_xyz[1]-start_xyz[1]) <= 0.005:
                last_joints = None
                for pt in joint_trajectory.points:
                    jm = dict(zip(joint_trajectory.joint_names, pt.positions))
                    if last_joints is not None and max(
                        abs(jm[n]-last_joints[n]) for n in jm
                    ) > 0.35:
                        raise RuntimeError("Cartesian trajectory joint jump")
                    last_joints = jm
                    intermediate = self.get_pose(
                        joint_trajectory.joint_names, pt.positions
                    )
                    dx = (intermediate.position.x-start_xyz[0])*1000
                    dy = (intermediate.position.y-start_xyz[1])*1000
                    if math.hypot(dx, dy) > 5:
                        raise RuntimeError("Vertical path moved >5 mm in XY")
                    iz = intermediate.position.z
                    if iz < min(start_xyz[2], target_xyz[2])-0.004 or \
                       iz > max(start_xyz[2], target_xyz[2])+0.004:
                        raise RuntimeError("Vertical path Z overshoot")

            # Horizontal loaded/unloaded transfer must remain close to the
            # straight XY segment and stay at the approved approach height.
            dx_m = target_xyz[0] - start_xyz[0]
            dy_m = target_xyz[1] - start_xyz[1]
            if math.hypot(dx_m, dy_m) > 0.005:
                if (abs(start_xyz[2]*1000-APPROACH_Z_MM) > 5 or
                        abs(target_xyz[2]*1000-APPROACH_Z_MM) > 5):
                    raise RuntimeError("XY transfer only permitted near Z=600 mm")
                length2 = dx_m*dx_m + dy_m*dy_m
                previous = None
                max_lateral_mm = 0.0
                for pt in joint_trajectory.points:
                    jm = dict(zip(joint_trajectory.joint_names, pt.positions))
                    if previous is not None and max(
                        abs(jm[n]-previous[n]) for n in jm
                    ) > 0.35:
                        raise RuntimeError("XY transfer joint discontinuity")
                    previous = jm
                    pose = self.get_pose(
                        joint_trajectory.joint_names, pt.positions
                    )
                    px, py, pz = (pose.position.x, pose.position.y,
                                  pose.position.z)
                    if not (-0.500 <= px <= 0.100 and 0.280 <= py <= 0.800
                            and abs(pz*1000-APPROACH_Z_MM) <= 5.0):
                        raise RuntimeError("XY transfer outside allowed corridor")
                    t = max(0., min(1., ((px-start_xyz[0])*dx_m+
                                   (py-start_xyz[1])*dy_m)/length2))
                    off_mm = math.hypot(px-(start_xyz[0]+t*dx_m),
                                        py-(start_xyz[1]+t*dy_m))*1000
                    max_lateral_mm = max(max_lateral_mm, off_mm)
                    if off_mm > 5.0:
                        raise RuntimeError("XY transfer >5 mm from straight line")
                print("DIRECT XY TRANSFER PLAN:",
                      len(joint_trajectory.points), "points; max deviation",
                      round(max_lateral_mm, 2), "mm; Z near 600 mm",
                      file=sys.stderr)

            # Refuse to execute if the robot moved while planning.
            rclpy.spin_once(self, timeout_sec=0.2)

            if self.program_running is not True:
                raise RuntimeError(
                    "External Control stopped during planning."
                )

            if (
                self.joints is None
                or time.monotonic() - self.joint_time > 1.0
            ):
                raise RuntimeError(
                    "Joint-state feedback became stale."
                )

            latest = dict(zip(
                self.joints.name, self.joints.position
            ))
            original = dict(zip(
                start_joints.name, start_joints.position
            ))

            if any(
                name not in latest
                or abs(latest[name] - original[name]) > 0.01
                for name in original
            ):
                raise RuntimeError(
                    "Robot moved during planning; refusing stale trajectory."
                )

            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory

            handle = self.wait_future(
                self.execute_client.send_goal_async(goal),
                timeout=30,
            )

            if not handle.accepted:
                raise RuntimeError("MoveIt rejected the trajectory.")

            execution = self.wait_future(
                handle.get_result_async(),
                timeout=120,
            )

            if execution.result.error_code.val != 1:
                raise RuntimeError(
                    "Trajectory execution failed: "
                    f"{execution.result.error_code.val}"
                )

            self.spin_for_state()
            _, actual_pose = self.current_pose()
            actual_xyz = [
                actual_pose.position.x * 1000.0,
                actual_pose.position.y * 1000.0,
                actual_pose.position.z * 1000.0,
            ]
            if math.dist(actual_xyz, [x_mm, y_mm, z_mm]) > 3.0:
                raise RuntimeError(
                    f"Cartesian execution ended outside 3 mm: {actual_xyz}"
                )

            return {
                "actual_mm": actual_xyz,
                "target_mm": [x_mm, y_mm, z_mm],
                "start_mm": [value * 1000.0 for value in start_xyz],
                "final_mm": [value * 1000.0 for value in final_xyz],
                "path_fraction": float(plan.fraction),
                "trajectory_points": len(joint_trajectory.points),
            }

        def set_output(self, pin, on):
            if not self.io_client.wait_for_service(timeout_sec=10):
                raise RuntimeError("UR SetIO service is unavailable.")

            req = SetIO.Request()
            req.fun = 1  # FUN_SET_DIGITAL_OUT
            req.pin = int(pin)
            req.state = 1.0 if on else 0.0

            response = self.wait_future(
                self.io_client.call_async(req),
                timeout=10,
            )

            if not response.success:
                raise RuntimeError(
                    f"UR rejected digital output {pin}."
                )

        def pump_pulse(self, mode):
            if mode == "open":
                # Match the user's verified manual opening order:
                # DOUT 1 ON, then DOUT 2 ON, then DOUT 0 ON.
                self.set_output(1, True)
                self.set_output(2, True)
                self.set_output(0, True)

                time.sleep(PUMP_OPEN_SECONDS)

                # Release only DOUT 0. Keep DOUT 1 and 2 ON so the
                # gripper remains open during camera capture and approach.
                self.set_output(0, False)

                return {
                    "mode": "open",
                    "DOUT0": "OFF",
                    "DOUT1": "ON",
                    "DOUT2": "ON",
                    "duration_seconds": PUMP_OPEN_SECONDS,
                }

            elif mode == "vacuum_off":
                # At pickup, release the negative-pressure hold.
                self.set_output(1, False)
                self.set_output(2, False)

                return {
                    "mode": "vacuum_off",
                    "DOUT1": "OFF",
                    "DOUT2": "OFF",
                }

            elif mode == "grip":
                # Positive-pressure grip. This call blocks for 7.7 s,
                # so the robot remains at the pickup position throughout.
                self.set_output(0, True)
                try:
                    time.sleep(PUMP_GRIP_SECONDS)
                finally:
                    self.set_output(0, False)

                return {
                    "mode": "grip",
                    "DOUT0": "OFF",
                    "duration_seconds": PUMP_GRIP_SECONDS,
                }

            elif mode == "release":
                # Use the same pneumatic opening sequence that
                # previously WORKED during the bench test. The old instant
                # DOUT1/2 toggle was too brief to visibly open the fingers.
                # Leave DOUT1/2 active for the operator to verify release.
                result = self.pump_pulse("open")
                return {"mode": "release", "opening_sequence": result,
                        "vacuum_hold": "ON until vacuum_off"}

            else:
                raise ValueError(
                    "Pump mode must be open, vacuum_off, grip, or release."
                )

        def all_outputs_off(self):
            errors = []

            for pin in (0, 1, 2):
                try:
                    self.set_output(pin, False)
                except Exception as exc:
                    errors.append(f"DOUT{pin}: {exc}")

            if errors:
                raise RuntimeError("; ".join(errors))

            return {"DOUT0_DOUT1_DOUT2": "OFF"}

        def process_command(self, message):
            command = message.get("command")

            if command == "status":
                joints, pose = self.current_pose()
                return {
                    "robot_program_running": self.program_running,
                    "tcp_mm": [
                        pose.position.x * 1000.0,
                        pose.position.y * 1000.0,
                        pose.position.z * 1000.0,
                    ],
                    "joint_names": list(joints.name),
                    "joint_positions_deg": {
                        name: math.degrees(pos)
                        for name, pos in zip(joints.name, joints.position)
                    },
                }

            if command == "verify_start_home":
                return self.verify_start_home()

            if command == "move_to_approach_joint":
                return self.move_to_approach_joint(
                    float(message["x_mm"]), float(message["y_mm"])
                )

            if command == "return_home_joints":
                return self.return_to_home_joints()

            if command == "move":
                return self.move_to_xyz(
                    float(message["x_mm"]),
                    float(message["y_mm"]),
                    float(message["z_mm"]),
                )

            if command == "pump":
                self.pump_touched = True
                return self.pump_pulse(str(message["mode"]))

            if command == "all_outputs_off":
                return self.all_outputs_off()

            if command == "shutdown":
                return {"shutdown": True}

            raise ValueError(f"Unknown worker command: {command}")

    rclpy.init()
    node = WorkerNode()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            try:
                message = json.loads(line)
                data = node.process_command(message)
                print(
                    json.dumps({"ok": True, "data": data}),
                    flush=True,
                )

                if message.get("command") == "shutdown":
                    break

            except Exception as exc:
                print(
                    json.dumps({"ok": False, "error": str(exc)}),
                    flush=True,
                )

    finally:
        if node.pump_touched:
            try:
                node.all_outputs_off()
            except Exception:
                pass

        node.destroy_node()
        rclpy.shutdown()


# ---------------------------------------------------------------------------
# HOST: AUTOMATED PICKUP / DROP-OFF SEQUENCE
# ---------------------------------------------------------------------------


NO_PROMPTS = False
# This is intentionally not inferred from the image center. The camera-to-
# gripper reference must be measured at the SECOND_IMAGE_Z_MM height.
# Original peach script aligned the fruit to the image midpoint.
# This assumes the same gripper optical-axis registration at the lower height.
# That registration has NOT been independently measured; runtime feedback
# checks can detect divergence but cannot prove a safe grip.


def require_phrase(prompt, phrase):
    print("\n" + prompt)
    if NO_PROMPTS:
        print("[NO-KEYBOARD DRY RUN] Stage checks remain enabled; no input requested.")
        return
    answer = input(f"Type {phrase} to continue (else cancel): ").strip()
    if answer != phrase:
        raise RuntimeError("Operator cancelled before next stage")


def in_workspace(cv2, np, x, y):
    return cv2.pointPolygonTest(
        np.asarray(WORKSPACE_POLYGON, dtype=np.float32),
        (float(x), float(y)), False
    ) >= 0


def test_open_fingers_camera():
    """Stationary hardware test: pump-open first, then capture camera image.

    This is intentionally distinct from plain localization-only mode, which
    NEVER activates the pump. No robot motion commands are issued.
    """
    print("\\n=== FINGER OPEN / CAMERA TEST — ROBOT STATIONARY ===")
    print("This WILL activate pneumatic outputs DOUT 0/1/2.")
    print("It will NOT move the arm.")
    robot = DockerRobot(Path(__file__).resolve())
    try:
        status = robot.status()
        print("External Control:", status["robot_program_running"])
        print("Live TCP (mm):", status["tcp_mm"])
        print("HOME check:", robot.request({"command": "verify_start_home"}))
        if math.dist(status["tcp_mm"], EXPECTED_HOME_FK_MM) > HOME_FK_TOLERANCE_MM:
            raise RuntimeError("Not at verified HOME. No pneumatic test started.")
        print("Applying verified negative-pressure opening sequence...")
        print("PUMP OPEN:", robot.pump("open"))
        print("Holding opening outputs ON; settling for 2 seconds...")
        time.sleep(2.0)
        print("Capturing camera image while fingers are commanded open...")
        image_path = capture_image("fingers_open_camera_test")
        print("PHOTO:", image_path)
        print("Inspect PHOTO to confirm the fingers actually moved out of view.")
    finally:
        try:
            print("OUTPUTS OFF:", robot.request({"command": "all_outputs_off"}))
        except Exception as exc:
            print("WARNING: Could not confirm outputs OFF:", exc)
            print("Verify DOUT 0/1/2 on the UR teach pendant.")
        robot.close(pump_enabled=True)


def run_automation(localization_only=True, enable_pump=False):
    vision = load_vision()
    cv2, np, model, kmat, dist, Hinv, coeff = vision

    if localization_only:
        print("\n=== APPLE-ONLY YOLO LOCALIZATION — NO MOTION ===")
        point = detect_apple("check_localization", *vision)
        print("Target base XY:", point["robot_x"], point["robot_y"])
        print("No ROS, pump, or robot movement commanded.")
        return

    print("\nWARNING — SUPERVISED INTEGRATION MODE")
    if NO_PROMPTS:
        print("NO-KEYBOARD SUPERVISED MODE — operator must remain present")
    print("Nine movement points passed, but camera localization, lower-picture")
    print("centering, drop-off and pneumatic timing have not passed as a")
    print("complete autonomous sequence. Real-world clearance must be checked.")
    print("Do not run with people inside the robot's working envelope.")
    print("Iterative second-image XY feedback enabled; visual gripper center not independently verified.")
    print("Pump output control:", "ENABLED" if enable_pump else "DISABLED")
    require_phrase("Verify clearance, E-stop, External Control program, camera pose.",
                   "I VERIFIED THE ROBOT")

    robot = DockerRobot(Path(__file__).resolve())
    try:
        status = robot.status()
        print("\n=== LIVE STATUS ===")
        print("External Control:", status["robot_program_running"])
        print("Position:", status["tcp_mm"])
        print("Joint angles:", status["joint_positions_deg"])
        print("HOME check:", robot.request({"command": "verify_start_home"}))
        home = status["tcp_mm"]
        if math.dist(home, EXPECTED_HOME_FK_MM) > HOME_FK_TOLERANCE_MM:
            raise RuntimeError("Robot not at validated HOME")

        # Open fingers BEFORE the first image, while stationary at HOME.
        # This uses the previously verified one-second pump opening routine.
        # During opening, DOUT 0 is pulsed and DOUT 1/2 remain active to
        # hold the fingers open. They are turned off before gripping.
        if enable_pump:
            require_phrase(
                "Confirm documented DOUT 0/1/2 pump wiring and positive/negative "
                "pressure actuation. Fingers must have clearance at HOME.",
                "PUMP WIRING VERIFIED"
            )
            print("\n=== OPEN FINGERS BEFORE FIRST PHOTO ===")
            print("PUMP OPEN:", robot.pump("open"))
            print("Holding negative-pressure outputs and settling fingers for 2 seconds...")
            time.sleep(2.0)

        # The current camera-to-robot affine model is only valid with
        # the original reference camera pose. Its independent validation
        # is not established for the full new pickup workspace.
        print("\n=== FIRST PHOTO AT HOME ===")
        first = detect_apple("home_detection", *vision)
        target_x, target_y = first["robot_x"], first["robot_y"]
        if not in_workspace(cv2, np, target_x, target_y):
            raise RuntimeError("Target outside revised workspace")
        print("Predicted pickup XY (mm):", round(target_x, 2), round(target_y, 2))
        require_phrase(
            "Independently confirm predicted XY against a physical marker/robot "
            "reference before any motion. Do not trust YOLO detection alone.",
            "TARGET XY VERIFIED"
        )
        require_phrase(
            f"Stage 1: HOME to X={target_x:.2f}, Y={target_y:.2f}, "
            f"Z={APPROACH_Z_MM:.2f}. Collision-aware joint-space path; "
            "clear hose and gripper sweep.", "START APPROACH"
        )
        print(robot.move_to_approach_joint(target_x, target_y))

        require_phrase(
            f"Stage 2: vertical descent from {APPROACH_Z_MM} to "
            f"second-photo Z={SECOND_IMAGE_Z_MM}. Confirm table clearance.",
            "START SECOND PHOTO"
        )
        print(robot.move(target_x, target_y, SECOND_IMAGE_Z_MM))

        # Original peach feedback controller, used at the apple second-photo Z.
        # The homography is reused as a LOCAL differential map only.
        # Each correction is constrained and must reduce measured offset.
        # A physical gripper-center offset is not known; image midpoint is
        # retained from the original code as an ASSUMPTION, not a verified fact.
        print("\n=== SECOND PHOTO / ITERATIVE APPLE SELF-ALIGNMENT ===")
        _, _, ref_rx, ref_ry = pixel_to_robot_xy(
            ALIGN_REFERENCE_PIXEL[0], ALIGN_REFERENCE_PIXEL[1],
            cv2, np, kmat, dist, Hinv, coeff
        )
        aligned = False
        previous_error_mm = None
        for correction_index in range(MAX_ALIGNMENT_CORRECTIONS + 1):
            second = detect_apple(
                f"lower_image_alignment_{correction_index+1}", *vision,
                check_workspace=False
            )
            confidence = float(second["confidence"])
            if (confidence < MIN_SECOND_IMAGE_CONFIDENCE and
                second.get("detection_source") != "opencv_two_frame_yolo_weak_agreement"):
                raise RuntimeError(
                    f"HALT: second-image YOLO apple confidence {confidence:.3f} "
                    f"below {MIN_SECOND_IMAGE_CONFIDENCE:.2f}; no pickup commanded."
                )
            raw_dx = float(second["robot_x"] - ref_rx)
            raw_dy = float(second["robot_y"] - ref_ry)
            error_mm = math.hypot(raw_dx, raw_dy)
            pixel_dx = second["pixel_x"] - ALIGN_REFERENCE_PIXEL[0]
            pixel_dy = second["pixel_y"] - ALIGN_REFERENCE_PIXEL[1]
            print(
                f"Alignment {correction_index+1}: error={error_mm:.2f} mm, "
                f"px=({pixel_dx:+.1f},{pixel_dy:+.1f}), "
                f"confidence={confidence:.3f}"
            )
            if previous_error_mm is not None and error_mm > (
                previous_error_mm + ALIGN_MIN_IMPROVEMENT_MM
            ):
                raise RuntimeError(
                    "HALT: visual error increased after the last XY correction; "
                    "direction/scale may be incorrect. No pickup commanded."
                )
            if error_mm <= ALIGN_TOLERANCE_MM:
                aligned = True
                break
            if correction_index >= MAX_ALIGNMENT_CORRECTIONS:
                break
            if error_mm < 0.5:
                raise RuntimeError("Invalid tiny correction magnitude; stopping")
            scale = min(
                ALIGN_CORRECTION_GAIN, ALIGN_MAX_STEP_MM / error_mm
            )
            dx_mm = raw_dx * scale
            dy_mm = raw_dy * scale
            live_x, live_y, live_z = robot.status()["tcp_mm"]
            if abs(live_z - SECOND_IMAGE_Z_MM) > 10.0:
                raise RuntimeError("HALT: TCP no longer at second-photo height")
            new_x = live_x + dx_mm
            new_y = live_y + dy_mm
            if not in_workspace(cv2, np, new_x, new_y):
                raise RuntimeError(
                    "HALT: alignment move leaves permitted pickup polygon"
                )
            print(
                f"Automatic XY adjustment {correction_index+1}: "
                f"dX={dx_mm:+.2f}, dY={dy_mm:+.2f} mm "
                f"at Z={SECOND_IMAGE_Z_MM:.2f} mm"
            )
            # Respect the worker's proven motion envelope: horizontal
            # movements occur ONLY near Z=600 mm. Do not relax the worker's
            # restriction to allow XY motion close to the apple/table.
            #
            # One centering iteration:
            #   1) lift vertically at the current XY to Z=600,
            #   2) transfer horizontally at Z=600 to corrected XY,
            #   3) descend vertically at corrected XY to Z=484.95,
            #   4) take the next image at the top of the loop.
            #
            # Every segment uses the existing collision-aware MoveIt
            # service, trajectory checks, and live-state checks.
            print("ALIGNMENT LIFT: vertical rise to approach height")
            print(robot.move(live_x, live_y, APPROACH_Z_MM))
            print("ALIGNMENT XY: horizontal transfer at approach height")
            print(robot.move(new_x, new_y, APPROACH_Z_MM))
            print("ALIGNMENT DESCENT: return to second-photo height")
            print(robot.move(new_x, new_y, SECOND_IMAGE_Z_MM))
            previous_error_mm = error_mm
        if not aligned:
            raise RuntimeError(
                f"HALT: apple failed to converge within {ALIGN_TOLERANCE_MM:.1f} mm "
                f"after {MAX_ALIGNMENT_CORRECTIONS} corrections; no pickup"
            )
        # Re-read actual TCP XY after the last feedback correction. All later
        # pickup moves MUST use these updated coordinates.
        target_x, target_y, corrected_z = robot.status()["tcp_mm"]
        if abs(corrected_z - SECOND_IMAGE_Z_MM) > 10.0:
            raise RuntimeError("HALT: invalid Z after visual alignment")
        print(f"Visual alignment finished at TCP ({target_x:.2f}, {target_y:.2f}) mm")

        require_phrase(
            f"Stage 3: straight Cartesian descent to Z={PICKUP_Z_MM}. "
            "Check fruit, gripper, table, hoses, full tool sweep.",
            "START PICKUP DESCENT"
        )
        print(robot.move(target_x, target_y, PICKUP_Z_MM))

        if enable_pump:
            require_phrase("Grip at verified pickup height?", "GRIP")
            robot.pump("vacuum_off")
            robot.pump("grip")
        else:
            print("Pump disabled; this is a no-grip movement check.")

        require_phrase(
            f"Stage 4: retract vertically to Z={SECOND_IMAGE_Z_MM} "
            f"and then Z={APPROACH_Z_MM}.", "START RETRACT"
        )
        print(robot.move(target_x, target_y, SECOND_IMAGE_Z_MM))
        print(robot.move(target_x, target_y, APPROACH_Z_MM))

        # Transfer directly between approach points at constant Z=600 mm.
        # This is a NEW trajectory (the earlier successful tests went through
        # HOME) and must be rehearsed WITHOUT an apple before a loaded run.
        # The worker requires a complete collision-checked Cartesian plan,
        # verifies the horizontal path envelope, and checks the live start.
        require_phrase(
            "Stage 5: Verify secure grip (if carrying an apple) and verify "
            "the DIRECT pickup-to-drop-off transfer corridor, fruit, hoses "
            "and gripper clearance. This direct path has NOT been physically "
            "tested. Rehearse it without a fruit first.",
            "DIRECT TRANSFER CLEAR"
        )
        require_phrase(
            f"Stage 5: DIRECT TRANSFER at Z={APPROACH_Z_MM:.2f} mm to "
            f"drop-off X={DROPOFF_X_MM:.2f}, Y={DROPOFF_Y_MM:.2f}; "
            "NO intermediate HOME. Confirm supervision and E-stop access.",
            "START DIRECT DROPOFF TRANSFER"
        )
        print(robot.move(DROPOFF_X_MM, DROPOFF_Y_MM, APPROACH_Z_MM))

        require_phrase(
            f"Stage 7: Vertical descent at drop-off from Z={APPROACH_Z_MM:.2f} "
            f"to Z={DROPOFF_Z_MM:.2f} mm. Verify the carried fruit will "
            "not strike the table, bin, or gripper fixture.",
            "START DROPOFF DESCENT"
        )
        print(robot.move(DROPOFF_X_MM, DROPOFF_Y_MM, DROPOFF_Z_MM))

        if enable_pump:
            require_phrase(
                "Stage 8: Release the apple at the drop-off height. "
                "Confirm bin position and safe fruit clearance.",
                "RELEASE APPLE"
            )
            print("PUMP RELEASE:", robot.pump("release"))
            # Pressure switching is not a fruit-release sensor. The operator
            # must observe release; no-keyboard mode does not verify it.
            require_phrase(
                "Confirm apple is fully free of all fingers and drop-off "
                "support is stable. Do not retract if fruit is attached.",
                "APPLE RELEASED"
            )
            print("VACUUM OFF:", robot.pump("vacuum_off"))
        else:
            require_phrase(
                "Pump disabled; confirm gripper clear before retracting.",
                "CLEAR TO RETRACT"
            )

        require_phrase(
            f"Stage 9: Vertical retract at drop-off to "
            f"Z={APPROACH_Z_MM:.2f} mm.",
            "START DROPOFF RETRACT"
        )
        print(robot.move(DROPOFF_X_MM, DROPOFF_Y_MM, APPROACH_Z_MM))

        require_phrase(
            "Stage 10: Return from drop-off approach to validated HOME "
            "joint angles. Verify the full joint and hose sweep.",
            "START FINAL HOME RETURN"
        )
        print(robot.return_home_joints())
        print("\n=== SUPERVISED FULL PICKUP / DROP-OFF CYCLE COMPLETE ===")
        print("Verify final robot pose, apple placement, gripper and pump outputs.")
    finally:
        if enable_pump:
            try:
                robot.request({"command": "all_outputs_off"})
            except Exception as exc:
                print("WARNING: Failed to verify outputs OFF:", exc)
        # Worker also attempts outputs-off on exit; ensure service is available.
        robot.close(pump_enabled=enable_pump)


def main():
    global NO_PROMPTS
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-prompts", action="store_true",
        help="No-keyboard supervised cycle with bounded iterative second-photo alignment."
    )
    parser.add_argument(
        "--test-open-camera", action="store_true",
        help="Verify HOME, actuate fingers open, wait, capture image, shut outputs OFF. No robot movement."
    )
    parser.add_argument("--ros-worker", action="store_true")
    parser.add_argument(
        "--execute-full", action="store_true",
        help="Supervised pickup and drop-off with bounded iterative camera XY correction."
    )
    parser.add_argument(
        "--enable-pump", action="store_true",
        help="Enable old DOUT pump routine after explicit hardware verification."
    )
    parser.add_argument(
        "--check-config", action="store_true",
        help="Print configurations without moving robot, capturing images or pumping."
    )
    args = parser.parse_args()
    NO_PROMPTS = bool(args.no_prompts)
    if args.no_prompts and not args.execute_full:
        parser.error("--no-prompts requires --execute-full")

    if args.ros_worker:
        ros_worker_main()
    elif args.check_config:
        check_config()
    elif args.test_open_camera:
        if args.execute_full or args.enable_pump or args.no_prompts:
            parser.error("--test-open-camera must be used alone")
        test_open_fingers_camera()
    elif args.enable_pump and not args.execute_full:
        parser.error("--enable-pump requires --execute-full")
    else:
        run_automation(
            localization_only=not args.execute_full,
            enable_pump=args.enable_pump,
        )


if __name__ == "__main__":
    main()
