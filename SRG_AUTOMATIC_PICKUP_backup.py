#!/usr/bin/env python3
"""
SRG_AUTOMATIC_PICKUP.py

Single-file SRG automation for the Raspberry Pi host + ROS 2 Docker container.

HOST SIDE:
  - Captures images with rpicam-still.
  - Runs YOLO and the existing camera/workspace + 17-point robot affine calibration.
  - Checks the peach against the saved pickup workspace polygon.
  - Orchestrates the robot worker inside the running ur_ros2 container.

CONTAINER WORKER:
  - Uses ROS 2 Jazzy, MoveIt Cartesian planning/execution, and UR SetIO.

Run on the Raspberry Pi HOST (not inside the Docker shell):
    source ~/peach_env/bin/activate
    python3 ~/SRG_AUTOMATIC_PICKUP.py

IMPORTANT:
  - The saved drop-off position is used automatically (UR base frame, mm).
  - New: start must match photograph within 3 degrees on every joint.
  - New: final return is a collision-checked JOINT-SPACE MoveIt plan to
    the same six angles, NOT just a Cartesian XYZ return.
  - This pose is NOT validated as safe or reachable in your installed model;
    dry-run in RViz and verify hardware, joint limits and clearances.
  - Verify all three Z heights and the saved drop-off position before starting.
  - The second camera image is used for iterative visual alignment. Up to five
    small X/Y correction moves are allowed at approach height. Each correction
    uses the relative pixel-to-world mapping from the calibrated image plane;
    the camera must keep the same orientation and height as calibration.
  - MoveIt FK and Cartesian goals use the UR "base" frame. The camera-to-robot
    affine output and saved drop-off coordinates must also be in that frame.
  - The archived affine calibration reports RMSE about 5.97 mm and uses all
    17 points as fit points (no independent validation points). Treat the
    resulting target as preliminary and verify clearance before a real pick.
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

MODEL_CANDIDATES = [
    HOME / "Desktop/peach_apple_detector_v10_best.pt",
    HOME / "Downloads/peach_apple_detector_v10_best.pt",
]

WORKSPACE_CAL = HOME / "workspace_calibration.npz"
ROBOT_CAL = HOME / "camera_to_robot_affine_ROTATED_7POINT_TEST_ONLY.npz"

# These match the dimensions stored in workspace_calibration.npz.
IMAGE_WIDTH = 2048
IMAGE_HEIGHT = 1152

YOLO_CONFIDENCE = 0.70
YOLO_IMAGE_SIZE = 1280

OUTPUT_DIR = HOME / "srg_automation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# Visual alignment settings. The camera must retain its calibrated orientation
# and height while the robot makes horizontal corrections at APPROACH_Z_MM.
ALIGN_REFERENCE_PIXEL = (IMAGE_WIDTH / 2.0, IMAGE_HEIGHT / 2.0)
ALIGN_TOLERANCE_MM = 15.0
MAX_ALIGNMENT_CORRECTIONS = 5
ALIGN_CORRECTION_GAIN = 0.75
ALIGN_MAX_STEP_MM = 15.0

# Z values recovered from the SRG working plan. Confirm these against the
# actual robot setup and table clearance before allowing motion.
APPROACH_Z_MM = 682.97

# Measured home references for the same six joint angles.
# Base View on PolyScope displays the configured TCP; MoveIt FK uses tool0.
# These Z values need NOT agree because they refer to different tool frames.
# These are previously reported pendant Base View (configured TCP) values.
# Only Z=683.28 was reconfirmed at the latest joint pose. The other values
# must be checked on the pendant before treating them as that pose's TCP.
PENDANT_BASE_VIEW_REFERENCE = {
    "X_mm": -123.29, "Y_mm": 572.61, "Z_mm": 683.28,
    "RX_rad": 1.719, "RY_rad": 3.577, "RZ_rad": 0.985,
}

# Independently measured MoveIt /compute_fk pose for the saved six joints.
# IMPORTANT: This is the UR 'tool0' frame, NOT the configured pendant TCP.
MOVEIT_TOOL0_HOME_XYZ_MM = (-121.36115846, 573.38182566, 681.35042568)
MOVEIT_TOOL0_HOME_QUAT_XYZW = (
    0.7718622524, 0.3794022053, 0.4568478893, -0.2270960941
)
HOME_TOOL0_XYZ_TOLERANCE_MM = 5.0
HOME_TOOL0_ORIENTATION_TOLERANCE_DEG = 5.0
PRE_PICK_Z_MM = 484.95
PICKUP_Z_MM = 161.81

# Saved automatic drop-off position in the UR7e BASE frame (millimeters).
DROPOFF_X_MM = -478.67
DROPOFF_Y_MM = 546.15
DROPOFF_Z_MM = 161.81

# Docker / ROS 2
CONTAINER_NAME = "ur_ros2"
CONTAINER_SCRIPT = "/root/SRG_AUTOMATIC_PICKUP.py"

# Pickup polygon from the latest peach_robot_localization.py.
# Coordinates are UR7e base X/Y in millimeters.
WORKSPACE_POLYGON = [
    [-397.95, 731.69],
    [-43.27, 731.69],
    [-17.64, 341.68],
    [-372.32, 341.68],
]

# MoveIt settings retained from the working Cartesian movement program.
MOVE_GROUP = "ur_manipulator"
FK_LINK = "tool0"
BASE_FRAME = "base"
CARTESIAN_MAX_STEP_M = 0.005
MAX_CARTESIAN_SPEED_M_S = 0.02
VELOCITY_SCALING = 0.10
ACCELERATION_SCALING = 0.10

# Joint-space HOME based on the UR teach pendant photo (degrees).
# This is BOTH the required starting configuration and final return target.
# IMPORTANT: The photo cannot establish whether real hardware or simulation
# was selected. Confirm on real robot and check MoveIt joint-limit settings.
HOME_JOINT_DEG = {
    "shoulder_pan_joint": 123.57,    # Base
    "shoulder_lift_joint": -96.73,  # Shoulder
    "elbow_joint": -69.49,          # Elbow
    "wrist_1_joint": 287.06,        # Wrist 1
    "wrist_2_joint": 33.94,         # Wrist 2
    "wrist_3_joint": -35.49,        # Wrist 3
}
START_JOINT_TOLERANCE_DEG = 3.0
FINAL_JOINT_TOLERANCE_DEG = 1.5

# Pump timings and sequence confirmed by the user:
# OPEN: DOUT 1 ON, then DOUT 2 ON, then DOUT 0 ON;
#       hold all three for 1.0 s, then DOUT 0 OFF while
#       DOUT 1 + 2 remain ON to maintain negative pressure.
# VACUUM_OFF: at pickup, switch DOUT 1 + 2 OFF.
# GRIP: DOUT 0 ON for 7.7 s, then OFF.
# RELEASE: momentary DOUT 1 + 2 ON, then OFF.
PUMP_OPEN_SECONDS = 1.0
PUMP_GRIP_SECONDS = 7.7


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


def detect_peach(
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

    result = model.predict(
        source=image,
        imgsz=YOLO_IMAGE_SIZE,
        conf=YOLO_CONFIDENCE,
        verbose=False,
        device="cpu",
    )[0]

    peach_boxes = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = str(model.names[class_id]).lower()

        if class_name == "peach":
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            peach_boxes.append((confidence, x1, y1, x2, y2))

    if not peach_boxes:
        raise RuntimeError("YOLO did not detect a peach. No robot motion.")

    confidence, x1, y1, x2, y2 = max(
        peach_boxes, key=lambda item: item[0]
    )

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
        f"Peach confidence: {confidence:.3f}",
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

    print("\n=== PEACH LOCALIZATION ===")
    print(f"Confidence: {confidence:.3f}")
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
            "Peach is outside the permitted pickup polygon."
        )

    return {
        "pixel_x": center_x,
        "pixel_y": center_y,
        "confidence": confidence,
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

    def return_home_joints(self):
        return self.request({"command": "return_home_joints"})

    def pump(self, mode):
        return self.request({"command": "pump", "mode": mode})

    def status(self):
        return self.request({"command": "status"})

    def close(self):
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
    from moveit_msgs.srv import GetPositionFK, GetCartesianPath, GetMotionPlan
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.action import ExecuteTrajectory
    from ur_msgs.srv import SetIO

    class WorkerNode(Node):
        def __init__(self):
            super().__init__("srg_automatic_pickup_worker")

            self.joints = None
            self.joint_time = None
            self.program_running = None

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
            req = GetPositionFK.Request()
            req.header.frame_id = BASE_FRAME
            req.fk_link_names = [FK_LINK]
            req.robot_state.joint_state.name = list(names)
            req.robot_state.joint_state.position = list(positions)

            result = self.wait_future(
                self.fk_client.call_async(req)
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
            # Preserve unwrapped joint angles: 287 degrees is not silently
            # replaced with -73 degrees, even though these share a rotation.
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
                    "Robot is NOT at photographed starting joint pose. "
                    "Differences in degrees (measured minus target): "
                    f"{errors}. Set pose using teach pendant and verify "
                    "simulation/real joint feedback. No automatic homing issued."
                )
            return {"within_start_tolerance": True,
                    "joint_differences_deg": differences}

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
            plan_req.max_velocity_scaling_factor = VELOCITY_SCALING
            plan_req.max_acceleration_scaling_factor = ACCELERATION_SCALING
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

            return {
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
                # Momentary release command; no timed hold was specified.
                self.set_output(1, True)
                self.set_output(2, True)
                self.set_output(2, False)
                self.set_output(1, False)

                return {
                    "mode": "release",
                    "DOUT1": "OFF",
                    "DOUT2": "OFF",
                    "duration": "momentary",
                }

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
                    "tool0_quat_xyzw": [
                        pose.orientation.x, pose.orientation.y,
                        pose.orientation.z, pose.orientation.w,
                    ],
                    "joint_positions_deg": {
                        name: math.degrees(pos)
                        for name, pos in zip(joints.name, joints.position)
                    },
                }

            if command == "verify_start_home":
                return self.verify_start_home()

            if command == "return_home_joints":
                return self.return_to_home_joints()

            if command == "move":
                return self.move_to_xyz(
                    float(message["x_mm"]),
                    float(message["y_mm"]),
                    float(message["z_mm"]),
                )

            if command == "pump":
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
        try:
            node.all_outputs_off()
        except Exception:
            pass

        node.destroy_node()
        rclpy.shutdown()


# ---------------------------------------------------------------------------
# HOST: AUTOMATED PICKUP / DROP-OFF SEQUENCE
# ---------------------------------------------------------------------------


def run_automation(localization_only=False):
    if localization_only:
        (
            cv2, np, model, camera_matrix, distortion,
            inverse_homography, coefficients
        ) = load_vision()
        print("\\n=== ROTATED 7-POINT LOCALIZATION TEST (NO ROBOT MOTION) ===")
        point = detect_peach(
            "rotated_calibration_check", cv2, np, model,
            camera_matrix, distortion, inverse_homography, coefficients
        )
        print(
            f"Predicted peach UR7e base XY (mm): "
            f"{point['robot_x']:.2f}, {point['robot_y']:.2f}"
        )
        print("No ROS commands, pump actions or robot movements issued.")
        return

    (
        cv2, np, model, camera_matrix, distortion,
        inverse_homography, coefficients
    ) = load_vision()

    print(
        "\\nWARNING: Full robot motion requested using a preliminary 7-point "
        "calibration. Only one independent validation point has been checked. "
        "Make sure the camera reference pose, fixed crosshair, TCP, table "
        "clearance, direction of X/Y correction, and emergency-stop access "
        "have been verified on the real system."
    )
    # Single confirmation, before opening pump, connecting worker, or moving.
    confirmation = input("\nType START to begin the automated sequence: ").strip()
    if confirmation != "START":
        print("Cancelled. No pump or robot movement commanded.")
        return

    robot = DockerRobot(Path(__file__).resolve())

    try:
        print("\n=== CHECKING UR7e ===")
        status = robot.status()

        print("External Control:", status["robot_program_running"])
        print("Current TCP in UR base frame (mm):", status["tcp_mm"])

        # Refuse to begin if the actual ROS joint states do not match the
        # photographed pose. We do NOT command automatic movement to home.
        print("\n=== VERIFYING PHOTOGRAPHED HOME JOINT CONFIGURATION ===")
        print("Desired joint angles (deg):", HOME_JOINT_DEG)
        print("ROS measured angles (deg):", status["joint_positions_deg"])
        print("Joint verification:", robot.request({"command": "verify_start_home"}))
        home_x, home_y, home_z = status["tcp_mm"]
        print("\n=== HOME POSE CHECK: MOVEIT tool0 vs RECORDED FK ===")
        observed_xyz = (home_x, home_y, home_z)
        errors_xyz = [
            actual - expected for actual, expected in zip(
                observed_xyz, MOVEIT_TOOL0_HOME_XYZ_MM
            )
        ]
        print("MoveIt tool0 reference XYZ (mm):", MOVEIT_TOOL0_HOME_XYZ_MM)
        print("MoveIt tool0 current XYZ (mm):", tuple(round(v, 2) for v in observed_xyz))
        print("Tool0 XYZ differences (mm):", tuple(round(v, 2) for v in errors_xyz))

        measured_q = status["tool0_quat_xyzw"]
        expected_q = MOVEIT_TOOL0_HOME_QUAT_XYZW
        qnorm = math.sqrt(sum(v * v for v in measured_q))
        en = math.sqrt(sum(v * v for v in expected_q))
        if qnorm < 1e-8 or en < 1e-8:
            raise RuntimeError("Invalid tool0 orientation quaternion.")
        dot = abs(sum(a * b for a, b in zip(measured_q, expected_q)) / (qnorm * en))
        angle_difference_deg = math.degrees(2 * math.acos(min(1.0, max(0.0, dot))))
        print("Tool0 angular difference (deg):", round(angle_difference_deg, 2))

        print("\nRecorded pendant Base View configured TCP reference (NOT tool0):")
        print(PENDANT_BASE_VIEW_REFERENCE)
        print("Only pendant Z=683.28 mm was reconfirmed at this joint pose; "
              "X/Y/RX/RY/RZ are earlier references requiring direct pendant confirmation.")
        print("Different TCP offsets can make pendant Base View differ from tool0.")
        if any(abs(v) > HOME_TOOL0_XYZ_TOLERANCE_MM for v in errors_xyz):
            raise RuntimeError(
                "Current MoveIt tool0 XYZ does not match saved home FK within "
                f"{HOME_TOOL0_XYZ_TOLERANCE_MM:.1f} mm on each axis. "
                "Check actual joints, active frames and mounting. "
                "No pump or motion commands issued."
            )
        if angle_difference_deg > HOME_TOOL0_ORIENTATION_TOLERANCE_DEG:
            raise RuntimeError(
                "Current tool0 orientation differs from saved home FK by "
                f"{angle_difference_deg:.2f} degrees (limit "
                f"{HOME_TOOL0_ORIENTATION_TOLERANCE_DEG:.1f}). "
                "No pump or motion commands issued."
            )
        print("Home joint, tool0 XYZ and tool0 orientation checks passed.")

        # Open fingers BEFORE taking the first camera image.
        # Manual opening order: DOUT 1, then 2, then 0.
        # Hold all three for 1 second; then DOUT 0 turns OFF while
        # DOUT 1 + 2 stay ON during localization and approach.
        print("\n=== OPENING GRIPPER BEFORE CAMERA CAPTURE ===")
        robot.pump("open")
        print("Negative-pressure hold active: DOUT 1 + 2 ON.")

        print("\n=== FIRST CAMERA IMAGE / LOCALIZATION ===")
        first = detect_peach(
            "initial_peach", cv2, np, model,
            camera_matrix, distortion, inverse_homography, coefficients
        )

        target_x = first["robot_x"]
        target_y = first["robot_y"]

        # Use the saved drop-off position automatically.
        drop_x = DROPOFF_X_MM
        drop_y = DROPOFF_Y_MM
        drop_z = DROPOFF_Z_MM

        print("\n=== AUTOMATIC DROP-OFF LOCATION ===")
        print("UR base frame (mm):")
        print(f"  X: {drop_x:.2f}")
        print(f"  Y: {drop_y:.2f}")
        print(f"  Z: {drop_z:.2f}")

        print("\n=== REVIEW BEFORE START ===")
        print(
            f"Peach target XY: ({target_x:.2f}, {target_y:.2f}) mm"
        )
        print(f"Approach Z:      {APPROACH_Z_MM:.2f} mm")
        print(f"Pre-pick Z:      {PRE_PICK_Z_MM:.2f} mm")
        print(f"Pickup Z:        {PICKUP_Z_MM:.2f} mm")
        print(
            f"Drop-off XYZ:    "
            f"({drop_x:.2f}, {drop_y:.2f}, {drop_z:.2f}) mm"
        )
        print(
            f"Return TCP XYZ:  "
            f"({home_x:.2f}, {home_y:.2f}, {home_z:.2f}) mm"
        )
        print(
            f"Visual alignment: up to {MAX_ALIGNMENT_CORRECTIONS} corrections; "
            f"tolerance: {ALIGN_TOLERANCE_MM:.1f} mm; "
            f"max step: {ALIGN_MAX_STEP_MM:.1f} mm"
        )

        print("\nBefore starting, verify:")
        print("  - The UR7e is in AUTOMATIC mode.")
        print("  - External Control is running on the teach pendant.")
        print("  - The gripper and pump tubing are connected.")
        print("  - The table and robot path are clear.")
        print("  - The pickup, approach, and saved drop-off heights are safe.")
        print("  - The camera is at the pose used for its calibration.")
        print("  - Camera calibration coordinates are expressed in UR base frame.")

        # 1. Move vertically to approach height at current XY.
        print("\n[1/10] Moving vertically to approach height.")
        robot.move(home_x, home_y, APPROACH_Z_MM)

        # 2. Move horizontally above the detected peach. Negative pressure
        # remains active because DOUT 1 + 2 have not been switched off.
        print("\n[2/10] Moving above peach at approach height.")
        robot.move(target_x, target_y, APPROACH_Z_MM)

        # 3. Iteratively center the peach under the camera/gripper reference.
        # The affine transform's translation cancels when subtracting the
        # peach and reference pixel mappings, leaving a relative XY correction.
        # This assumes the camera keeps the calibrated orientation and height.
        print("\n[3/10] Checking visual alignment (up to 5 corrections).")
        _, _, reference_robot_x, reference_robot_y = pixel_to_robot_xy(
            ALIGN_REFERENCE_PIXEL[0], ALIGN_REFERENCE_PIXEL[1],
            cv2, np, camera_matrix, distortion,
            inverse_homography, coefficients
        )

        aligned = False
        for correction_index in range(MAX_ALIGNMENT_CORRECTIONS + 1):
            second = detect_peach(
                f"approach_alignment_{correction_index + 1}",
                cv2, np, model, camera_matrix, distortion,
                inverse_homography, coefficients,
                check_workspace=False,
            )

            pixel_dx = second["pixel_x"] - ALIGN_REFERENCE_PIXEL[0]
            pixel_dy = second["pixel_y"] - ALIGN_REFERENCE_PIXEL[1]
            pixel_error = math.hypot(pixel_dx, pixel_dy)

            # Convert the peach-to-crosshair offset into physical millimeters
            # using the calibrated image-to-robot mapping. Alignment acceptance
            # is based on this XY distance, not on a fixed pixel count.
            raw_dx = second["robot_x"] - reference_robot_x
            raw_dy = second["robot_y"] - reference_robot_y
            raw_distance = math.hypot(raw_dx, raw_dy)

            print(
                f"Alignment check {correction_index + 1}: "
                f"{raw_distance:.2f} mm from center "
                f"(tolerance {ALIGN_TOLERANCE_MM:.1f} mm; "
                f"pixel offset {pixel_error:.1f} px)."
            )

            if raw_distance <= ALIGN_TOLERANCE_MM:
                aligned = True
                print("Peach is centered within the millimeter tolerance.")
                break

            if correction_index >= MAX_ALIGNMENT_CORRECTIONS:
                break
            if raw_distance < 0.5:
                raise RuntimeError(
                    "Pixel error is outside tolerance, but calibrated XY "
                    "correction is too small to use safely. No descent issued."
                )

            # Apply a conservative 0.75 gain and cap each correction at 15 mm.
            correction_scale = min(
                ALIGN_CORRECTION_GAIN,
                ALIGN_MAX_STEP_MM / raw_distance,
            )
            correction_x = raw_dx * correction_scale
            correction_y = raw_dy * correction_scale

            current_status = robot.status()
            current_x, current_y, current_z = current_status["tcp_mm"]
            if abs(current_z - APPROACH_Z_MM) > 30.0:
                raise RuntimeError(
                    f"Robot TCP Z ({current_z:.1f} mm) is not near the "
                    "approach height. Alignment correction cancelled."
                )

            next_x = current_x + correction_x
            next_y = current_y + correction_y

            correction_inside_workspace = cv2.pointPolygonTest(
                np.asarray(WORKSPACE_POLYGON, dtype=np.float32),
                (float(next_x), float(next_y)),
                False,
            ) >= 0
            if not correction_inside_workspace:
                raise RuntimeError(
                    "Proposed alignment correction would move the TCP "
                    "outside the defined pickup workspace. Correction "
                    "cancelled; no descent or grip command was issued."
                )

            print(
                f"Applying correction {correction_index + 1}/"
                f"{MAX_ALIGNMENT_CORRECTIONS}: "
                f"dX={correction_x:+.2f} mm, "
                f"dY={correction_y:+.2f} mm; "
                f"step={math.hypot(correction_x, correction_y):.2f} mm."
            )
            robot.move(next_x, next_y, APPROACH_Z_MM)

        if not aligned:
            raise RuntimeError(
                f"Peach did not reach the {ALIGN_TOLERANCE_MM:.1f}-mm "
                f"alignment tolerance after {MAX_ALIGNMENT_CORRECTIONS} "
                "correction moves. Robot remains at approach height; no "
                "descent or grip command was issued."
            )

        # Use the actual aligned TCP XY for all subsequent vertical moves.
        aligned_status = robot.status()
        target_x, target_y, aligned_z = aligned_status["tcp_mm"]
        if abs(aligned_z - APPROACH_Z_MM) > 30.0:
            raise RuntimeError(
                "Robot is not at the expected approach height after alignment. "
                "Pickup cancelled."
            )
        print(
            f"Aligned pickup TCP XY: ({target_x:.2f}, {target_y:.2f}) mm"
        )

        # 4. Descend to pre-pick height.
        print("\n[4/10] Descending to pre-pick height.")
        robot.move(target_x, target_y, PRE_PICK_Z_MM)

        # 5. Descend to pickup height.
        print("\n[5/10] Descending to pickup height.")
        robot.move(target_x, target_y, PICKUP_Z_MM)

        # 6. At pickup, release the negative-pressure hold by switching
        # DOUT 1 + 2 OFF, then apply positive pressure for 7.7 seconds.
        print("\n[6/10] Turning negative-pressure hold OFF at pickup.")
        robot.pump("vacuum_off")

        print("\n[7/10] Gripping peach: DOUT 0 for 7.7 seconds.")
        robot.pump("grip")
        print("Grip pulse complete; arm remained at pickup position.")

        # 8. Retract vertically before horizontal transfer.
        print("\n[8/10] Retracting vertically with peach.")
        robot.move(target_x, target_y, PRE_PICK_Z_MM)
        robot.move(target_x, target_y, APPROACH_Z_MM)

        # 9. Transfer to the saved automatic drop-off position.
        print("\n[9/10] Moving to saved drop-off location.")
        robot.move(drop_x, drop_y, APPROACH_Z_MM)
        robot.move(drop_x, drop_y, drop_z)

        print("Releasing peach: momentary DOUT 1 + 2.")
        robot.pump("release")

        print("Retracting from drop-off.")
        robot.move(drop_x, drop_y, APPROACH_Z_MM)

        # 10. Return via safe intermediate approach height, then plan
        # the final move in JOINT SPACE to guarantee the original arm pose.
        print("\n[10/10] Returning to photographed HOME joint configuration.")
        robot.move(home_x, home_y, APPROACH_Z_MM)
        print("Planning collision-checked joint-space return with MoveIt.")
        print(robot.return_home_joints())

        print("\n=== AUTOMATION SEQUENCE FINISHED ===")
        print("Inspect the peach and gripper before another cycle.")

    finally:
        try:
            print("\nSwitching DOUT 0, 1, and 2 OFF.")
            robot.request({"command": "all_outputs_off"})
        except Exception as exc:
            print(
                "WARNING: Could not confirm all pump outputs OFF:",
                exc
            )

        robot.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ros-worker", action="store_true")
    parser.add_argument(
        "--localization-only", action="store_true",
        help="Capture and localize peach without robot movement or pump actions."
    )
    args = parser.parse_args()

    if args.ros_worker:
        ros_worker_main()
    else:
        run_automation(localization_only=args.localization_only)


if __name__ == "__main__":
    main()
