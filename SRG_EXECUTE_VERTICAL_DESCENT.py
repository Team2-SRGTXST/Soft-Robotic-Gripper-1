#!/usr/bin/env python3
"""Supervised straight-down UR7e descent via MoveIt 2."""
import math
import subprocess
import sys
from pathlib import Path
from copy import deepcopy

TARGET_Z = 161.81
STEP_MM = 5.0
JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

def worker():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.action import ActionClient
    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import GetPositionFK, GetCartesianPath
    from moveit_msgs.action import ExecuteTrajectory

    rclpy.init()
    node = Node("srg_supervised_vertical_descent")
    latest = {"msg": None}

    def callback(msg):
        latest["msg"] = msg

    node.create_subscription(
        JointState, "/joint_states",
        callback, qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    cart = node.create_client(
        GetCartesianPath, "/compute_cartesian_path"
    )
    executor = ActionClient(
        node, ExecuteTrajectory, "/execute_trajectory"
    )

    def call(client, req, timeout=60):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done() or future.result() is None:
            raise RuntimeError("ROS service timed out")
        return future.result()

    def read_joints():
        latest["msg"] = None
        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)
            msg = latest["msg"]
            if msg is not None:
                values = dict(zip(msg.name, msg.position))
                if all(j in values for j in JOINTS):
                    return [values[j] for j in JOINTS]
        raise RuntimeError("Live joint states unavailable")

    def fk_pose(angles):
        req = GetPositionFK.Request()
        req.header.frame_id = "base"
        req.fk_link_names = ["tool0"]
        req.robot_state.joint_state.name = JOINTS
        req.robot_state.joint_state.position = list(angles)
        response = call(fk, req, 15)

        if response.error_code.val != 1:
            raise RuntimeError("Forward kinematics failed")
        return response.pose_stamped[0].pose

    def xyz(pose):
        return (
            pose.position.x * 1000,
            pose.position.y * 1000,
            pose.position.z * 1000,
        )

    try:
        if not fk.wait_for_service(timeout_sec=10):
            raise RuntimeError("FK unavailable")
        if not cart.wait_for_service(timeout_sec=10):
            raise RuntimeError("Cartesian planner unavailable")
        if not executor.wait_for_server(timeout_sec=10):
            raise RuntimeError("ExecuteTrajectory unavailable")

        angles = read_joints()
        start_pose = fk_pose(angles)
        x, y, z = xyz(start_pose)
        wrist = math.degrees(angles[3])

        print("\n=== LIVE START POSITION ===")
        print(f"X = {x:.2f} mm")
        print(f"Y = {y:.2f} mm")
        print(f"Z = {z:.2f} mm")
        print(f"Wrist 1 = {wrist:.2f} degrees")

        # Only permit the previously verified test position.
        if math.hypot(x + 50.72, y - 491.98) > 10:
            raise RuntimeError(
                "Robot not above expected pickup location"
            )
        if abs(z - 682.97) > 10:
            raise RuntimeError(
                "Robot not at picture height"
            )
        if abs(wrist + 72.94) > 15:
            raise RuntimeError(
                "Unexpected wrist configuration"
            )

        print("\n=== DESCENT TARGET ===")
        print(f"X = {x:.2f} mm")
        print(f"Y = {y:.2f} mm")
        print(f"Z = {TARGET_Z:.2f} mm")
        print("Orientation: FIXED")
        print("Collision checking: ENABLED")
        print("Requested speed scaling: 5%")

        req = GetCartesianPath.Request()
        req.header.frame_id = "base"
        req.group_name = "ur_manipulator"
        req.link_name = "tool0"

        req.start_state.joint_state.name = JOINTS
        req.start_state.joint_state.position = angles
        req.start_state.is_diff = False

        req.max_step = STEP_MM / 1000
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = 0.05
        req.max_acceleration_scaling_factor = 0.05

        segments = math.ceil((z - TARGET_Z) / STEP_MM)

        for i in range(1, segments + 1):
            waypoint = deepcopy(start_pose)
            waypoint.position.z = (
                z + (TARGET_Z - z) * i / segments
            ) / 1000
            req.waypoints.append(waypoint)

        print("\nPlanning vertical descent...")
        result = call(cart, req, 90)

        print(f"Path completion: {result.fraction*100:.2f}%")
        print("MoveIt error:", result.error_code.val)

        if result.error_code.val != 1 or result.fraction < 0.9999:
            raise RuntimeError(
                "Incomplete path. Movement cancelled."
            )

        trajectory = result.solution
        jt = trajectory.joint_trajectory

        if len(jt.points) < 2:
            raise RuntimeError("Invalid trajectory")

        if not all(n in jt.joint_names for n in JOINTS):
            raise RuntimeError("Wrong trajectory joint names")

        def point_angles(point):
            mapping = dict(zip(jt.joint_names, point.positions))
            return [mapping[j] for j in JOINTS]

        if max(
            abs(a-b) for a,b in
            zip(point_angles(jt.points[0]), angles)
        ) > 0.03:
            raise RuntimeError("Trajectory start mismatch")

        # Validate the entire returned tool0 path.
        max_xy = 0.0
        min_z = float("inf")
        max_z = -float("inf")
        previous_z = None
        previous_angles = None

        for pt in jt.points:
            a = point_angles(pt)

            if previous_angles is not None:
                if max(abs(u-v) for u,v in
                       zip(a, previous_angles)) > 0.35:
                    raise RuntimeError("Joint discontinuity")
            previous_angles = a

            px, py, pz = xyz(fk_pose(a))
            offset = math.hypot(px-x, py-y)

            max_xy = max(max_xy, offset)
            min_z = min(min_z, pz)
            max_z = max(max_z, pz)

            if offset > 5.0:
                raise RuntimeError(
                    "Path deviates more than 5 mm in XY"
                )
            if pz < TARGET_Z - 3 or pz > z + 3:
                raise RuntimeError("Unexpected Z excursion")
            if previous_z is not None and pz > previous_z + 2:
                raise RuntimeError("Unexpected upward segment")
            previous_z = pz

        fx, fy, fz = xyz(
            fk_pose(point_angles(jt.points[-1]))
        )

        print("\n=== VERIFIED PLAN ===")
        print("Trajectory points:", len(jt.points))
        print(f"Final X = {fx:.2f} mm")
        print(f"Final Y = {fy:.2f} mm")
        print(f"Final Z = {fz:.2f} mm")
        print(f"Maximum XY deviation = {max_xy:.2f} mm")
        print(f"Planned Z range = {min_z:.2f} to {max_z:.2f} mm")

        if abs(fz - TARGET_Z) > 2:
            raise RuntimeError("Endpoint Z inaccurate")

        print("\n=== SUPERVISED EXECUTION ===")
        print("The next command will MOVE THE ROBOT.")
        print("Confirm table, finger, hose, and cable clearance.")
        print("Keep the teach pendant stop accessible.")
        print("Pump is NOT commanded.")

        confirmation = input(
            "\nType START to descend (anything else cancels): "
        ).strip()

        if confirmation != "START":
            print("Cancelled. No movement.")
            return

        current = read_joints()
        if max(abs(a-b) for a,b in zip(current, angles)) > 0.02:
            raise RuntimeError(
                "Robot moved since planning. Cancelled."
            )

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory

        print("\nSending descent trajectory...")
        send_future = executor.send_goal_async(goal)
        rclpy.spin_until_future_complete(
            node, send_future, timeout_sec=15
        )

        if not send_future.done() or send_future.result() is None:
            raise RuntimeError("Execution request timed out")

        handle = send_future.result()

        if not handle.accepted:
            raise RuntimeError("Execution rejected")

        print("Execution accepted. Monitor UR7e.")

        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(
            node, result_future, timeout_sec=180
        )

        if not result_future.done():
            print("Execution status uncertain.")
            print("Check pendant and stop robot if necessary.")
            return

        wrapped = result_future.result()
        if wrapped is None:
            print("No execution result available.")
            return

        print("\nExecution code:", wrapped.result.error_code.val)

        if wrapped.result.error_code.val != 1:
            print("Descent was not confirmed successful.")
            return

        final = xyz(fk_pose(read_joints()))
        print("\n=== ACTUAL FINAL POSITION ===")
        print(f"X = {final[0]:.2f} mm")
        print(f"Y = {final[1]:.2f} mm")
        print(f"Z = {final[2]:.2f} mm")

        error = math.dist(
            final, (x, y, TARGET_Z)
        )
        print(f"Positioning error: {error:.2f} mm")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    if "--inside-docker" in sys.argv:
        worker()
    else:
        path = Path(__file__).resolve()

        subprocess.run([
            "sudo", "docker", "cp", str(path),
            "ur_ros2:/tmp/SRG_EXECUTE_VERTICAL_DESCENT.py"
        ], check=True)

        subprocess.run([
            "sudo", "docker", "exec", "-it",
            "ur_ros2", "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_EXECUTE_VERTICAL_DESCENT.py "
            "--inside-docker"
        ], check=True)
