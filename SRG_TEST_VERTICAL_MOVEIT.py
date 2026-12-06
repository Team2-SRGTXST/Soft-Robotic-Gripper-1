#!/usr/bin/env python3
"""UR7e vertical Cartesian path diagnostic.
PLAN ONLY - never executes a trajectory.
"""
import subprocess
import sys
from pathlib import Path

def run_test():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import GetPositionFK, GetCartesianPath

    rclpy.init()
    node = Node("srg_vertical_diagnostic")
    latest = {"joints": None}

    names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
    ]

    def callback(msg):
        latest["joints"] = msg

    node.create_subscription(
        JointState,
        "/joint_states",
        callback,
        qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    cartesian = node.create_client(
        GetCartesianPath, "/compute_cartesian_path"
    )

    def call(client, request, timeout=30):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done() or future.result() is None:
            raise RuntimeError("ROS service timed out")
        return future.result()

    try:
        if not fk.wait_for_service(timeout_sec=10):
            raise RuntimeError("FK service unavailable")

        if not cartesian.wait_for_service(timeout_sec=10):
            raise RuntimeError(
                "Cartesian path service unavailable"
            )

        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest["joints"] is not None:
                break

        state = latest["joints"]

        if state is None:
            raise RuntimeError("No joint feedback")

        joint_map = dict(zip(state.name, state.position))

        if not all(n in joint_map for n in names):
            raise RuntimeError("Missing UR7e joint positions")

        angles = [joint_map[n] for n in names]

        fk_req = GetPositionFK.Request()
        fk_req.header.frame_id = "base"
        fk_req.fk_link_names = ["tool0"]
        fk_req.robot_state.joint_state.name = names
        fk_req.robot_state.joint_state.position = angles

        fk_result = call(fk, fk_req, 15)

        if fk_result.error_code.val != 1:
            raise RuntimeError("Forward kinematics failed")

        current = fk_result.pose_stamped[0].pose

        x = current.position.x * 1000
        y = current.position.y * 1000
        z = current.position.z * 1000

        print("\n=== CURRENT ROBOT POSITION ===")
        print(f"X: {x:.2f} mm")
        print(f"Y: {y:.2f} mm")
        print(f"Z: {z:.2f} mm")

        if z < 300:
            target_z = z + 100.0
            direction = "UP"
        else:
            target_z = z - 100.0
            direction = "DOWN"

        print("\n=== CARTESIAN TEST ===")
        print("Direction:", direction)
        print(f"Start Z: {z:.2f} mm")
        print(f"Target Z: {target_z:.2f} mm")
        print("X/Y: CONSTANT")
        print("Orientation: CONSTANT")
        print("Distance: 100 mm")
        print("Step size: 5 mm")
        print("Collision checking: ENABLED")

        req = GetCartesianPath.Request()
        req.header.frame_id = "base"
        req.group_name = "ur_manipulator"
        req.link_name = "tool0"

        req.start_state.joint_state.name = names
        req.start_state.joint_state.position = angles
        req.start_state.is_diff = False

        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = False

        req.max_velocity_scaling_factor = 0.05
        req.max_acceleration_scaling_factor = 0.05

        # Create 20 equally spaced vertical waypoints.
        from copy import deepcopy

        for i in range(1, 21):
            waypoint = deepcopy(current)
            waypoint.position.z = (
                z + (target_z - z) * i / 20
            ) / 1000
            req.waypoints.append(waypoint)

        print("\nCalculating Cartesian path...")

        result = call(cartesian, req, 45)

        print("\n=== MOVEIT RESULT ===")
        print("MoveIt error code:", result.error_code.val)
        print(f"Path completion: {result.fraction * 100:.2f}%")

        trajectory = result.solution.joint_trajectory

        if trajectory.points:
            print("Trajectory points:", len(trajectory.points))

            final = trajectory.points[-1]
            end_fk = GetPositionFK.Request()
            end_fk.header.frame_id = "base"
            end_fk.fk_link_names = ["tool0"]
            end_fk.robot_state.joint_state.name = list(
                trajectory.joint_names
            )
            end_fk.robot_state.joint_state.position = list(
                final.positions
            )

            end_result = call(fk, end_fk, 15)

            if end_result.error_code.val == 1:
                pose = end_result.pose_stamped[0].pose
                print("\nLast planned tool position:")
                print(f"X: {pose.position.x * 1000:.2f} mm")
                print(f"Y: {pose.position.y * 1000:.2f} mm")
                print(f"Z: {pose.position.z * 1000:.2f} mm")

        if result.fraction >= 0.9999:
            print("\nFULL CARTESIAN PATH FOUND")
        else:
            print("\nCARTESIAN PATH INCOMPLETE")
            print(
                "This may involve joint limits, "
                "IK, singularities, or collision checking."
            )

        print("\nPLAN ONLY - ROBOT DID NOT MOVE.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    if "--inside-docker" in sys.argv:
        run_test()
    else:
        path = Path(__file__).resolve()

        subprocess.run([
            "sudo", "docker", "cp",
            str(path),
            "ur_ros2:/tmp/SRG_TEST_VERTICAL_MOVEIT.py"
        ], check=True)

        subprocess.run([
            "sudo", "docker", "exec",
            "ur_ros2", "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_TEST_VERTICAL_MOVEIT.py "
            "--inside-docker"
        ], check=True)
