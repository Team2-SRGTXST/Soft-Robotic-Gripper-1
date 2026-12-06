#!/usr/bin/env python3
"""Straight-column descent, free intermediate orientation.
PLAN ONLY. No robot commands or execution.
"""
import math
import subprocess
import sys
from pathlib import Path

TARGET_Z_MM = 161.81
EXPECTED_START_Z_MM = 682.97
XY_LIMIT_MM = 20.0

def plan():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import GetMotionPlan, GetPositionFK
    from moveit_msgs.msg import (
        Constraints, PositionConstraint, OrientationConstraint
    )
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose

    rclpy.init()
    node = Node("srg_straight_descent_plan")
    latest = {"state": None}

    def on_joints(msg):
        latest["state"] = msg

    node.create_subscription(
        JointState, "/joint_states",
        on_joints, qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    planner = node.create_client(
        GetMotionPlan, "/plan_kinematic_path"
    )

    def call(client, request, timeout=40):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done():
            raise RuntimeError("ROS service timed out")
        result = future.result()
        if result is None:
            raise RuntimeError("ROS service returned no result")
        return result

    def fk_pose(names, angles):
        request = GetPositionFK.Request()
        request.header.frame_id = "base"
        request.fk_link_names = ["tool0"]
        request.robot_state.joint_state.name = list(names)
        request.robot_state.joint_state.position = list(angles)

        result = call(fk, request, 15)
        if result.error_code.val != 1:
            raise RuntimeError("Forward kinematics failed")

        return result.pose_stamped[0].pose

    def make_position_constraint(x, y, z, dx, dy, dz):
        pc = PositionConstraint()
        pc.header.frame_id = "base"
        pc.link_name = "tool0"
        pc.weight = 1.0

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [dx, dy, dz]

        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = z
        pose.orientation.w = 1.0

        pc.constraint_region.primitives = [box]
        pc.constraint_region.primitive_poses = [pose]
        return pc

    try:
        if not fk.wait_for_service(timeout_sec=10):
            raise RuntimeError("FK unavailable")
        if not planner.wait_for_service(timeout_sec=10):
            raise RuntimeError("MoveIt planner unavailable")

        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest["state"] is not None:
                break

        state = latest["state"]
        if state is None:
            raise RuntimeError("No joint states received")

        joint_names = [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ]

        positions_by_name = dict(
            zip(state.name, state.position)
        )

        if not all(n in positions_by_name for n in joint_names):
            raise RuntimeError("Missing UR7e joint feedback")

        start_angles = [
            positions_by_name[n] for n in joint_names
        ]
        start = fk_pose(joint_names, start_angles)

        x = start.position.x
        y = start.position.y
        z = start.position.z
        target_z = TARGET_Z_MM / 1000.0
        corridor = XY_LIMIT_MM / 1000.0

        print("\n=== CURRENT ROBOT POSITION ===")
        print(f"X = {x*1000:.2f} mm")
        print(f"Y = {y*1000:.2f} mm")
        print(f"Z = {z*1000:.2f} mm")

        if abs(z * 1000 - EXPECTED_START_Z_MM) > 10:
            raise RuntimeError(
                "Robot is not at expected picture height"
            )

        if not (
            -397.95 <= x*1000 <= -17.64
            and 341.68 <= y*1000 <= 731.69
        ):
            raise RuntimeError("Outside test workspace")

        request = GetMotionPlan.Request()
        p = request.motion_plan_request
        p.group_name = "ur_manipulator"
        p.pipeline_id = "ompl"
        p.num_planning_attempts = 15
        p.allowed_planning_time = 30.0
        p.max_velocity_scaling_factor = 0.05
        p.max_acceleration_scaling_factor = 0.05

        p.start_state.joint_state.name = joint_names
        p.start_state.joint_state.position = start_angles
        p.start_state.is_diff = False

        # PATH: Keep tool0 inside a narrow vertical column.
        path_rules = Constraints()
        height = z - target_z

        path_rules.position_constraints.append(
            make_position_constraint(
                x, y,
                (z + target_z) / 2,
                corridor * 2,
                corridor * 2,
                height + 0.04
            )
        )
        p.path_constraints = path_rules

        # GOAL: Reach bottom at original X/Y.
        goal = Constraints()
        goal.position_constraints.append(
            make_position_constraint(
                x, y, target_z,
                0.012, 0.012, 0.012
            )
        )

        # Original tool orientation requested at the END only.
        oc = OrientationConstraint()
        oc.header.frame_id = "base"
        oc.link_name = "tool0"
        oc.orientation = start.orientation
        oc.absolute_x_axis_tolerance = 0.15
        oc.absolute_y_axis_tolerance = 0.15
        oc.absolute_z_axis_tolerance = 0.15
        oc.weight = 1.0

        goal.orientation_constraints.append(oc)
        p.goal_constraints = [goal]

        print("\n=== REQUESTED MOTION ===")
        print(f"X stays near {x*1000:.2f} mm")
        print(f"Y stays near {y*1000:.2f} mm")
        print(f"X/Y tolerance: +/- {XY_LIMIT_MM:.1f} mm")
        print(f"Z: {z*1000:.2f} -> {TARGET_Z_MM:.2f} mm")
        print("Orientation: free during travel")
        print("Final orientation: approximately original")
        print("\nPlanning...")

        response = call(
            planner, request, 45
        ).motion_plan_response

        if response.error_code.val != 1:
            print("\nNO VALID PLAN FOUND")
            print("MoveIt error code:", response.error_code.val)
            print("No robot movement occurred.")
            return

        trajectory = response.trajectory.joint_trajectory

        if not trajectory.points:
            print("Planner returned an empty trajectory.")
            return

        print("\n=== PLAN FOUND ===")
        print("Trajectory points:", len(trajectory.points))

        count = len(trajectory.points)
        indices = sorted(set(
            round((count - 1) * i / 20)
            for i in range(21)
        ))

        max_xy = 0.0
        last_pose = None
        min_z = float("inf")
        max_z = -float("inf")

        print("\n=== SAMPLED TOOL POSITIONS ===")

        for i in indices:
            pt = trajectory.points[i]
            pose = fk_pose(
                trajectory.joint_names, pt.positions
            )
            last_pose = pose

            px = pose.position.x * 1000
            py = pose.position.y * 1000
            pz = pose.position.z * 1000

            deviation = math.hypot(
                px - x*1000, py - y*1000
            )
            max_xy = max(max_xy, deviation)
            min_z = min(min_z, pz)
            max_z = max(max_z, pz)

            print(
                f"Point {i:3d}: "
                f"X={px:8.2f} "
                f"Y={py:8.2f} "
                f"Z={pz:8.2f} "
                f"XY offset={deviation:6.2f} mm"
            )

        print("\n=== SUMMARY ===")
        print(f"Maximum sampled XY offset: {max_xy:.2f} mm")
        print(f"Sampled Z range: {min_z:.2f} to {max_z:.2f} mm")

        if last_pose is not None:
            a = start.orientation
            b = last_pose.orientation
            dot = abs(
                a.x*b.x + a.y*b.y +
                a.z*b.z + a.w*b.w
            )
            dot = max(0.0, min(1.0, dot))
            angle = math.degrees(2 * math.acos(dot))
            print(f"Final orientation difference: {angle:.2f} deg")

        print("\nPLAN ONLY — ROBOT HAS NOT MOVED.")
        print("Sample checks are not a physical clearance check.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    if "--inside-docker" in sys.argv:
        plan()
    else:
        source = Path(__file__).resolve()
        subprocess.run([
            "sudo", "docker", "cp",
            str(source),
            "ur_ros2:/tmp/SRG_MOVE_3_STRAIGHT_DESCENT_PLAN.py"
        ], check=True)

        subprocess.run([
            "sudo", "docker", "exec", "ur_ros2",
            "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_MOVE_3_STRAIGHT_DESCENT_PLAN.py "
            "--inside-docker"
        ], check=True)
