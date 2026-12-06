#!/usr/bin/env python3
"""Plan-only descent with free tool orientation."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

VIEW_Z_MM = 682.97

def worker(target_z):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import PoseStamped
    from shape_msgs.msg import SolidPrimitive
    from moveit_msgs.srv import GetMotionPlan, GetPositionFK
    from moveit_msgs.msg import Constraints, PositionConstraint

    rclpy.init()
    node = Node("srg_free_descent_plan_only")
    latest = {"msg": None}

    def callback(msg):
        latest["msg"] = msg

    node.create_subscription(
        JointState,
        "/joint_states",
        callback,
        qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    planner = node.create_client(
        GetMotionPlan, "/plan_kinematic_path"
    )

    def wait(future, timeout=25):
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done() or future.result() is None:
            raise RuntimeError("ROS service timed out")
        return future.result()

    def get_pose(names, positions):
        req = GetPositionFK.Request()
        req.header.frame_id = "base"
        req.fk_link_names = ["tool0"]
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = list(positions)

        reply = wait(fk.call_async(req))

        if reply.error_code.val != 1 or not reply.pose_stamped:
            raise RuntimeError("Forward kinematics failed")

        return reply.pose_stamped[0].pose

    try:
        if not fk.wait_for_service(timeout_sec=10):
            raise RuntimeError("FK service unavailable")

        if not planner.wait_for_service(timeout_sec=10):
            raise RuntimeError("MoveIt planner unavailable")

        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest["msg"] is not None:
                if len(latest["msg"].position) >= 6:
                    break

        state = latest["msg"]

        if state is None or len(state.position) < 6:
            raise RuntimeError("No six-joint feedback")

        start = get_pose(state.name, state.position)

        x = start.position.x * 1000
        y = start.position.y * 1000
        z = start.position.z * 1000

        print("\nCURRENT TOOL POSITION")
        print(f"X: {x:.2f} mm")
        print(f"Y: {y:.2f} mm")
        print(f"Z: {z:.2f} mm")

        if abs(z - VIEW_Z_MM) > 10:
            raise RuntimeError(
                "Robot not at picture height. No plan generated."
            )

        if not (150 <= target_z < z - 10):
            raise RuntimeError("Invalid target Z")

        if not (-397.95 <= x <= -17.64 and
                341.68 <= y <= 731.69):
            raise RuntimeError("X/Y outside test workspace bounds")

        request = GetMotionPlan.Request()
        p = request.motion_plan_request

        p.group_name = "ur_manipulator"
        p.pipeline_id = "ompl"
        p.num_planning_attempts = 10
        p.allowed_planning_time = 20.0
        p.max_velocity_scaling_factor = 0.05
        p.max_acceleration_scaling_factor = 0.05

        p.start_state.joint_state = state
        p.start_state.is_diff = False

        constraint = Constraints()
        pc = PositionConstraint()

        pc.header.frame_id = "base"
        pc.link_name = "tool0"
        pc.weight = 1.0

        center = PoseStamped()
        center.header.frame_id = "base"
        center.pose.position.x = x / 1000
        center.pose.position.y = y / 1000
        center.pose.position.z = target_z / 1000
        center.pose.orientation.w = 1.0

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.SPHERE
        primitive.dimensions = [0.005]

        pc.constraint_region.primitives = [primitive]
        pc.constraint_region.primitive_poses = [center.pose]

        constraint.position_constraints.append(pc)

        # No orientation constraint.
        p.goal_constraints = [constraint]

        print("\n=== FREE-ORIENTATION DESCENT PLAN ===")
        print(f"Target X: {x:.2f} mm")
        print(f"Target Y: {y:.2f} mm")
        print(f"Target Z: {target_z:.2f} mm")
        print("Final orientation: FREE")
        print("MoveIt joint limits/collision checks enabled.")

        reply = wait(
            planner.call_async(request),
            timeout=35
        ).motion_plan_response

        if reply.error_code.val != 1:
            print("NO VALID PLAN")
            print("MoveIt error:", reply.error_code.val)
            return 2

        jt = reply.trajectory.joint_trajectory

        if not jt.points:
            raise RuntimeError("Empty trajectory")

        print("\nPLAN FOUND")
        print("Trajectory points:", len(jt.points))

        print("\nJOINT MOVEMENT RANGES")

        for idx, name in enumerate(jt.joint_names):
            angles = [
                math.degrees(pt.positions[idx])
                for pt in jt.points
            ]
            print(
                f"{name}: "
                f"{min(angles):.2f} to {max(angles):.2f} degrees"
            )

        print("\nSAMPLED TOOL POSITIONS")

        indices = sorted(set(
            [0, len(jt.points) - 1] +
            [
                int((len(jt.points) - 1) * i / 10)
                for i in range(11)
            ]
        ))

        for i in indices:
            pose = get_pose(
                jt.joint_names,
                jt.points[i].positions
            )

            print(
                f"Sample {i}: "
                f"X={pose.position.x * 1000:.2f}, "
                f"Y={pose.position.y * 1000:.2f}, "
                f"Z={pose.position.z * 1000:.2f}"
            )

        print("\nPLAN ONLY — NO ROBOT MOVEMENT")
        print("Full arm and gripper clearance is not verified.")

        return 0

    finally:
        node.destroy_node()
        rclpy.shutdown()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inside-docker",
        action="store_true"
    )
    parser.add_argument(
        "--z",
        type=float,
        default=None
    )
    args = parser.parse_args()

    if args.z is None:
        target_z = float(
            input("Target pickup Z (mm): ")
        )
    else:
        target_z = args.z

    if not math.isfinite(target_z):
        raise SystemExit("Invalid Z")

    if args.inside_docker:
        sys.exit(worker(target_z))

    path = Path(__file__).resolve()

    subprocess.run([
        "sudo", "docker", "cp",
        str(path),
        "ur_ros2:/tmp/SRG_MOVE_2_FREE_DESCENT_PLAN.py"
    ], check=True)

    result = subprocess.run([
        "sudo", "docker", "exec",
        "ur_ros2", "bash", "-lc",
        "source /opt/ros/jazzy/setup.bash && "
        "python3 /tmp/SRG_MOVE_2_FREE_DESCENT_PLAN.py "
        f"--inside-docker --z {target_z:.5f}"
    ])

    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
