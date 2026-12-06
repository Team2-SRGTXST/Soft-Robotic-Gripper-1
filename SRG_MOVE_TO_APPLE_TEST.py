#!/usr/bin/env python3
"""Supervised MoveIt motion: HOME to above Corner D."""
import math
import subprocess
import sys
from pathlib import Path

TARGET = (-216.73, 555.25, 600.00)
HOME = (-121.36, 573.42, 681.30)

JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.action import ActionClient

    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import (
        GetPositionFK, GetPositionIK, GetMotionPlan
    )
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.action import ExecuteTrajectory

    rclpy.init()
    node = Node("srg_move_corner_a")
    latest = {"msg": None}

    def on_joints(msg):
        latest["msg"] = msg

    node.create_subscription(
        JointState, "/joint_states",
        on_joints, qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    ik = node.create_client(GetPositionIK, "/compute_ik")
    planner = node.create_client(
        GetMotionPlan, "/plan_kinematic_path"
    )
    execute = ActionClient(
        node, ExecuteTrajectory, "/execute_trajectory"
    )

    def call(client, request, timeout=45):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done() or future.result() is None:
            raise RuntimeError("Service timeout or failure")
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
        raise RuntimeError("No live joint feedback")

    def pose_of(angles):
        req = GetPositionFK.Request()
        req.header.frame_id = "base"
        req.fk_link_names = ["tool0"]
        req.robot_state.joint_state.name = JOINTS
        req.robot_state.joint_state.position = list(angles)

        result = call(fk, req, 15)
        if result.error_code.val != 1:
            raise RuntimeError("FK failed")
        return result.pose_stamped[0].pose

    def xyz(p):
        return (
            p.position.x * 1000,
            p.position.y * 1000,
            p.position.z * 1000,
        )

    def deviation_from_line(px, py, sx, sy, gx, gy):
        dx, dy = gx - sx, gy - sy
        length2 = dx*dx + dy*dy
        if length2 == 0:
            return math.hypot(px - sx, py - sy)

        t = max(0.0, min(
            1.0,
            ((px-sx)*dx + (py-sy)*dy) / length2
        ))
        return math.hypot(
            px - (sx + t*dx),
            py - (sy + t*dy),
        )

    try:
        for name, service in [
            ("FK", fk), ("IK", ik), ("Planner", planner)
        ]:
            if not service.wait_for_service(timeout_sec=10):
                raise RuntimeError(name + " unavailable")

        if not execute.wait_for_server(timeout_sec=10):
            raise RuntimeError("Execution action unavailable")

        start_angles = read_joints()
        start_pose = pose_of(start_angles)
        sx, sy, sz = xyz(start_pose)
        wrist1 = math.degrees(start_angles[3])

        print("\n=== LIVE ROBOT POSITION ===")
        print(f"X = {sx:.2f} mm")
        print(f"Y = {sy:.2f} mm")
        print(f"Z = {sz:.2f} mm")
        print(f"Wrist 1 = {wrist1:.2f} degrees")

        if math.dist((sx,sy,sz), HOME) > 20:
            raise RuntimeError(
                "Robot is not near original HOME. No movement."
            )

        if abs(wrist1 + 72.94) > 10:
            raise RuntimeError(
                "Unexpected Wrist 1 configuration"
            )

        print("\n=== CORNER D PICTURE-HEIGHT TARGET ===")
        print(f"X = {TARGET[0]:.2f} mm")
        print(f"Y = {TARGET[1]:.2f} mm")
        print(f"Z = {TARGET[2]:.2f} mm")
        print("Orientation: same as HOME")
        print("Collision checking: ENABLED")

        ik_req = GetPositionIK.Request()
        req = ik_req.ik_request
        req.group_name = "ur_manipulator"
        req.ik_link_name = "tool0"
        req.pose_stamped.header.frame_id = "base"

        pose = req.pose_stamped.pose
        pose.position.x = TARGET[0]/1000
        pose.position.y = TARGET[1]/1000
        pose.position.z = TARGET[2]/1000
        pose.orientation = start_pose.orientation

        req.robot_state.joint_state.name = JOINTS
        req.robot_state.joint_state.position = start_angles
        req.avoid_collisions = True
        req.timeout.sec = 10

        print("\nCalculating IK...")
        ik_result = call(ik, ik_req, 20)

        if ik_result.error_code.val != 1:
            raise RuntimeError(
                "Corner D picture-height IK failed: "
                + str(ik_result.error_code.val)
            )

        values = dict(zip(
            ik_result.solution.joint_state.name,
            ik_result.solution.joint_state.position
        ))
        goal_angles = [values[j] for j in JOINTS]
        print("IK FOUND")

        planning_req = GetMotionPlan.Request()
        p = planning_req.motion_plan_request
        p.group_name = "ur_manipulator"
        p.pipeline_id = "ompl"
        p.num_planning_attempts = 10
        p.allowed_planning_time = 30.0
        p.max_velocity_scaling_factor = 0.05
        p.max_acceleration_scaling_factor = 0.05

        p.start_state.joint_state.name = JOINTS
        p.start_state.joint_state.position = start_angles
        p.start_state.is_diff = False

        constraints = Constraints()
        for joint, angle in zip(JOINTS, goal_angles):
            jc = JointConstraint()
            jc.joint_name = joint
            jc.position = angle
            jc.tolerance_above = 0.001
            jc.tolerance_below = 0.001
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)

        p.goal_constraints = [constraints]

        print("\nPlanning motion...")
        planned = call(
            planner, planning_req, 45
        ).motion_plan_response

        if planned.error_code.val != 1:
            raise RuntimeError(
                "MoveIt planning failed: "
                + str(planned.error_code.val)
            )

        trajectory = planned.trajectory
        jt = trajectory.joint_trajectory

        if len(jt.points) < 2:
            raise RuntimeError("Invalid trajectory")

        if not all(j in jt.joint_names for j in JOINTS):
            raise RuntimeError("Trajectory joints mismatch")

        def angles_at(point):
            values = dict(zip(
                jt.joint_names, point.positions
            ))
            return [values[j] for j in JOINTS]

        if max(
            abs(a-b) for a,b in zip(
                angles_at(jt.points[0]), start_angles
            )
        ) > 0.03:
            raise RuntimeError("Trajectory start mismatch")

        print("\n=== VALIDATING ENTIRE PATH ===")
        min_x = min_y = min_z = float("inf")
        max_x = max_y = max_z = -float("inf")
        max_deviation = 0.0
        previous = None

        for point in jt.points:
            angles = angles_at(point)

            if previous is not None:
                if max(abs(a-b) for a,b in zip(
                    angles, previous
                )) > 0.35:
                    raise RuntimeError("Joint discontinuity")

            previous = angles
            x, y, z = xyz(pose_of(angles))

            min_x, max_x = min(min_x,x), max(max_x,x)
            min_y, max_y = min(min_y,y), max(max_y,y)
            min_z, max_z = min(min_z,z), max(max_z,z)

            deviation = deviation_from_line(
                x, y, sx, sy, TARGET[0], TARGET[1]
            )
            max_deviation = max(
                max_deviation, deviation
            )

            # Conservative tool0 envelope for this move.
            if not (-500 <= x <= 50):
                raise RuntimeError("Path outside X limits")
            if not (300 <= y <= 800):
                raise RuntimeError("Path outside Y limits")
            if not (580 <= z <= 730):
                raise RuntimeError("Path outside Z limits")
            if deviation > 60:
                raise RuntimeError(
                    "Path swings more than 60 mm "
                    "from the direct XY route"
                )

        endpoint = xyz(
            pose_of(angles_at(jt.points[-1]))
        )
        error = math.dist(endpoint, TARGET)

        print("Trajectory points:", len(jt.points))
        print(f"End X = {endpoint[0]:.2f} mm")
        print(f"End Y = {endpoint[1]:.2f} mm")
        print(f"End Z = {endpoint[2]:.2f} mm")
        print(f"Endpoint error = {error:.2f} mm")
        print(f"X range = {min_x:.2f} to {max_x:.2f}")
        print(f"Y range = {min_y:.2f} to {max_y:.2f}")
        print(f"Z range = {min_z:.2f} to {max_z:.2f}")
        print(
            f"Max XY route deviation = "
            f"{max_deviation:.2f} mm"
        )

        if error > 2:
            raise RuntimeError(
                "Endpoint error exceeds 2 mm"
            )

        print("\n=== READY FOR EXECUTION ===")
        print("Destination: Above Corner D")
        print("No descent to pickup height")
        print("Requested speed scaling: 5%")
        print("Pump not commanded")
        print(
            "Check physical swept path, gripper, "
            "hoses, and cables."
        )
        print("Keep pendant STOP accessible.")

        confirmation = input(
            "\nType START to execute (anything else cancels): "
        ).strip()

        if confirmation != "START":
            print("Cancelled. Robot did not move.")
            return

        current = read_joints()
        if max(
            abs(a-b) for a,b in zip(
                current, start_angles
            )
        ) > 0.02:
            raise RuntimeError(
                "Robot moved since planning. Cancelled."
            )

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory

        print("\nSending trajectory to MoveIt...")
        future = execute.send_goal_async(goal)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=15
        )

        if not future.done() or future.result() is None:
            raise RuntimeError("Execution request timeout")

        handle = future.result()
        if not handle.accepted:
            raise RuntimeError("Execution rejected")

        print("Execution accepted. Monitor UR7e.")

        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(
            node, result_future, timeout_sec=180
        )

        if not result_future.done() or result_future.result() is None:
            print("Execution status uncertain.")
            print("Check pendant and stop if necessary.")
            return

        code = result_future.result().result.error_code.val
        print("\nExecution code:", code)

        if code != 1:
            print("Movement not confirmed successful.")
            return

        final = xyz(pose_of(read_joints()))
        print("\n=== ACTUAL FINAL POSITION ===")
        print(f"X = {final[0]:.2f} mm")
        print(f"Y = {final[1]:.2f} mm")
        print(f"Z = {final[2]:.2f} mm")
        print(
            f"Positioning error = "
            f"{math.dist(final, TARGET):.2f} mm"
        )
        print("\nCorner D 600 mm approach complete.")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    if "--inside-docker" in sys.argv:
        main()
    else:
        path = Path(__file__).resolve()

        subprocess.run([
            "sudo", "docker", "cp", str(path),
            "ur_ros2:/tmp/SRG_MOVE_TO_APPLE_TEST.py"
        ], check=True)

        subprocess.run([
            "sudo", "docker", "exec", "-it",
            "ur_ros2", "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_MOVE_TO_APPLE_TEST.py "
            "--inside-docker"
        ], check=True)
