#!/usr/bin/env python3
"""Supervised two-stage return: Corner A pickup -> HOME."""

import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

PICKUP_Z = 161.81
APPROACH_Z = 600.00

CORNER_A = (-17.64, 341.68)
HOME_XYZ = (-121.36, 573.42, 681.30)

HOME_JOINTS = [
    2.15668,
    -1.68835,
    -1.21278,
    -1.27302,
    0.59239,
    -0.61942,
]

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
        GetPositionFK,
        GetCartesianPath,
        GetMotionPlan,
    )
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.action import ExecuteTrajectory

    rclpy.init()
    node = Node("srg_corner_a_return_home")

    latest = {"joints": None}

    def joint_callback(msg):
        latest["joints"] = msg

    node.create_subscription(
        JointState,
        "/joint_states",
        joint_callback,
        qos_profile_sensor_data,
    )

    fk = node.create_client(
        GetPositionFK, "/compute_fk"
    )
    cart = node.create_client(
        GetCartesianPath, "/compute_cartesian_path"
    )
    planner = node.create_client(
        GetMotionPlan, "/plan_kinematic_path"
    )
    action = ActionClient(
        node, ExecuteTrajectory, "/execute_trajectory"
    )

    def call(client, request, timeout=60):
        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )

        if not future.done() or future.result() is None:
            raise RuntimeError("ROS service timeout")

        return future.result()

    def read_joints():
        latest["joints"] = None

        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)

            msg = latest["joints"]

            if msg is None:
                continue

            values = dict(zip(msg.name, msg.position))

            if all(j in values for j in JOINTS):
                return [values[j] for j in JOINTS]

        raise RuntimeError("Live joint feedback unavailable")

    def fk_pose(angles):
        request = GetPositionFK.Request()
        request.header.frame_id = "base"
        request.fk_link_names = ["tool0"]

        request.robot_state.joint_state.name = JOINTS
        request.robot_state.joint_state.position = list(angles)

        result = call(fk, request, 15)

        if result.error_code.val != 1:
            raise RuntimeError("Forward kinematics failed")

        return result.pose_stamped[0].pose

    def xyz(pose):
        return (
            pose.position.x * 1000,
            pose.position.y * 1000,
            pose.position.z * 1000,
        )

    def angles_at(traj, point):
        values = dict(zip(
            traj.joint_names, point.positions
        ))
        return [values[j] for j in JOINTS]

    def inspect_trajectory(
        trajectory,
        start_angles,
        stage,
        expected_xyz,
    ):
        jt = trajectory.joint_trajectory

        if len(jt.points) < 2:
            raise RuntimeError("Invalid trajectory")

        if not all(j in jt.joint_names for j in JOINTS):
            raise RuntimeError("Trajectory joint mismatch")

        first = angles_at(jt, jt.points[0])

        if max(
            abs(a-b) for a,b in zip(first, start_angles)
        ) > 0.03:
            raise RuntimeError("Trajectory start mismatch")

        print(f"\n=== STAGE {stage} PATH VALIDATION ===")

        min_xyz = [float("inf")] * 3
        max_xyz = [-float("inf")] * 3
        previous_angles = None
        previous_z = None
        start_xyz = xyz(fk_pose(start_angles))
        max_xy_offset = 0.0

        for point in jt.points:
            angles = angles_at(jt, point)

            if previous_angles is not None:
                jump = max(
                    abs(a-b)
                    for a,b in zip(angles, previous_angles)
                )
                if jump > 0.35:
                    raise RuntimeError("Joint discontinuity")

            previous_angles = angles

            coords = xyz(fk_pose(angles))

            for k in range(3):
                min_xyz[k] = min(min_xyz[k], coords[k])
                max_xyz[k] = max(max_xyz[k], coords[k])

            if stage == 1:
                xy_offset = math.hypot(
                    coords[0] - start_xyz[0],
                    coords[1] - start_xyz[1],
                )
                max_xy_offset = max(max_xy_offset, xy_offset)

                if xy_offset > 5:
                    raise RuntimeError(
                        "Vertical return moves sideways >5 mm"
                    )

                if not (
                    PICKUP_Z - 4 <= coords[2]
                    <= APPROACH_Z + 4
                ):
                    raise RuntimeError(
                        "Unexpected vertical path height"
                    )

                if (
                    previous_z is not None
                    and coords[2] < previous_z - 2
                ):
                    raise RuntimeError(
                        "Unexpected downward segment"
                    )

            else:
                # Conservative tool0 region for HOME return.
                if not (
                    -500 <= coords[0] <= 0
                    and 400 <= coords[1] <= 800
                    and 500 <= coords[2] <= 800
                ):
                    raise RuntimeError(
                        "HOME return exceeds test envelope"
                    )

            previous_z = coords[2]

        final = xyz(
            fk_pose(angles_at(jt, jt.points[-1]))
        )
        endpoint_error = math.dist(final, expected_xyz)

        print("Trajectory points:", len(jt.points))
        print(
            f"Final XYZ: {final[0]:.2f}, "
            f"{final[1]:.2f}, {final[2]:.2f} mm"
        )
        print(f"Endpoint error: {endpoint_error:.2f} mm")

        print(
            f"X range: {min_xyz[0]:.2f} "
            f"to {max_xyz[0]:.2f} mm"
        )
        print(
            f"Y range: {min_xyz[1]:.2f} "
            f"to {max_xyz[1]:.2f} mm"
        )
        print(
            f"Z range: {min_xyz[2]:.2f} "
            f"to {max_xyz[2]:.2f} mm"
        )

        if stage == 1:
            print(
                f"Maximum XY deviation: "
                f"{max_xy_offset:.2f} mm"
            )

        if endpoint_error > 3:
            raise RuntimeError(
                "Trajectory endpoint error >3 mm"
            )

        if stage == 2:
            final_angles = angles_at(
                jt, jt.points[-1]
            )
            if max(
                abs(a-b) for a,b in
                zip(final_angles, HOME_JOINTS)
            ) > 0.015:
                raise RuntimeError(
                    "Final HOME joint configuration mismatch"
                )

    def execute_trajectory(trajectory, original_angles):
        print("\nRequested speed scaling: 5%")
        print("Pump: NOT COMMANDED")
        print("Check the full physical path and hose clearance.")
        print("Keep the teach pendant stop accessible.")

        answer = input(
            "\nType START to execute this stage: "
        ).strip()

        if answer != "START":
            print("Cancelled. No further movement.")
            return False

        live = read_joints()

        if max(
            abs(a-b) for a,b in zip(
                live, original_angles
            )
        ) > 0.02:
            raise RuntimeError(
                "Robot moved after planning. Cancelled."
            )

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory

        print("\nSending trajectory to MoveIt...")

        send_future = action.send_goal_async(goal)

        rclpy.spin_until_future_complete(
            node, send_future, timeout_sec=15
        )

        if (
            not send_future.done()
            or send_future.result() is None
        ):
            raise RuntimeError("Execution request timeout")

        handle = send_future.result()

        if not handle.accepted:
            raise RuntimeError("MoveIt rejected movement")

        print("Execution accepted. Monitor the UR7e.")

        result_future = handle.get_result_async()

        rclpy.spin_until_future_complete(
            node, result_future, timeout_sec=180
        )

        if (
            not result_future.done()
            or result_future.result() is None
        ):
            print("Execution state uncertain.")
            print("Check pendant and stop if necessary.")
            return False

        code = result_future.result().result.error_code.val
        print("Execution code:", code)

        if code != 1:
            print("Movement not confirmed successful.")
            return False

        final = xyz(fk_pose(read_joints()))

        print("\nACTUAL FINAL POSITION")
        print(f"X = {final[0]:.2f} mm")
        print(f"Y = {final[1]:.2f} mm")
        print(f"Z = {final[2]:.2f} mm")

        return True

    try:
        for name, service in [
            ("FK", fk),
            ("Cartesian planner", cart),
            ("Motion planner", planner),
        ]:
            if not service.wait_for_service(timeout_sec=10):
                raise RuntimeError(name + " unavailable")

        if not action.wait_for_server(timeout_sec=10):
            raise RuntimeError("Execution action unavailable")

        # ======================================
        # STAGE 1: CORNER A -> STRAIGHT UP
        # ======================================

        start = read_joints()
        pose = fk_pose(start)
        x, y, z = xyz(pose)

        print("\n=== CURRENT POSITION ===")
        print(f"X={x:.2f}, Y={y:.2f}, Z={z:.2f} mm")

        if math.hypot(x-CORNER_A[0], y-CORNER_A[1]) > 10:
            raise RuntimeError(
                "Robot is not at Corner A"
            )

        if abs(z-PICKUP_Z) > 10:
            raise RuntimeError(
                "Robot is not at Corner A pickup height"
            )

        req = GetCartesianPath.Request()
        req.header.frame_id = "base"
        req.group_name = "ur_manipulator"
        req.link_name = "tool0"

        req.start_state.joint_state.name = JOINTS
        req.start_state.joint_state.position = start
        req.start_state.is_diff = False

        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = 0.05
        req.max_acceleration_scaling_factor = 0.05

        steps = math.ceil((APPROACH_Z-z)/5.0)

        for i in range(1, steps+1):
            waypoint = deepcopy(pose)
            waypoint.position.z = (
                z+(APPROACH_Z-z)*i/steps
            )/1000
            req.waypoints.append(waypoint)

        print("\nSTAGE 1: Planning vertical lift to 600 mm")

        result = call(cart, req, 90)

        print(
            f"Cartesian completion: "
            f"{result.fraction*100:.2f}%"
        )

        if (
            result.error_code.val != 1
            or result.fraction < 0.9999
        ):
            raise RuntimeError(
                "Vertical return path incomplete"
            )

        inspect_trajectory(
            result.solution,
            start,
            1,
            (x, y, APPROACH_Z),
        )

        if not execute_trajectory(
            result.solution, start
        ):
            return

        print("\nCORNER C VERTICAL LIFT COMPLETE")
        print("Robot remains at Corner C, Z approximately 600 mm.")
        print("No HOME movement commanded.")
        return

        # Verify actual lift endpoint.
        lifted_joints = read_joints()
        lifted_xyz = xyz(fk_pose(lifted_joints))

        if (
            math.hypot(
                lifted_xyz[0]-x,
                lifted_xyz[1]-y,
            ) > 5
            or abs(lifted_xyz[2]-APPROACH_Z) > 3
        ):
            raise RuntimeError(
                "Lift endpoint outside tolerance. "
                "HOME return cancelled."
            )

        # ======================================
        # STAGE 2: CORNER A 600 -> HOME
        # ======================================

        print("\nSTAGE 1 COMPLETE")
        print("\nSTAGE 2: Planning return to original HOME")

        request = GetMotionPlan.Request()
        p = request.motion_plan_request

        p.group_name = "ur_manipulator"
        p.pipeline_id = "ompl"
        p.num_planning_attempts = 10
        p.allowed_planning_time = 30.0
        p.max_velocity_scaling_factor = 0.05
        p.max_acceleration_scaling_factor = 0.05

        p.start_state.joint_state.name = JOINTS
        p.start_state.joint_state.position = lifted_joints
        p.start_state.is_diff = False

        constraints = Constraints()

        for name, angle in zip(JOINTS, HOME_JOINTS):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = angle
            jc.tolerance_above = 0.001
            jc.tolerance_below = 0.001
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)

        p.goal_constraints = [constraints]

        planned = call(
            planner, request, 45
        ).motion_plan_response

        if planned.error_code.val != 1:
            raise RuntimeError(
                "HOME planning failed: "
                + str(planned.error_code.val)
            )

        inspect_trajectory(
            planned.trajectory,
            lifted_joints,
            2,
            HOME_XYZ,
        )

        if not execute_trajectory(
            planned.trajectory, lifted_joints
        ):
            return

        final_angles = read_joints()
        final = xyz(fk_pose(final_angles))

        print("\n=== ORIGINAL HOME RETURN ===")
        print(
            f"Final X={final[0]:.2f}, "
            f"Y={final[1]:.2f}, "
            f"Z={final[2]:.2f} mm"
        )
        print(
            f"HOME position error: "
            f"{math.dist(final, HOME_XYZ):.2f} mm"
        )

        joint_error = max(
            abs(a-b)
            for a,b in zip(final_angles, HOME_JOINTS)
        )

        print(
            f"Maximum HOME joint error: "
            f"{math.degrees(joint_error):.3f} degrees"
        )

        if math.dist(final, HOME_XYZ) <= 3 and joint_error <= 0.03:
            print("\nORIGINAL HOME RETURN SUCCESSFUL")
        else:
            print("\nCheck HOME accuracy before further motion.")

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
            "ur_ros2:/tmp/SRG_CORNER_C_LIFT.py"
        ], check=True)

        subprocess.run([
            "sudo", "docker", "exec", "-it",
            "ur_ros2", "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_CORNER_C_LIFT.py "
            "--inside-docker"
        ], check=True)
