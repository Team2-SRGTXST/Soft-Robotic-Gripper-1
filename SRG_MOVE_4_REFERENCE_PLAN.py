#!/usr/bin/env python3
"""
UR7e A-D reference-guided MoveIt planning.

- Four manually measured reference configurations
- Interpolated joint seed
- Inverse kinematics at Z approximately 254.20 mm
- MoveIt joint-space motion planning
- No execution, no robot movement

The pendant positions are Active TCP coordinates.
The program checks agreement with MoveIt tool0 before planning.
"""

import math
import subprocess
import sys
from pathlib import Path

REFERENCE = {
    "A": {
        "xyz": [-366.98, 734.01, 254.19],
        "j": [132.07, -139.45, -61.48,
              291.66, 28.33, 0.08]
    },
    "B": {
        "xyz": [-23.06, 734.02, 254.20],
        "j": [108.55, -131.03, -87.24,
              345.26, 36.40, -42.09]
    },
    "C": {
        "xyz": [-18.66, 335.25, 254.21],
        "j": [134.07, -70.87, -150.39,
              308.22, 28.35, 4.37]
    },
    "D": {
        "xyz": [-366.97, 335.25, 254.20],
        "j": [162.38, -102.15, -110.24,
              259.45, 40.28, 51.42]
    }
}

JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]

TARGET_Z = 254.20
DEFAULT_X = -204.12
DEFAULT_Y = 415.90

def worker(x_mm, y_mm):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import (
        GetPositionFK,
        GetPositionIK,
        GetMotionPlan
    )
    from moveit_msgs.msg import (
        Constraints,
        JointConstraint,
        PositionConstraint
    )
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose

    rclpy.init()
    node = Node("srg_reference_guided_plan")
    latest = {"joints": None}

    def callback(msg):
        latest["joints"] = msg

    node.create_subscription(
        JointState,
        "/joint_states",
        callback,
        qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    ik = node.create_client(GetPositionIK, "/compute_ik")
    planner = node.create_client(
        GetMotionPlan, "/plan_kinematic_path"
    )

    def call(client, req, timeout=35):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done() or future.result() is None:
            raise RuntimeError("ROS service timed out")
        return future.result()

    def fk_pose(angles):
        req = GetPositionFK.Request()
        req.header.frame_id = "base"
        req.fk_link_names = ["tool0"]
        req.robot_state.joint_state.name = JOINTS
        req.robot_state.joint_state.position = list(angles)

        result = call(fk, req, 15)

        if result.error_code.val != 1:
            raise RuntimeError("Forward kinematics failed")

        return result.pose_stamped[0].pose

    def angle_difference(a, b):
        dot = abs(
            a.x*b.x + a.y*b.y +
            a.z*b.z + a.w*b.w
        )
        dot = max(0.0, min(1.0, dot))
        return math.degrees(2 * math.acos(dot))

    try:
        for name, client in [
            ("FK", fk),
            ("IK", ik),
            ("MoveIt planner", planner)
        ]:
            if not client.wait_for_service(timeout_sec=10):
                raise RuntimeError(name + " unavailable")

        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest["joints"] is not None:
                break

        state = latest["joints"]
        if state is None:
            raise RuntimeError("No live joint feedback")

        by_name = dict(zip(state.name, state.position))
        if not all(j in by_name for j in JOINTS):
            raise RuntimeError("Missing robot joint feedback")

        start_joints = [by_name[j] for j in JOINTS]

        print("\n=== REFERENCE VALIDATION ===")

        poses = {}

        for name in "ABCD":
            point = REFERENCE[name]
            angles = [
                math.radians(v)
                for v in point["j"]
            ]

            pose = fk_pose(angles)
            poses[name] = pose

            fx = pose.position.x * 1000
            fy = pose.position.y * 1000
            fz = pose.position.z * 1000

            measured = point["xyz"]
            error = math.dist(
                [fx, fy, fz], measured
            )

            print(
                f"{name}: FK=({fx:.1f}, {fy:.1f}, {fz:.1f}) "
                f"Pendant=({measured[0]:.1f}, "
                f"{measured[1]:.1f}, {measured[2]:.1f}) "
                f"Difference={error:.1f} mm"
            )

            if error > 15.0:
                raise RuntimeError(
                    "Reference differs from tool0 by "
                    "more than 15 mm. Check TCP offset "
                    "and coordinate frames before planning."
                )

        for name in "BCD":
            difference = angle_difference(
                poses["A"].orientation,
                poses[name].orientation
            )

            if difference > 5:
                raise RuntimeError(
                    f"Reference {name} orientation differs "
                    f"by {difference:.1f} degrees."
                )

        # Interpolate measured joint configurations
        # across the four-corner workspace.
        xmin = min(v["xyz"][0] for v in REFERENCE.values())
        xmax = max(v["xyz"][0] for v in REFERENCE.values())
        ymin = min(v["xyz"][1] for v in REFERENCE.values())
        ymax = max(v["xyz"][1] for v in REFERENCE.values())

        if not (
            xmin <= x_mm <= xmax
            and ymin <= y_mm <= ymax
        ):
            raise RuntimeError(
                "Target outside measured reference bounds"
            )

        u = (x_mm - xmin) / (xmax - xmin)
        v = (y_mm - ymin) / (ymax - ymin)

        weights = {
            "A": (1-u)*v,
            "B": u*v,
            "C": u*(1-v),
            "D": (1-u)*(1-v)
        }

        seed_deg = [
            sum(
                weights[n] * REFERENCE[n]["j"][i]
                for n in "ABCD"
            )
            for i in range(6)
        ]

        seed = [math.radians(a) for a in seed_deg]

        print("\n=== TARGET ===")
        print(f"X = {x_mm:.2f} mm")
        print(f"Y = {y_mm:.2f} mm")
        print(f"Z = {TARGET_Z:.2f} mm")

        print("\nInterpolated joint seed:")
        for name, angle in zip(JOINTS, seed_deg):
            print(f"  {name}: {angle:.2f} deg")

        # Use measured reference A orientation
        # as the desired tool0 orientation.
        target_orientation = poses["A"].orientation

        ik_req = GetPositionIK.Request()
        request = ik_req.ik_request

        request.group_name = "ur_manipulator"
        request.ik_link_name = "tool0"
        request.pose_stamped.header.frame_id = "base"

        target = request.pose_stamped.pose
        target.position.x = x_mm / 1000
        target.position.y = y_mm / 1000
        target.position.z = TARGET_Z / 1000
        target.orientation = target_orientation

        request.robot_state.joint_state.name = JOINTS
        request.robot_state.joint_state.position = seed
        request.avoid_collisions = True
        request.timeout.sec = 8

        print("\n=== INVERSE KINEMATICS ===")
        ik_result = call(ik, ik_req, 15)

        if ik_result.error_code.val != 1:
            print("NO IK SOLUTION")
            print("MoveIt error:", ik_result.error_code.val)
            print("Robot did not move.")
            return

        solved_map = dict(zip(
            ik_result.solution.joint_state.name,
            ik_result.solution.joint_state.position
        ))

        solved = [solved_map[j] for j in JOINTS]

        final_pose = fk_pose(solved)

        position_error = math.dist(
            [
                final_pose.position.x * 1000,
                final_pose.position.y * 1000,
                final_pose.position.z * 1000
            ],
            [x_mm, y_mm, TARGET_Z]
        )

        orientation_error = angle_difference(
            target_orientation, final_pose.orientation
        )

        print("IK SOLUTION FOUND")
        print(f"Position error: {position_error:.2f} mm")
        print(
            f"Orientation error: "
            f"{orientation_error:.2f} degrees"
        )

        if position_error > 5 or orientation_error > 5:
            raise RuntimeError(
                "IK solution does not match target closely"
            )

        print("\n=== MOVEIT PLANNING ===")

        req = GetMotionPlan.Request()
        p = req.motion_plan_request

        p.group_name = "ur_manipulator"
        p.pipeline_id = "ompl"
        p.num_planning_attempts = 10
        p.allowed_planning_time = 60.0
        p.max_velocity_scaling_factor = 0.05
        p.max_acceleration_scaling_factor = 0.05

        p.start_state.joint_state.name = JOINTS
        p.start_state.joint_state.position = start_joints

        # Limit sideways movement to a 60 mm radius.
        # This constrains tool0 to a vertical cylinder.
        start_pose = fk_pose(start_joints)

        dx = start_pose.position.x * 1000 - x_mm
        dy = start_pose.position.y * 1000 - y_mm
        start_offset = math.hypot(dx, dy)

        if start_offset > 55.0:
            raise RuntimeError(
                f"Start XY is {start_offset:.1f} mm "
                "from target. Move to picture height first."
            )

        start_z = start_pose.position.z

        if abs(start_z * 1000 - 682.97) > 10:
            raise RuntimeError(
                "Robot is not at picture height."
            )

        pc = PositionConstraint()
        pc.header.frame_id = "base"
        pc.link_name = "tool0"
        pc.weight = 1.0

        cylinder = SolidPrimitive()
        cylinder.type = SolidPrimitive.BOX

        lower_z = TARGET_Z / 1000.0
        cylinder.dimensions = [
            0.120,
            0.120,
            abs(start_z - lower_z) + 0.04
        ]

        center = Pose()
        center.position.x = x_mm / 1000.0
        center.position.y = y_mm / 1000.0
        center.position.z = (start_z + lower_z) / 2
        center.orientation.w = 1.0

        pc.constraint_region.primitives = [cylinder]
        pc.constraint_region.primitive_poses = [center]

        path_rules = Constraints()
        path_rules.position_constraints.append(pc)
        p.path_constraints = path_rules

        print(
            "Path constraint: tool0 within "
            "60 mm radius of target X/Y"
        )

        goal = Constraints()

        for name, position in zip(JOINTS, solved):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = position
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            goal.joint_constraints.append(jc)

        p.goal_constraints = [goal]

        response = call(
            planner, req, 90
        ).motion_plan_response

        if response.error_code.val != 1:
            print("NO VALID TRAJECTORY")
            print("MoveIt error:", response.error_code.val)
            print("Robot did not move.")
            return

        trajectory = response.trajectory.joint_trajectory

        if not trajectory.points:
            print("Empty planned trajectory")
            return

        print("\nPLAN FOUND")
        print("Trajectory points:", len(trajectory.points))

        print("\n=== SAMPLED PATH ===")

        count = len(trajectory.points)
        indices = sorted(set(
            round((count - 1) * i / 20)
            for i in range(21)
        ))

        max_xy_offset = 0.0
        max_z = -float("inf")
        min_z = float("inf")

        for index in indices:
            pt = trajectory.points[index]
            mapping = dict(zip(
                trajectory.joint_names, pt.positions
            ))

            pose = fk_pose([mapping[j] for j in JOINTS])

            px = pose.position.x * 1000
            py = pose.position.y * 1000
            pz = pose.position.z * 1000

            offset = math.hypot(
                px - x_mm, py - y_mm
            )

            max_xy_offset = max(max_xy_offset, offset)
            max_z = max(max_z, pz)
            min_z = min(min_z, pz)

            print(
                f"{index:3d}: "
                f"X={px:.1f} "
                f"Y={py:.1f} "
                f"Z={pz:.1f}"
            )

        print("\n=== SUMMARY ===")
        print(
            f"Maximum sampled XY offset: "
            f"{max_xy_offset:.1f} mm"
        )
        print(
            f"Sampled Z range: "
            f"{min_z:.1f} to {max_z:.1f} mm"
        )

        print("\nPLAN ONLY — NO ROBOT MOVEMENT")
        print(
            "The path is not guaranteed straight, "
            "and physical clearance is not verified."
        )

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    if "--inside-docker" in sys.argv:
        worker(float(sys.argv[2]), float(sys.argv[3]))
    else:
        print("=== SRG REFERENCE-GUIDED PLANNING ===")

        raw_x = input(
            f"Target X mm [{DEFAULT_X}]: "
        ).strip()
        raw_y = input(
            f"Target Y mm [{DEFAULT_Y}]: "
        ).strip()

        x = float(raw_x) if raw_x else DEFAULT_X
        y = float(raw_y) if raw_y else DEFAULT_Y

        if not (math.isfinite(x) and math.isfinite(y)):
            raise SystemExit("Invalid coordinates")

        path = Path(__file__).resolve()

        subprocess.run([
            "sudo", "docker", "cp",
            str(path),
            "ur_ros2:/tmp/SRG_MOVE_4_REFERENCE_PLAN.py"
        ], check=True)

        subprocess.run([
            "sudo", "docker", "exec",
            "ur_ros2", "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_MOVE_4_REFERENCE_PLAN.py "
            f"--inside-docker {x:.5f} {y:.5f}"
        ], check=True)
