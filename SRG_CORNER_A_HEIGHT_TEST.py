#!/usr/bin/env python3
"""Corner A height scan — IK only, no robot movement."""
import subprocess
import sys
from pathlib import Path

X = -395.87
Y = 700.00
HEIGHTS = [650, 600, 550, 500, 450, 400, 350, 300, 254.20, 200, 161.81]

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
    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import GetPositionFK, GetPositionIK

    rclpy.init()
    node = Node("srg_corner_a_height_scan")
    state = {"msg": None}

    def callback(msg):
        state["msg"] = msg

    node.create_subscription(
        JointState, "/joint_states",
        callback, qos_profile_sensor_data
    )

    fk = node.create_client(GetPositionFK, "/compute_fk")
    ik = node.create_client(GetPositionIK, "/compute_ik")

    def call(client, req, timeout=15):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(
            node, future, timeout_sec=timeout
        )
        if not future.done() or future.result() is None:
            raise RuntimeError("Service timeout")
        return future.result()

    try:
        if not fk.wait_for_service(timeout_sec=10):
            raise RuntimeError("FK unavailable")
        if not ik.wait_for_service(timeout_sec=10):
            raise RuntimeError("IK unavailable")

        angles = None
        for _ in range(100):
            rclpy.spin_once(node, timeout_sec=0.1)
            msg = state["msg"]
            if msg is not None:
                values = dict(zip(msg.name, msg.position))
                if all(j in values for j in JOINTS):
                    angles = [values[j] for j in JOINTS]
                    break

        if angles is None:
            raise RuntimeError("Live joint data unavailable")

        fk_req = GetPositionFK.Request()
        fk_req.header.frame_id = "base"
        fk_req.fk_link_names = ["tool0"]
        fk_req.robot_state.joint_state.name = JOINTS
        fk_req.robot_state.joint_state.position = angles

        fk_result = call(fk, fk_req)
        if fk_result.error_code.val != 1:
            raise RuntimeError("FK failed")

        pose = fk_result.pose_stamped[0].pose

        print("\n=== CORNER A HEIGHT TEST ===")
        print(f"X = {X:.2f} mm")
        print(f"Y = {Y:.2f} mm")
        print("Orientation: Current HOME orientation")
        print("Collision checking: ENABLED")
        print("Execution: DISABLED")
        print("\nHeight (mm)   IK Result")
        print("------------------------")

        for z in HEIGHTS:
            req = GetPositionIK.Request()
            r = req.ik_request
            r.group_name = "ur_manipulator"
            r.ik_link_name = "tool0"
            r.pose_stamped.header.frame_id = "base"

            r.pose_stamped.pose.position.x = X / 1000
            r.pose_stamped.pose.position.y = Y / 1000
            r.pose_stamped.pose.position.z = z / 1000
            r.pose_stamped.pose.orientation = pose.orientation

            r.robot_state.joint_state.name = JOINTS
            r.robot_state.joint_state.position = angles
            r.avoid_collisions = True
            r.timeout.sec = 5

            result = call(ik, req, 12)
            status = (
                "FOUND" if result.error_code.val == 1
                else f"NOT FOUND (code {result.error_code.val})"
            )
            print(f"{z:9.2f}     {status}", flush=True)

        print("\nHeight scan complete.")
        print("No motion was commanded.")
        print("IK found does not guarantee a safe motion path.")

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
            "ur_ros2:/tmp/SRG_CORNER_A_HEIGHT_TEST.py"
        ], check=True)
        subprocess.run([
            "sudo", "docker", "exec", "-it",
            "ur_ros2", "bash", "-lc",
            "source /opt/ros/jazzy/setup.bash && "
            "python3 /tmp/SRG_CORNER_A_HEIGHT_TEST.py "
            "--inside-docker"
        ], check=True)
