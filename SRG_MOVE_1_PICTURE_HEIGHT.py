#!/usr/bin/env python3
"""Stage 1: supervised motion to chosen X/Y at camera-view Z."""
import importlib.util
import math
from pathlib import Path

CAMERA_VIEW_Z_MM = 682.97

POLYGON = [
    (-397.95, 731.69),
    (-43.27, 731.69),
    (-17.64, 341.68),
    (-372.32, 341.68),
]

def inside(x, y):
    found = False
    for i, (ax, ay) in enumerate(POLYGON):
        bx, by = POLYGON[(i + 1) % len(POLYGON)]
        cross = (x-ax)*(by-ay) - (y-ay)*(bx-ax)

        if (abs(cross) < 1e-7
                and min(ax,bx)-1e-7 <= x <= max(ax,bx)+1e-7
                and min(ay,by)-1e-7 <= y <= max(ay,by)+1e-7):
            return True

        if (ay > y) != (by > y):
            if x < (bx-ax)*(y-ay)/(by-ay)+ax:
                found = not found
    return found

def main():
    x = float(input("Target UR base X (mm): "))
    y = float(input("Target UR base Y (mm): "))

    if not math.isfinite(x) or not math.isfinite(y) or not inside(x,y):
        raise SystemExit(
            "Target X/Y outside saved workspace or invalid."
        )

    path = Path.home() / "SRG_AUTOMATIC_PICKUP.py"

    if not path.is_file():
        raise SystemExit(f"Missing automation code: {path}")

    spec = importlib.util.spec_from_file_location(
        "srg_existing", str(path)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    robot = None

    try:
        robot = module.DockerRobot(path)

        start = robot.status()

        print("Current tool0 XYZ (mm):", start["tcp_mm"])

        robot.request({"command": "verify_start_home"})

        sx, sy, sz = start["tcp_mm"]

        if abs(sz - CAMERA_VIEW_Z_MM) > 10:
            raise RuntimeError(
                "Robot not near picture height. No movement attempted."
            )

        print(
            f"Target tool0 XYZ (mm): "
            f"{x:.2f}, {y:.2f}, {CAMERA_VIEW_Z_MM:.2f}"
        )

        print("Fixed orientation, collision checking enabled.")

        if input("Type START to execute: ").strip() != "START":
            print("Cancelled.")
            return

        if abs(sz - CAMERA_VIEW_Z_MM) > 0.5:
            robot.move(sx, sy, CAMERA_VIEW_Z_MM)

        robot.move(x, y, CAMERA_VIEW_Z_MM)

        print("Movement completed.")
        print("Final tool0 XYZ:", robot.status()["tcp_mm"])

    finally:
        if robot is not None:
            robot.close()

if __name__ == "__main__":
    main()
