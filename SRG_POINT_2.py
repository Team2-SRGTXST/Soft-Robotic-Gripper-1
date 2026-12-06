#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
NUMBER = 2
LABEL = 'Right edge midpoint'
X = -29.42
Y = 520.84

STAGES = [
    (
        "HOME TO APPROACH HEIGHT",
        "SRG_POINT_2_APPROACH.py",
    ),
    (
        "VERTICAL DESCENT TO PICKUP",
        "SRG_POINT_2_DESCENT.py",
    ),
    (
        "VERTICAL LIFT AND RETURN HOME",
        "SRG_POINT_2_RETURN.py",
    ),
]

print("\n" + "=" * 55)
print(f"SRG TEST {NUMBER}: {LABEL}")
print(f"X={X:.2f} mm, Y={Y:.2f} mm")
print("Approach Z=600 mm; Pickup Z=161.81 mm")
print("Each movement requires START confirmation")
print("=" * 55)

for index, (title, filename) in enumerate(STAGES, 1):
    print(f"\nSTAGE {index}/3: {title}")
    print("This stage will calculate and validate its own path.")

    confirmation = input(
        "Type NEXT to prepare this stage "
        "(anything else stops): "
    ).strip()

    if confirmation != "NEXT":
        print("Test stopped. No further stage started.")
        sys.exit(0)

    script = HOME / filename

    result = subprocess.run(
        [sys.executable, str(script)],
        check=False,
    )

    if result.returncode != 0:
        print(f"\nSTAGE {index} FAILED or was interrupted.")
        print("No further stage will run.")
        sys.exit(result.returncode or 1)

    print(f"\nReview the output for STAGE {index}.")
    print(
        "Only proceed if execution succeeded and "
        "the actual position is correct."
    )

print("\nALL THREE TEST PROGRAMS FINISHED")
print("Verify the final HOME position in the output.")
