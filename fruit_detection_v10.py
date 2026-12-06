from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import subprocess
import cv2

# Settings
HOME = Path.home()
MODEL_PATH = HOME / "Downloads/peach_apple_detector_v10_best.pt"
OUTPUT_DIR = HOME / "peach_results"
CONFIDENCE = 0.70

OUTPUT_DIR.mkdir(exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
photo = OUTPUT_DIR / f"photo_{timestamp}.jpg"
result_path = OUTPUT_DIR / f"result_{timestamp}.jpg"

# Check model
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Take picture
print("Taking picture...")

subprocess.run([
    "rpicam-still",
    "-n",
    "-o", str(photo),
    "--width", "2304",
    "--height", "1296"
], check=True)

# Load YOLO
print("Running YOLO V10...")
model = YOLO(str(MODEL_PATH))

image = cv2.imread(str(photo))

if image is None:
    raise RuntimeError("Could not open camera picture.")

results = model.predict(
    source=image,
    conf=CONFIDENCE,
    imgsz=640,
    device="cpu",
    verbose=False
)

peaches = 0
apples = 0

# Draw detections
for box in results[0].boxes:
    cls = int(box.cls[0])
    confidence = float(box.conf[0])
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

    if cls == 0:
        label = "PEACH"
        color = (0, 255, 0)
        peaches += 1
    elif cls == 1:
        label = "APPLE"
        color = (255, 0, 0)
        apples += 1
    else:
        continue

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 6)

    cv2.putText(
        image,
        f"{label}: {confidence:.2f}",
        (x1, max(35, y1 - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        color,
        3
    )

    print(f"{label}: {confidence:.3f}")

# Save and open result
if not cv2.imwrite(str(result_path), image):
    raise RuntimeError("Could not save result image.")

print("\n==============================")
print("YOLO V10 RESULTS")
print("==============================")
print("Peaches detected:", peaches)
print("Apples detected:", apples)
print("Decision:", "PEACH DETECTED" if peaches else "NO PEACH")
print("Saved:", result_path)

subprocess.Popen(["xdg-open", str(result_path)])
