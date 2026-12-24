import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


# ================= SETTINGS =================

GRID_SIZE = 16          # Resolution (8 to 23)
THRESHOLD_FT = 8       # Maximum visible distance in feet
DISPLAY_SIZE = 600      # Output window size
CAMERA_INDEX = 0        # Default webcam
DEPTH_SCALE = 1.0       # Adjust for depth calibration

MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


# ================= LOAD MODEL =================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)
print("Loading depth model...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForDepthEstimation.from_pretrained(
    MODEL_NAME
).to(device).eval()

print("Model loaded!")


# ================= DEPTH ESTIMATION =================

def estimate_depth(frame):

    # Convert OpenCV image to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Prepare image for the model
    inputs = processor(
        images=rgb,
        return_tensors="pt"
    ).to(device)

    # Predict depth in meters
    with torch.inference_mode():
        outputs = model(**inputs)

    depth = outputs.predicted_depth[0].cpu().numpy()

    # Resize depth map to original frame dimensions
    height, width = frame.shape[:2]

    depth = cv2.resize(depth, (width, height))

    # Convert meters to feet
    depth = depth * 3.28084 * DEPTH_SCALE

    return depth


# ================= DISTANCE THRESHOLD =================

def apply_threshold(depth, threshold):

    # Nearby pixels receive larger values
    # Pixels beyond the threshold receive zero

    values = 1 - (depth / threshold)

    values = np.clip(values, 0, 1)

    # Remove invalid depth predictions
    values[(depth <= 0) | ~np.isfinite(depth)] = 0

    return values


# ================= MAX POOLING =================

def max_pool(image, grid_size):

    height, width = image.shape

    grid = np.zeros((grid_size, grid_size))

    for row in range(grid_size):
        for col in range(grid_size):

            # Find the boundaries of each grid cell
            y1 = row * height // grid_size
            y2 = (row + 1) * height // grid_size

            x1 = col * width // grid_size
            x2 = (col + 1) * width // grid_size

            # Extract the region
            region = image[y1:y2, x1:x2]

            # Keep the closest point
            grid[row, col] = np.max(region)

    return grid


# ================= DRAW CIRCLES =================

def draw_circles(grid):

    # Create a black image
    output = np.zeros(
        (DISPLAY_SIZE, DISPLAY_SIZE),
        dtype=np.uint8
    )

    grid_size = len(grid)

    cell_size = DISPLAY_SIZE / grid_size

    max_radius = cell_size * 0.45
    min_radius = cell_size * 0.08

    for row in range(grid_size):
        for col in range(grid_size):

            value = grid[row, col]

            # Skip points beyond the threshold
            if value <= 0:
                continue

            # Calculate center of circle
            x = int((col + 0.5) * cell_size)
            y = int((row + 0.5) * cell_size)

            # Closer objects produce larger circles
            radius = int(
                min_radius +
                value * (max_radius - min_radius)
            )

            # Draw a solid white circle
            cv2.circle(
                output,
                (x, y),
                radius,
                255,
                -1
            )

    return output


# ================= WEBCAM =================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("Camera started!")
print("+ / - : Change resolution")
print("[ / ] : Change distance threshold")
print("S     : Save screenshot")
print("Q     : Quit")


# ================= MAIN LOOP =================

try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        # Mirroring the frame
        frame = cv2.flip(frame, 1)

        # Step 1: Estimate depth
        depth = estimate_depth(frame)

        # Step 2: Remove distant pixels
        filtered = apply_threshold(depth, THRESHOLD_FT)

        # Step 3: Reduce resolution
        grid = max_pool(filtered, GRID_SIZE)

        # Step 4: Generate circles
        output = draw_circles(grid)

        # Display settings on original camera image
        text = (
            f"Grid: {GRID_SIZE}x{GRID_SIZE} | "
            f"Threshold: {THRESHOLD_FT} ft"
        )

        cv2.putText(
            frame,
            text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Show both windows
        # cv2.imshow("Original Camera", frame)
        cv2.imshow("Prosthetic Vision", output)

        # Keyboard controls
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key in (ord("+"), ord("=")):
            GRID_SIZE = min(23, GRID_SIZE + 1)

        elif key == ord("-"):
            GRID_SIZE = max(8, GRID_SIZE - 1)

        elif key == ord("]"):
            THRESHOLD_FT += 1

        elif key == ord("["):
            THRESHOLD_FT = max(1, THRESHOLD_FT - 1)

        elif key == ord("s"):
            cv2.imwrite("prosthetic.png", output)
            cv2.imwrite("original.png", frame)
            print("Screenshot saved!")

finally:

    camera.release()
    cv2.destroyAllWindows()