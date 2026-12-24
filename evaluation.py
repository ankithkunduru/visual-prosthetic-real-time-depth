import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import time
import random
import csv

from pathlib import Path
from datetime import datetime
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


# ============================================================
#                     EXPERIMENT SETTINGS
# ============================================================

GRID_SIZE = 16

THRESHOLDS = [7, 10, 13]

PARTICIPANT = "P08"

DISPLAY_SIZE = 600

DEPTH_SCALE = 1.0

MIRROR = False

SAVE_IMAGES = True

RANDOM_SEED = 42

MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


# Keyboard controls

DIRECTIONS = {
    ord("a"): "left",
    ord("w"): "straight",
    ord("d"): "right",
    ord("s"): "blocked"
}


# Folder locations

BASE_DIR = Path(__file__).resolve().parent

SCENE_FOLDER = BASE_DIR / "scenes"

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

RESULT_FOLDER = BASE_DIR / "results" / (
    f"{PARTICIPANT}_{GRID_SIZE}x{GRID_SIZE}_{TIMESTAMP}"
)


# ============================================================
#                       LOAD DEPTH MODEL
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)
print("Loading depth model...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForDepthEstimation.from_pretrained(
    MODEL_NAME
).to(device).eval()

print("Depth model loaded successfully!")


# ============================================================
#                       DEPTH ESTIMATION
# ============================================================

def estimate_depth(frame):

    # Convert OpenCV image from BGR to RGB

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Prepare image for neural network

    inputs = processor(
        images=rgb,
        return_tensors="pt"
    ).to(device)

    # Predict depth

    with torch.inference_mode():

        outputs = model(**inputs)

    depth = outputs.predicted_depth[0].cpu().numpy()

    # Resize depth map to original image dimensions

    height, width = frame.shape[:2]

    depth = cv2.resize(depth, (width, height))

    # Convert meters to feet

    depth = depth * 3.28084 * DEPTH_SCALE

    return depth


# ============================================================
#                     DISTANCE THRESHOLDING
# ============================================================

def apply_threshold(depth, threshold):

    # Convert depth into proximity values
    # Closer pixels receive larger values

    values = 1 - (depth / threshold)

    # Restrict values between zero and one

    values = np.clip(values, 0, 1)

    # Remove invalid depth predictions

    values[(depth <= 0) | ~np.isfinite(depth)] = 0

    return values


# ============================================================
#                         MAX POOLING
# ============================================================

def max_pool(image, grid_size):

    height, width = image.shape

    grid = np.zeros((grid_size, grid_size))

    for row in range(grid_size):

        for col in range(grid_size):

            # Calculate grid cell boundaries

            y1 = row * height // grid_size
            y2 = (row + 1) * height // grid_size

            x1 = col * width // grid_size
            x2 = (col + 1) * width // grid_size

            # Extract corresponding image region

            region = image[y1:y2, x1:x2]

            # Preserve the closest point

            grid[row, col] = np.max(region)

    return grid


# ============================================================
#                       DRAW CIRCLES
# ============================================================

def draw_circles(grid):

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

            # Skip distant regions

            if value <= 0:
                continue

            # Calculate circle center

            x = int((col + 0.5) * cell_size)
            y = int((row + 0.5) * cell_size)

            # Calculate circle radius

            radius = int(
                min_radius +
                value * (max_radius - min_radius)
            )

            # Draw solid white circle

            cv2.circle(
                output,
                (x, y),
                radius,
                255,
                -1
            )

    return output


# ============================================================
#                   GENERATE PROSTHETIC IMAGE
# ============================================================

def generate_output(depth, threshold):

    # Step 1: Distance threshold

    filtered = apply_threshold(depth, threshold)

    # Step 2: Max pooling

    grid = max_pool(filtered, GRID_SIZE)

    # Step 3: Optional horizontal mirroring

    if MIRROR:
        grid = np.fliplr(grid)

    # Step 4: Draw circles

    output = draw_circles(grid)

    return output


# ============================================================
#                       LOAD TEST SCENES
# ============================================================

def load_scenes():

    scenes = []

    extensions = [".jpg", ".jpeg", ".png", ".bmp"]

    for direction in DIRECTIONS.values():

        folder = SCENE_FOLDER / direction

        if not folder.exists():

            raise FileNotFoundError(
                f"Missing folder: {folder}"
            )

        count = 0

        for path in sorted(folder.iterdir()):

            if path.suffix.lower() not in extensions:
                continue

            image = cv2.imread(str(path))

            if image is None:

                print("Could not read:", path)

                continue

            if min(image.shape[:2]) < GRID_SIZE:

                print("Image too small:", path)

                continue

            print("Estimating depth:", path.name)

            # Estimate depth only once per image

            depth = estimate_depth(image)

            # Adjust correct answer if image is mirrored

            correct = direction

            if MIRROR:

                if direction == "left":
                    correct = "right"

                elif direction == "right":
                    correct = "left"

            scenes.append({
                "image": str(path.relative_to(SCENE_FOLDER)),
                "depth": depth,
                "correct": correct
            })

            count += 1

        if count == 0:

            raise ValueError(
                f"No usable images in {folder}"
            )

        print(f"{direction}: {count} images loaded")

    print("\nTotal scenes:", len(scenes))

    return scenes


# ============================================================
#                    CREATE RANDOMIZED TRIALS
# ============================================================

def create_trials(scenes):

    trials = []

    for scene in scenes:

        for threshold in THRESHOLDS:

            trials.append({
                "scene": scene,
                "threshold": threshold
            })

    # Randomize presentation order

    rng = random.Random(RANDOM_SEED)

    rng.shuffle(trials)

    return trials


# ============================================================
#                      SAVE CSV FILE
# ============================================================

def save_results(data, filename):

    if not data:
        return

    filepath = RESULT_FOLDER / filename

    with open(filepath, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=data[0].keys()
        )

        writer.writeheader()

        writer.writerows(data)


# ============================================================
#                     INSTRUCTION SCREEN
# ============================================================

def show_instructions(window):

    screen = np.zeros(
        (DISPLAY_SIZE, DISPLAY_SIZE),
        dtype=np.uint8
    )

    instructions = [
        "NAVIGATION EXPERIMENT",
        "",
        "Which direction is clear?",
        "",
        "A  -  Move Left",
        "W  -  Move Straight",
        "D  -  Move Right",
        "S  -  No Clear Path",
        "",
        "Q  -  Quit",
        "",
        "Press SPACE to begin"
    ]

    for i, text in enumerate(instructions):

        cv2.putText(
            screen,
            text,
            (45, 55 + i * 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            255,
            2
        )

    cv2.imshow(window, screen)

    while True:

        key = cv2.waitKey(20) & 0xFF

        if key == 32:
            return True

        if key == ord("q"):
            return False

        if cv2.getWindowProperty(
            window,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            return False


# ============================================================
#                     RUN USER EXPERIMENT
# ============================================================

def run_experiment(trials):

    results = []

    window = "Navigation Experiment"

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    blank = np.zeros(
        (DISPLAY_SIZE, DISPLAY_SIZE),
        dtype=np.uint8
    )

    try:

        if not show_instructions(window):
            return results

        for i, trial in enumerate(trials):

            scene = trial["scene"]

            threshold = trial["threshold"]

            depth = scene["depth"]

            # Generate phosphene representation

            output = generate_output(depth, threshold)

            print(f"Trial {i + 1} of {len(trials)}")

            # Save the displayed image for later analysis

            if SAVE_IMAGES:

                filename = (
                    f"trial_{i + 1:03d}_"
                    f"{threshold}ft.png"
                )

                cv2.imwrite(
                    str(RESULT_FOLDER / "images" / filename),
                    output
                )

            # Display blank screen between trials

            cv2.imshow(window, blank)

            blank_start = time.perf_counter()

            while time.perf_counter() - blank_start < 0.5:

                key = cv2.waitKey(10) & 0xFF

                if key == ord("q"):
                    return results

            # Present the test image

            cv2.imshow(window, output)

            cv2.waitKey(1)

            # Start response timer

            start = time.perf_counter()

            # Wait for participant response

            while True:

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    return results

                if cv2.getWindowProperty(
                    window,
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    return results

                if key in DIRECTIONS:
                    break

            # Calculate response time

            response_time = time.perf_counter() - start

            # Determine participant answer

            answer = DIRECTIONS[key]

            # Determine whether answer was correct

            correct = answer == scene["correct"]

            # Store trial information

            results.append({

                "participant": PARTICIPANT,

                "trial": i + 1,

                "grid_size": GRID_SIZE,

                "image": scene["image"],

                "threshold_ft": threshold,

                "correct_answer": scene["correct"],

                "user_answer": answer,

                "correct": int(correct),

                "response_time_s": response_time,

                "mirrored": MIRROR,

                "depth_scale": DEPTH_SCALE,

                "random_seed": RANDOM_SEED

            })

            # Save after each trial to prevent data loss

            save_results(results, "raw_results.csv")

    finally:

        cv2.destroyAllWindows()

    return results


# ============================================================
#                    CALCULATE PERFORMANCE
# ============================================================

def calculate_metrics(results):

    summary = []

    for threshold in THRESHOLDS:

        # Select trials with current threshold

        trials = [

            trial for trial in results

            if trial["threshold_ft"] == threshold

        ]

        if len(trials) == 0:
            continue

        # ----------------------------------------------------
        # Metric 1: Navigation accuracy
        # ----------------------------------------------------

        correct_answers = sum(

            trial["correct"] for trial in trials

        )

        accuracy = (
            correct_answers / len(trials)
        ) * 100

        # ----------------------------------------------------
        # Metric 2: Response time
        # ----------------------------------------------------

        times = [

            trial["response_time_s"]

            for trial in trials

        ]

        average_time = np.mean(times)

        median_time = np.median(times)

        # ----------------------------------------------------
        # Metric 3 and 4: Obstacle detection and false alarms
        # ----------------------------------------------------

        TP = 0
        TN = 0
        FP = 0
        FN = 0

        for trial in trials:

            # Any answer other than straight indicates
            # an obstacle in the forward path

            actual_obstacle = (
                trial["correct_answer"] != "straight"
            )

            predicted_obstacle = (
                trial["user_answer"] != "straight"
            )

            if actual_obstacle and predicted_obstacle:

                TP += 1

            elif actual_obstacle and not predicted_obstacle:

                FN += 1

            elif not actual_obstacle and predicted_obstacle:

                FP += 1

            else:

                TN += 1

        # Obstacle detection rate

        if TP + FN > 0:

            detection_rate = 100 * TP / (TP + FN)

        else:

            detection_rate = np.nan

        # False alarm rate

        if FP + TN > 0:

            false_alarm_rate = 100 * FP / (FP + TN)

        else:

            false_alarm_rate = np.nan

        # Missed obstacle rate

        if FN + TP > 0:

            missed_rate = 100 * FN / (FN + TP)

        else:

            missed_rate = np.nan

        # Store averages

        summary.append({

            "threshold_ft": threshold,

            "grid_size": GRID_SIZE,

            "total_trials": len(trials),

            "correct_answers": correct_answers,

            "accuracy_pct": accuracy,

            "detection_rate_pct": detection_rate,

            "false_alarm_rate_pct": false_alarm_rate,

            "missed_obstacle_pct": missed_rate,

            "mean_response_s": average_time,

            "median_response_s": median_time,

            "TP": TP,

            "TN": TN,

            "FP": FP,

            "FN": FN

        })

    return summary


# ============================================================
#                      PRINT RESULTS
# ============================================================

def print_results(summary):

    print("\n")
    print("=" * 75)

    print("NAVIGATION PERFORMANCE RESULTS")

    print(f"Participant: {PARTICIPANT}")

    print(f"Resolution: {GRID_SIZE} x {GRID_SIZE}")

    print("=" * 75)

    print(
        f"{'Threshold':<12}"
        f"{'Accuracy':<14}"
        f"{'Detection':<14}"
        f"{'False Alarm':<16}"
        f"{'Time (s)':<12}"
    )

    print("-" * 75)

    for row in summary:

        print(
            f"{row['threshold_ft']:<12}"
            f"{row['accuracy_pct']:<14.2f}"
            f"{row['detection_rate_pct']:<14.2f}"
            f"{row['false_alarm_rate_pct']:<16.2f}"
            f"{row['mean_response_s']:<12.2f}"
        )

    print("=" * 75)


# ============================================================
#                     GENERATE GRAPHS
# ============================================================

def plot_results(summary):

    # Keep SVG text editable

    plt.rcParams["svg.fonttype"] = "none"

    metrics = [

        (
            "accuracy_pct",
            "Navigation Accuracy (%)",
            "Navigation Accuracy",
            "#2563EB"
        ),

        (
            "detection_rate_pct",
            "Detection Rate (%)",
            "Forward Obstacle Detection",
            "#059669"
        ),

        (
            "false_alarm_rate_pct",
            "False Alarm Rate (%)",
            "False Alarms",
            "#DC2626"
        ),

        (
            "mean_response_s",
            "Response Time (s)",
            "Mean Response Time",
            "#7C3AED"
        )

    ]

    thresholds = [

        row["threshold_ft"]

        for row in summary

    ]

    # Create combined four-panel figure

    fig, axes = plt.subplots(

        2,
        2,
        figsize=(12, 9)

    )

    for ax, (metric, label, title, color) in zip(
        axes.flat,
        metrics
    ):

        values = [

            row[metric] for row in summary

        ]

        ax.plot(

            thresholds,
            values,
            marker="o",
            linewidth=2.5,
            markersize=8,
            color=color

        )

        ax.set_title(title, fontsize=13)

        ax.set_xlabel("Distance Threshold (ft)")

        ax.set_ylabel(label)

        ax.set_xticks(THRESHOLDS)

        ax.grid(True, alpha=0.3)

        if metric != "mean_response_s":

            ax.set_ylim(0, 105)

        else:

            ax.set_ylim(bottom=0)

    fig.suptitle(

        f"Navigation Performance — "
        f"{GRID_SIZE} × {GRID_SIZE} Grid",

        fontsize=16

    )

    fig.tight_layout()

    # Save combined figure

    fig.savefig(

        RESULT_FOLDER / "performance.svg",

        bbox_inches="tight"

    )

    fig.savefig(

        RESULT_FOLDER / "performance.png",

        dpi=300,

        bbox_inches="tight"

    )

    # Save individual graphs

    for metric, label, title, color in metrics:

        values = [

            row[metric] for row in summary

        ]

        individual, ax = plt.subplots(

            figsize=(7, 5)

        )

        ax.plot(

            thresholds,
            values,
            marker="o",
            linewidth=2.5,
            markersize=8,
            color=color

        )

        ax.set_title(

            f"{title} — {GRID_SIZE} × {GRID_SIZE}"

        )

        ax.set_xlabel("Distance Threshold (ft)")

        ax.set_ylabel(label)

        ax.set_xticks(THRESHOLDS)

        ax.grid(True, alpha=0.3)

        if metric != "mean_response_s":

            ax.set_ylim(0, 105)

        else:

            ax.set_ylim(bottom=0)

        individual.tight_layout()

        individual.savefig(

            RESULT_FOLDER / f"{metric}.svg",

            bbox_inches="tight"

        )

        individual.savefig(

            RESULT_FOLDER / f"{metric}.png",

            dpi=300,

            bbox_inches="tight"

        )

        plt.close(individual)

    plt.show()


# ============================================================
#                      SAVE FAILURE CASES
# ============================================================

def save_failures(results):

    failures = [

        trial for trial in results

        if trial["correct"] == 0

    ]

    if failures:

        save_results(failures, "failure_cases.csv")

    print("\nIncorrect navigation decisions:", len(failures))


# ============================================================
#                          MAIN
# ============================================================

if __name__ == "__main__":

    print("\nStarting navigation evaluation...")

    # Create results folder

    RESULT_FOLDER.mkdir(

        parents=True,
        exist_ok=True

    )

    if SAVE_IMAGES:

        (RESULT_FOLDER / "images").mkdir(

            exist_ok=True

        )

    # Load and process all test images

    scenes = load_scenes()

    # Generate randomized trials

    trials = create_trials(scenes)

    print("\nExperiment Settings")

    print("Participant:", PARTICIPANT)

    print("Grid Size:", GRID_SIZE)

    print("Thresholds:", THRESHOLDS)

    print("Total Trials:", len(trials))

    print("\nKeyboard Controls")

    print("A = Move Left")

    print("W = Move Straight")

    print("D = Move Right")

    print("S = No Clear Path")

    print("Q = Quit")

    # Run the experiment

    results = run_experiment(trials)

    if len(results) == 0:

        print("No responses recorded.")

    else:

        # Calculate performance metrics

        summary = calculate_metrics(results)

        # Save raw and summarized results

        save_results(results, "raw_results.csv")

        save_results(summary, "summary.csv")

        # Save incorrect decisions

        save_failures(results)

        # Print results

        print_results(summary)

        # Check whether all trials were completed

        if len(results) < len(trials):

            print("\nWARNING: Experiment ended early.")

            print("Results contain incomplete trial data.")

        else:

            print("\nAll trials completed!")

        print("\nResults saved to:")

        print(RESULT_FOLDER)

        # Generate performance graphs

        plot_results(summary)

    print("\nExperiment finished!")