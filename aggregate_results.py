import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
#                         SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_FOLDER = BASE_DIR / "results"

OUTPUT_FOLDER = BASE_DIR / "combined_results"

OUTPUT_FOLDER.mkdir(exist_ok=True)

EXPECTED_TRIALS_PER_THRESHOLD = 12

# Keep SVG text editable
plt.rcParams["svg.fonttype"] = "none"


# ============================================================
#                     LOAD ALL PARTICIPANTS
# ============================================================

def load_results():

    files = sorted(
        RESULTS_FOLDER.rglob("raw_results.csv")
    )

    if not files:

        raise FileNotFoundError(
            "No raw_results.csv files found."
        )

    all_data = []

    for file in files:

        data = pd.read_csv(file)

        # Use folder name as participant ID
        data["participant"] = file.parent.name.split("_")[0]

        if data.empty:
            continue

        data["source_folder"] = str(file.parent)

        all_data.append(data)

        print("Loaded:", file.parent.name)

    if not all_data:

        raise ValueError("No participant data found.")

    combined = pd.concat(
        all_data,
        ignore_index=True
    )

    return combined


# ============================================================
#                       VALIDATE DATA
# ============================================================

def validate_results(data):

    # Check for repeated experiments with the same ID and grid

    runs = data.groupby(
        ["participant", "grid_size"]
    )["source_folder"].nunique()

    duplicates = runs[runs > 1]

    if not duplicates.empty:

        print("\nDuplicate participant runs found:")

        print(duplicates)

        raise ValueError(
            "Multiple runs exist for the same participant "
            "and grid size. Move unwanted practice runs "
            "outside the results folder."
        )

    # Check number of trials at each threshold

    counts = data.groupby(
        ["participant", "grid_size", "threshold_ft"]
    ).size()

    print("\nTrials per participant and threshold:")

    print(counts)

    incomplete = counts[
        counts != EXPECTED_TRIALS_PER_THRESHOLD
    ]

    if not incomplete.empty:

        print("\nWARNING: Unexpected trial counts:")

        print(incomplete)

    # Check for missing thresholds

    for grid, group in data.groupby("grid_size"):

        thresholds = set(group["threshold_ft"])

        for participant, participant_data in group.groupby(
            "participant"
        ):

            missing = thresholds - set(
                participant_data["threshold_ft"]
            )

            if missing:

                print(
                    f"WARNING: {participant} is missing "
                    f"thresholds {missing} at grid {grid}."
                )


# ============================================================
#                 CALCULATE PARTICIPANT METRICS
# ============================================================

def calculate_participant_metrics(data):

    results = []

    groups = data.groupby([
        "participant",
        "grid_size",
        "threshold_ft"
    ])

    for (participant, grid, threshold), trials in groups:

        # Navigation accuracy

        accuracy = trials["correct"].mean() * 100

        # Response time

        response_time = trials[
            "response_time_s"
        ].mean()

        median_time = trials[
            "response_time_s"
        ].median()

        # Determine whether forward path is blocked

        actual_obstacle = (
            trials["correct_answer"] != "straight"
        )

        predicted_obstacle = (
            trials["user_answer"] != "straight"
        )

        # Confusion matrix values

        TP = (
            actual_obstacle & predicted_obstacle
        ).sum()

        TN = (
            ~actual_obstacle & ~predicted_obstacle
        ).sum()

        FP = (
            ~actual_obstacle & predicted_obstacle
        ).sum()

        FN = (
            actual_obstacle & ~predicted_obstacle
        ).sum()

        # Obstacle detection rate

        detection_rate = (
            100 * TP / (TP + FN)
            if TP + FN > 0 else np.nan
        )

        # False alarm rate

        false_alarm_rate = (
            100 * FP / (FP + TN)
            if FP + TN > 0 else np.nan
        )

        # Missed obstacle rate

        missed_rate = (
            100 * FN / (TP + FN)
            if TP + FN > 0 else np.nan
        )

        results.append({

            "participant": participant,

            "grid_size": grid,

            "threshold_ft": threshold,

            "accuracy": accuracy,

            "detection_rate": detection_rate,

            "false_alarm_rate": false_alarm_rate,

            "missed_rate": missed_rate,

            "response_time": response_time,

            "median_response_time": median_time,

            "trials": len(trials)

        })

    return pd.DataFrame(results)


# ============================================================
#                    CALCULATE GROUP AVERAGES
# ============================================================

def calculate_group_metrics(data):

    metrics = [

        "accuracy",

        "detection_rate",

        "false_alarm_rate",

        "missed_rate",

        "response_time",

        "median_response_time"

    ]

    # Average participant-level measurements
    # and calculate sample standard deviation

    summary = data.groupby([

        "grid_size",

        "threshold_ft"

    ])[metrics].agg(["mean", "std", "count"])

    # Simplify column names

    summary.columns = [

        f"{metric}_{stat}"

        for metric, stat in summary.columns

    ]

    summary = summary.reset_index()

    return summary


# ============================================================
#                       PLOT ONE METRIC
# ============================================================

def plot_metric(
    ax,
    participants,
    summary,
    metric,
    title,
    ylabel,
    color
):

    # Plot each individual participant

    for participant, group in participants.groupby(
        "participant"
    ):

        group = group.sort_values("threshold_ft")

        ax.plot(

            group["threshold_ft"],

            group[metric],

            color="gray",

            alpha=0.4,

            linewidth=1.3,

            marker="o",

            markersize=4

        )

    # Group averages

    x = summary["threshold_ft"]

    y = summary[f"{metric}_mean"]

    error = summary[f"{metric}_std"]

    # Draw mean and standard deviation

    ax.errorbar(

        x,

        y,

        yerr=error,

        color=color,

        marker="o",

        markersize=8,

        linewidth=2.5,

        elinewidth=1.8,

        capsize=6,

        capthick=1.8,

        label="Mean ± SD",

        zorder=5

    )

    ax.set_title(

        title,

        fontsize=13,

        fontweight="bold"

    )

    ax.set_xlabel(

        "Distance Threshold (ft)",

        fontsize=11

    )

    ax.set_ylabel(

        ylabel,

        fontsize=11

    )

    ax.set_xticks(sorted(x.unique()))

    # Format the vertical axes

    lower = (y - error.fillna(0)).min()

    upper = (y + error.fillna(0)).max()

    if metric != "response_time":

        ax.set_ylim(

            min(0, lower - 3),

            max(105, upper + 3)

        )

    else:

        ax.set_ylim(bottom=min(0, lower))

    # Add chance accuracy reference line

    if metric == "accuracy":

        ax.axhline(

            25,

            color="black",

            linestyle="--",

            linewidth=1.2,

            label="Chance (25%)"

        )

    # Add individual participant legend entry

    ax.plot(

        [], [],

        color="gray",

        alpha=0.5,

        marker="o",

        linewidth=1.3,

        label="Individual participants"

    )

    ax.grid(

        True,

        alpha=0.25,

        linestyle="--"

    )

    ax.legend(fontsize=9)

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


# ============================================================
#                      GENERATE GRAPHS
# ============================================================

def generate_graphs(participants, summary):

    metrics = [

        (
            "accuracy",
            "Navigation Accuracy",
            "Accuracy (%)",
            "#2563EB"
        ),

        (
            "detection_rate",
            "Forward Obstacle Detection",
            "Detection Rate (%)",
            "#059669"
        ),

        (
            "false_alarm_rate",
            "False Alarm Rate",
            "False Alarm Rate (%)",
            "#DC2626"
        ),

        (
            "response_time",
            "Mean Response Time",
            "Response Time (s)",
            "#7C3AED"
        )

    ]

    # Create separate graphs for each grid resolution

    for grid in sorted(summary["grid_size"].unique()):

        grid_summary = summary[
            summary["grid_size"] == grid
        ].sort_values("threshold_ft")

        grid_participants = participants[
            participants["grid_size"] == grid
        ]

        num_participants = grid_participants[
            "participant"
        ].nunique()

        # Create folder for this resolution

        folder = OUTPUT_FOLDER / f"{grid}x{grid}"

        folder.mkdir(exist_ok=True)

        # ----------------------------------------------------
        # Combined four-panel graph
        # ----------------------------------------------------

        fig, axes = plt.subplots(

            2,

            2,

            figsize=(13, 10)

        )

        for ax, settings in zip(axes.flat, metrics):

            metric, title, ylabel, color = settings

            plot_metric(

                ax,

                grid_participants,

                grid_summary,

                metric,

                title,

                ylabel,

                color

            )

        fig.suptitle(

            f"Navigation Performance — "
            f"{grid} × {grid} Grid "
            f"(N = {num_participants})",

            fontsize=17,

            fontweight="bold"

        )

        fig.tight_layout()

        fig.savefig(

            folder / "combined_performance.png",

            dpi=300,

            bbox_inches="tight"

        )

        fig.savefig(

            folder / "combined_performance.svg",

            bbox_inches="tight"

        )

        plt.close(fig)

        # ----------------------------------------------------
        # Individual graphs
        # ----------------------------------------------------

        for metric, title, ylabel, color in metrics:

            fig, ax = plt.subplots(

                figsize=(7, 5)

            )

            plot_metric(

                ax,

                grid_participants,

                grid_summary,

                metric,

                f"{title} — {grid} × {grid}",

                ylabel,

                color

            )

            fig.tight_layout()

            fig.savefig(

                folder / f"{metric}.png",

                dpi=300,

                bbox_inches="tight"

            )

            fig.savefig(

                folder / f"{metric}.svg",

                bbox_inches="tight"

            )

            plt.close(fig)

        print(f"Graphs generated for {grid}x{grid}")


# ============================================================
#                    PRINT SUMMARY TABLE
# ============================================================

def print_summary(summary):

    for grid in sorted(summary["grid_size"].unique()):

        group = summary[
            summary["grid_size"] == grid
        ]

        print("\n" + "=" * 85)

        print(f"GRID RESOLUTION: {grid} x {grid}")

        print("=" * 85)

        print(

            f"{'Threshold':<12}"

            f"{'Accuracy (%)':<18}"

            f"{'Detection (%)':<18}"

            f"{'False Alarm (%)':<19}"

            f"{'Time (s)':<15}"

        )

        print("-" * 85)

        for _, row in group.iterrows():

            accuracy = (
                f"{row['accuracy_mean']:.1f} "
                f"± {row['accuracy_std']:.1f}"
            )

            detection = (
                f"{row['detection_rate_mean']:.1f} "
                f"± {row['detection_rate_std']:.1f}"
            )

            false_alarm = (
                f"{row['false_alarm_rate_mean']:.1f} "
                f"± {row['false_alarm_rate_std']:.1f}"
            )

            response = (
                f"{row['response_time_mean']:.2f} "
                f"± {row['response_time_std']:.2f}"
            )

            print(

                f"{row['threshold_ft']:<12.0f}"

                f"{accuracy:<18}"

                f"{detection:<18}"

                f"{false_alarm:<19}"

                f"{response:<15}"

            )


# ============================================================
#                           MAIN
# ============================================================

if __name__ == "__main__":

    print("Loading participant results...\n")

    # Load all raw results

    data = load_results()

    # Check for duplicate or incomplete experiments

    validate_results(data)

    print("\nTotal participants:", data[
        "participant"
    ].nunique())

    print("Total trials:", len(data))

    # Calculate individual participant performance

    participants = calculate_participant_metrics(data)

    # Calculate group performance

    summary = calculate_group_metrics(participants)

    # Save combined raw data

    data.to_csv(

        OUTPUT_FOLDER / "all_trials.csv",

        index=False

    )

    # Save individual participant averages

    participants.to_csv(

        OUTPUT_FOLDER / "participant_averages.csv",

        index=False

    )

    # Save overall averages and standard deviations

    summary.to_csv(

        OUTPUT_FOLDER / "group_summary.csv",

        index=False

    )

    # Print results

    print_summary(summary)

    # Generate graphs

    generate_graphs(participants, summary)

    print("\nAll results saved successfully!")

    print("Results location:", OUTPUT_FOLDER)