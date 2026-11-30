"""Plot recorded full-training validation metrics and SAC losses."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

COLORS = {
    "blue": "#0072B2",
    "green": "#009E73",
    "orange": "#E69F00",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#666666",
}


def set_plot_style():

    plt.rcParams.update(
        {
            # Figure
            "figure.figsize": (10, 5.5),
            "figure.dpi": 120,
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            # Font
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 15,
            # Titles and labels
            "axes.titlesize": 21,
            "axes.titleweight": "bold",
            "axes.titlepad": 15,
            "axes.labelsize": 17,
            "axes.labelpad": 10,
            "axes.labelcolor": "#222222",
            # Tick labels
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            # Lines
            "lines.linewidth": 2.8,
            "lines.markersize": 7,
            # Axes
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.2,
            "axes.edgecolor": "#444444",
            # Grid
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#CCCCCC",
            "grid.alpha": 0.4,
            "grid.linewidth": 0.7,
            # Legend
            "legend.fontsize": 14,
            "legend.frameon": False,
            # Vector graphics
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


# ==========================================
# Common plotting utilities
# ==========================================


def format_axis(ax, title, ylabel):

    ax.set_title(title, loc="left")

    ax.set_xlabel("Environment Steps (Thousands)")
    ax.set_ylabel(ylabel)

    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))

    ax.grid(axis="x", visible=False)

    ax.margins(x=0.03)


def save_figure(fig, plots_dir, filename):

    fig.tight_layout()

    # High-resolution raster image
    fig.savefig(plots_dir / f"{filename}.png", dpi=300, bbox_inches="tight")

    # Vector image for PowerPoint
    fig.savefig(plots_dir / f"{filename}.svg", bbox_inches="tight")

    plt.close(fig)


def get_training_steps(df):

    return df["global_step"].to_numpy() / 1000


# ==========================================
# 1. Glycemic range metrics
# ==========================================


def plot_glycemic_ranges(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    ax.plot(
        x,
        df["time_in_range"],
        color=COLORS["green"],
        label="Time in Range",
        marker="o",
        markevery=max(1, len(df) // 15),
    )

    ax.plot(
        x,
        df["time_below_range"],
        color=COLORS["red"],
        label="Time Below Range",
        linestyle="--",
    )

    ax.plot(
        x,
        df["time_above_range"],
        color=COLORS["orange"],
        label="Time Above Range",
        linestyle="-.",
    )

    format_axis(ax, title="Validation Glucose Control", ylabel="Percentage of Time")

    ax.set_ylim(0, 100)

    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    ax.legend(loc="best")

    save_figure(fig, plots_dir, "glycemic_ranges")


# ==========================================
# 2. Validation Magni risk
# ==========================================


def plot_magni_risk(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    ax.plot(
        x,
        df["magni_risk"],
        color=COLORS["blue"],
        label="Validation Magni Risk",
        marker="o",
        markevery=max(1, len(df) // 15),
    )

    # Identify checkpoints satisfying the
    # paper's validation eligibility criterion

    eligible = df["safe"].astype(str).str.lower().eq("true")

    eligible_df = df[eligible & df["magni_risk"].notna()]

    if not eligible_df.empty:
        best_index = eligible_df["magni_risk"].idxmin()

        best_step = df.loc[best_index, "global_step"] / 1000
        best_risk = df.loc[best_index, "magni_risk"]

        ax.scatter(
            best_step,
            best_risk,
            color=COLORS["green"],
            marker="*",
            s=240,
            zorder=5,
            label="Best Eligible Checkpoint",
        )

    format_axis(ax, title="Validation Magni Risk", ylabel="Magni Risk")

    ax.set_ylim(bottom=0)

    ax.legend(loc="best")

    save_figure(fig, plots_dir, "magni_risk")


# ==========================================
# 3. Mean blood glucose
# ==========================================


def plot_mean_bg(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    # Target glucose range
    ax.axhspan(
        70, 180, color=COLORS["green"], alpha=0.12, label="Target Range (70–180 mg/dL)"
    )

    ax.plot(
        x,
        df["mean_bg"],
        color=COLORS["blue"],
        marker="o",
        markevery=max(1, len(df) // 15),
        label="Mean BG",
    )

    ax.axhline(70, color=COLORS["gray"], linestyle="--", linewidth=1.2)

    ax.axhline(180, color=COLORS["gray"], linestyle="--", linewidth=1.2)

    format_axis(
        ax, title="Mean Validation Blood Glucose", ylabel="Blood Glucose (mg/dL)"
    )

    ax.set_ylim(bottom=0)

    ax.legend(loc="best")

    save_figure(fig, plots_dir, "mean_blood_glucose")


# ==========================================
# 4. Blood glucose extremes
# ==========================================


def plot_bg_extremes(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    ax.axhspan(70, 180, color=COLORS["green"], alpha=0.10, label="Target Glucose Range")

    ax.plot(x, df["max_bg"], color=COLORS["orange"], label="Maximum BG")

    ax.plot(x, df["mean_bg"], color=COLORS["blue"], label="Mean BG")

    ax.plot(x, df["min_bg"], color=COLORS["red"], label="Minimum BG")

    ax.axhline(
        30,
        color=COLORS["red"],
        linestyle="--",
        linewidth=1.4,
        label="Lower Checkpoint Threshold",
    )

    format_axis(
        ax, title="Validation Blood Glucose Extremes", ylabel="Blood Glucose (mg/dL)"
    )

    ax.set_ylim(bottom=0)

    ax.legend(loc="best")

    save_figure(fig, plots_dir, "blood_glucose_extremes")


# ==========================================
# 5. Training reward
# ==========================================


def plot_training_reward(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    # Express rewards in millions for readability
    reward = df["epoch_reward"] / 1e6

    ax.plot(
        x, reward, color=COLORS["blue"], marker="o", markevery=max(1, len(df) // 15)
    )

    format_axis(ax, title="Training Reward", ylabel="Epoch Reward (Millions)")

    save_figure(fig, plots_dir, "training_reward")


# ==========================================
# 6. Episode terminations
# ==========================================


def plot_terminations(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    ax.plot(
        x,
        df["num_terminations"],
        color=COLORS["red"],
        marker="o",
        markevery=max(1, len(df) // 15),
    )

    format_axis(
        ax, title="Training Episode Terminations", ylabel="Terminations per Epoch"
    )

    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    save_figure(fig, plots_dir, "terminations")


# ==========================================
# 7. SAC network losses
# ==========================================


def plot_losses(df, plots_dir):

    x = get_training_steps(df)

    loss_config = {
        "q_loss": ("Q-Network Loss", COLORS["blue"]),
        "value_loss": ("Value-Network Loss", COLORS["green"]),
        "actor_loss": ("Actor Loss", COLORS["orange"]),
        "alpha_loss": ("Entropy Coefficient Loss", COLORS["purple"]),
    }

    for column, (title, color) in loss_config.items():
        fig, ax = plt.subplots()

        ax.plot(x, df[column], color=color, marker="o", markevery=max(1, len(df) // 15))

        format_axis(ax, title=title, ylabel="Loss")

        save_figure(fig, plots_dir, column)


# ==========================================
# 8. Entropy coefficient
# ==========================================


def plot_alpha(df, plots_dir):

    x = get_training_steps(df)

    fig, ax = plt.subplots()

    ax.plot(x, df["alpha"], color=COLORS["purple"])

    format_axis(ax, title="Automatic Entropy Tuning", ylabel="Entropy Coefficient (α)")

    ax.set_ylim(bottom=0)

    save_figure(fig, plots_dir, "entropy_coefficient")


# ==========================================
# Generate all plots
# ==========================================


def generate_plots(results_dir):

    results_dir = Path(results_dir)

    metrics_path = results_dir / "metrics.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    df = pd.read_csv(metrics_path)

    if df.empty:
        raise ValueError("Metrics file is empty.")

    df = df.sort_values("global_step")

    plots_dir = results_dir / "plots"

    plots_dir.mkdir(parents=True, exist_ok=True)

    set_plot_style()

    plot_glycemic_ranges(df, plots_dir)

    plot_magni_risk(df, plots_dir)

    plot_mean_bg(df, plots_dir)

    plot_bg_extremes(df, plots_dir)

    plot_training_reward(df, plots_dir)

    plot_terminations(df, plots_dir)

    plot_losses(df, plots_dir)

    plot_alpha(df, plots_dir)

    print("\nPlot generation completed.")

    print("Number of epochs:", len(df))

    print("Plots saved to:", plots_dir)

    print("Formats: PNG (300 dpi) and SVG")


# ==========================================
# Main
# ==========================================


def main():

    parser = argparse.ArgumentParser(
        description="Generate glucose control experiment plots."
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing metrics.csv",
    )

    args = parser.parse_args()

    generate_plots(args.results_dir)


if __name__ == "__main__":
    main()
