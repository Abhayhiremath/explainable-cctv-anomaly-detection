import os
import numpy as np
import matplotlib.pyplot as plt


# Exact evaluation metrics from your project runs
ALGORITHMS = {
    "algo1_mobilenetv3_transformer": {
        "title": "Algorithm 1: MobileNetV3-Large + Temporal Transformer (BCE)",
        "subtitle": "Baseline Dual-Stream (RGB + Motion) | Threshold = 0.50",
        "metrics": {
            "Accuracy": 73.71,
            "AUC-ROC": 81.49,
            "Precision": 84.04,
            "Recall": 57.52,
            "F1-Score": 68.29,
        },
        "colors": ["#2b5c8f", "#3a7ca5", "#4ea8de", "#64dfdf", "#48bfe3"],
        "far_before": 10.59,
        "far_after": 9.71,
    },
    "algo2_clip_rtfm_mil": {
        "title": "Algorithm 2: CLIP ViT-B/16 + RTFM Weakly-Supervised MIL",
        "subtitle": "Upgraded Multi-Scale Temporal Network + Top-k Ranking | Threshold = 0.42",
        "metrics": {
            "Accuracy": 87.61,
            "AUC-ROC": 94.34,
            "Precision": 83.23,
            "Recall": 93.14,
            "F1-Score": 87.90,
        },
        "colors": ["#1b4332", "#2d6a4f", "#40916c", "#52b788", "#74c69d"],
        "far_before": 17.57,
        "far_after": 11.15,
    },
}


def plot_individual_algorithm(key: str, info: dict, out_dir: str):
    """Generates a standalone accuracy & performance image for a single algorithm."""
    names = list(info["metrics"].keys())
    values = list(info["metrics"].values())

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, values, color=info["colors"], width=0.52, edgecolor="#1f2937", linewidth=0.8)

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111827",
        )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title(info["title"], fontsize=13, fontweight="bold", pad=22)
    plt.suptitle(info["subtitle"], fontsize=9.5, color="#4b5563", y=0.92)

    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(fontsize=10.5, fontweight="bold")
    plt.yticks(fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(out_dir, f"{key}_accuracy.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_individual_far(key: str, info: dict, out_dir: str):
    """Generates a standalone MC Dropout False Alarm Rate (FAR) reduction chart per algorithm."""
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    labels = ["Before MC Dropout\n(Raw Thresholding)", "After MC Dropout\n(Uncertainty Filter)"]
    vals = [info["far_before"], info["far_after"]]
    bars = ax.bar(labels, vals, color=["#dc2626", "#16a34a"], width=0.45, edgecolor="#1f2937", linewidth=0.8)

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.4,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    reduction = info["far_before"] - info["far_after"]
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel("False Alarm Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title(f"MC Dropout FAR Reduction (-{reduction:.2f}%)\n{info['title']}", fontsize=11, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.xticks(fontsize=10, fontweight="bold")

    plt.tight_layout()
    save_path = os.path.join(out_dir, f"{key}_far_reduction.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_side_by_side_comparison(algorithms: dict, out_dir: str):
    """Generates a separate grouped comparison image across all algorithms."""
    metric_names = ["Accuracy", "AUC-ROC", "Precision", "Recall", "F1-Score"]
    algo1_vals = [algorithms["algo1_mobilenetv3_transformer"]["metrics"][m] for m in metric_names]
    algo2_vals = [algorithms["algo2_clip_rtfm_mil"]["metrics"][m] for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    rects1 = ax.bar(x - width / 2, algo1_vals, width, label="MobileNetV3 + Transformer (BCE)", color="#3a7ca5", edgecolor="#1f2937")
    rects2 = ax.bar(x + width / 2, algo2_vals, width, label="CLIP ViT-B/16 + RTFM MIL (Upgraded)", color="#2d6a4f", edgecolor="#1f2937")

    for rect in rects1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1e3a5f")

    for rect in rects2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1b4332")

    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Algorithm Performance Comparison on UCF-Crime", fontsize=13, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "all_algorithms_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    output_directory = "outputs/logs/algorithm_charts"
    os.makedirs(output_directory, exist_ok=True)

    for algo_key, algo_data in ALGORITHMS.items():
        plot_individual_algorithm(algo_key, algo_data, output_directory)
        plot_individual_far(algo_key, algo_data, output_directory)

    plot_side_by_side_comparison(ALGORITHMS, output_directory)
    print("\nAll separate algorithm accuracy images generated successfully!")