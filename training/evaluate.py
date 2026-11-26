import os
import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from tqdm import tqdm

from data.dataloaders.dataset import UCFCrimeClipDataset
from src.models.full_framework import ExplainableAnomalyFramework
from src.uncertainty.mc_dropout import predict_with_uncertainty


def compute_far(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    normal_mask = y_true == 0
    if normal_mask.sum() == 0:
        return 0.0
    return float((y_pred[normal_mask] == 1).sum() / normal_mask.sum())


def plot_roc(y_true, y_prob, auc_score, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="crimson", lw=2, label=f"AUC = {auc_score:.4f}")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlabel("False Positive Rate (FAR)")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Explainable CCTV Anomaly Detection")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Abnormal"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_far_comparison(std_far, unc_far, save_path):
    labels = ["Standard Inference", "With MC Dropout Filter\n(Objective 5)"]
    values = [std_far * 100, unc_far * 100]
    colors = ["steelblue", "seagreen"]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, values, color=colors, width=0.5)
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.5,
            f"{val:.2f}%",
            ha="center",
            fontweight="bold",
        )
    plt.ylabel("False Alarm Rate (%)")
    plt.title("False Alarm Rate (FAR) Reduction via Uncertainty Filtering")
    plt.ylim(0, max(values) * 1.25 + 2)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/best_model.pt")
    parser.add_argument("--max_clips", type=int, default=3)
    parser.add_argument("--mc_samples", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max_uncertainty", type=float, default=0.15)
    args = parser.parse_args()

    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["project"]["use_amp"] and device.type == "cuda"
    log_dir = cfg["paths"]["logs"]
    os.makedirs(log_dir, exist_ok=True)

    # Load model
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = ExplainableAnomalyFramework(ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load Test dataset
    test_ds = UCFCrimeClipDataset(
        root_dir=cfg["paths"]["raw_data"],
        split="Test",
        clip_length=cfg["data"]["clip_length"],
        frame_size=tuple(cfg["data"]["frame_size"]),
        max_clips_per_video=args.max_clips,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    all_labels = []
    std_probs = []
    unc_probs = []
    unc_preds = []
    unc_stds = []
    review_count = 0

    print(f"Evaluating {len(test_ds)} test clips on {device.type.upper()}...")

    for batch in tqdm(test_loader, desc="Evaluating"):
        rgb = batch["rgb"].to(device, non_blocking=True)
        motion = batch["motion"].to(device, non_blocking=True)
        labels = batch["label"].numpy().astype(int).tolist()

        # 1. Standard deterministic inference
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            out = model(rgb, motion)
            probs = torch.sigmoid(out["logit"]).cpu().numpy().tolist()

        # 2. Uncertainty-aware inference (Objective 5: MC Dropout)
        with torch.amp.autocast("cuda", enabled=use_amp):
            mc_out = predict_with_uncertainty(
                model,
                rgb,
                motion,
                mc_samples=args.mc_samples,
                anomaly_threshold=args.threshold,
                max_uncertainty=args.max_uncertainty,
            )

        all_labels.extend(labels)
        std_probs.extend(probs)
        unc_probs.extend(mc_out["anomaly_score"].cpu().numpy().tolist())
        unc_preds.extend(mc_out["is_anomaly"].cpu().numpy().astype(int).tolist())
        unc_stds.extend(mc_out["uncertainty"].cpu().numpy().tolist())
        review_count += int(mc_out["needs_review"].sum().item())

    # Standard metrics
    std_preds = [1 if p >= args.threshold else 0 for p in std_probs]
    std_auc = roc_auc_score(all_labels, std_probs)
    std_acc = accuracy_score(all_labels, std_preds)
    std_prec = precision_score(all_labels, std_preds, zero_division=0)
    std_rec = recall_score(all_labels, std_preds, zero_division=0)
    std_f1 = f1_score(all_labels, std_preds, zero_division=0)
    std_far = compute_far(all_labels, std_preds)

    # Uncertainty-aware metrics
    unc_auc = roc_auc_score(all_labels, unc_probs)
    unc_acc = accuracy_score(all_labels, unc_preds)
    unc_prec = precision_score(all_labels, unc_preds, zero_division=0)
    unc_rec = recall_score(all_labels, unc_preds, zero_division=0)
    unc_f1 = f1_score(all_labels, unc_preds, zero_division=0)
    unc_far = compute_far(all_labels, unc_preds)
    mean_unc = float(np.mean(unc_stds))

    report = (
        f"=== Explainable CCTV Anomaly Detection — Evaluation Report ===\n"
        f"Checkpoint: {args.ckpt} (Epoch {ckpt.get('epoch', 'N/A')})\n"
        f"Total Test Clips: {len(all_labels)}\n\n"
        f"[1] Standard Inference (Threshold = {args.threshold})\n"
        f"    AUC-ROC:          {std_auc:.4f}\n"
        f"    Accuracy:         {std_acc:.4f}\n"
        f"    Precision:        {std_prec:.4f}\n"
        f"    Recall:           {std_rec:.4f}\n"
        f"    F1-Score:         {std_f1:.4f}\n"
        f"    False Alarm Rate: {std_far:.4f} ({std_far * 100:.2f}%)\n\n"
        f"[2] Uncertainty-Aware Inference (MC Samples = {args.mc_samples}, Max Std = {args.max_uncertainty})\n"
        f"    AUC-ROC:          {unc_auc:.4f}\n"
        f"    Accuracy:         {unc_acc:.4f}\n"
        f"    Precision:        {unc_prec:.4f}\n"
        f"    Recall:           {unc_rec:.4f}\n"
        f"    F1-Score:         {unc_f1:.4f}\n"
        f"    False Alarm Rate: {unc_far:.4f} ({unc_far * 100:.2f}%)\n"
        f"    Mean Uncertainty: {mean_unc:.4f}\n"
        f"    Flagged for Operator Review: {review_count} clips\n"
    )

    print("\n" + report)

    report_path = os.path.join(log_dir, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    plot_roc(all_labels, unc_probs, unc_auc, os.path.join(log_dir, "roc_curve.png"))
    plot_confusion_matrix(
        all_labels,
        unc_preds,
        "Confusion Matrix (Uncertainty-Aware)",
        os.path.join(log_dir, "confusion_matrix.png"),
    )
    plot_far_comparison(std_far, unc_far, os.path.join(log_dir, "far_comparison.png"))

    print(f"Saved report & plots to: {log_dir}/")


if __name__ == "__main__":
    main()