import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.rtfm_mil import RTFMAnomalyModel


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = "outputs/checkpoints/best_rtfm_model.pt"
    feat_dir = "data/clip_features"
    out_dir = "outputs/logs"
    os.makedirs(out_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    X_test = np.load(os.path.join(feat_dir, "test_feats.npy"))
    y_test = np.load(os.path.join(feat_dir, "test_labels.npy"))

    model = RTFMAnomalyModel(feat_dim=ckpt.get("feat_dim", 768), dropout=0.5).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    mean_scores, std_scores = model.predict_with_uncertainty(X_test_t, mc_samples=15)

    topk_vals, topk_idx = torch.topk(mean_scores, k=3, dim=1)
    clip_probs = topk_vals.mean(dim=1).cpu().numpy()
    clip_unc = torch.gather(std_scores, 1, topk_idx).mean(dim=1).cpu().numpy()

    th = float(ckpt.get("best_threshold", 0.42))
    preds = (clip_probs >= th).astype(int)

    auc = roc_auc_score(y_test, clip_probs)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    # False Alarm Rate (FAR) before vs after MC Dropout uncertainty gating
    nor_mask = (y_test == 0)
    raw_far = np.sum(clip_probs[nor_mask] >= th) / np.sum(nor_mask)
    unc_thresh = float(np.percentile(clip_unc, 85))
    confirmed_preds = (clip_probs >= th) & (clip_unc <= unc_thresh)
    filtered_far = np.sum(confirmed_preds[nor_mask]) / np.sum(nor_mask)
    review_count = int(np.sum((clip_probs >= th) & (clip_unc > unc_thresh)))

    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, clip_probs)
    plt.figure(figsize=(6.5, 5))
    plt.plot(fpr, tpr, color="#1f77b4", lw=2.2, label=f"CLIP ViT-B/16 + RTFM (AUC = {auc*100:.2f}%)")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — UCF-Crime Test Set")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curve.png"), dpi=200)
    plt.close()

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Anomaly"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix (Threshold = {th:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # 3. FAR Reduction Chart
    plt.figure(figsize=(6, 4.5))
    bars = plt.bar(
        ["Standard Thresholding", "MC Dropout Uncertainty Filter"],
        [raw_far * 100, filtered_far * 100],
        color=["#d62728", "#2ca02c"],
        width=0.5,
    )
    for b in bars:
        plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}%", ha="center", fontweight="bold")
    plt.ylabel("False Alarm Rate (%)")
    plt.title("False Alarm Rate (FAR) Reduction via MC Dropout")
    plt.ylim(0, max(raw_far * 100 * 1.25, 5))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "far_comparison.png"), dpi=200)
    plt.close()

    # 4. Evaluation Report Text
    report = (
        "=== Explainable CCTV Anomaly Detection (CLIP ViT-B/16 + RTFM MIL) ===\n"
        f"Test Clips Evaluated : {len(y_test)}\n"
        f"Optimal Threshold    : {th:.2f}\n"
        f"AUC-ROC              : {auc*100:.2f}%\n"
        f"Accuracy             : {acc*100:.2f}%\n"
        f"Precision            : {prec*100:.2f}%\n"
        f"Recall               : {rec*100:.2f}%\n"
        f"F1-Score             : {f1*100:.2f}%\n"
        f"Raw FAR              : {raw_far*100:.2f}%\n"
        f"Filtered FAR         : {filtered_far*100:.2f}% ({review_count} borderline clips routed to Operator Review)\n"
    )
    with open(os.path.join(out_dir, "evaluation_report.txt"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    evaluate()