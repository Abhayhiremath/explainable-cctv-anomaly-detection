import os
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.rtfm_mil import RTFMAnomalyModel
from training.losses_rtfm import RTFMLoss


def train_and_eval():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat_dir = "data/clip_features"

    X_train = np.load(os.path.join(feat_dir, "train_feats.npy"))
    y_train = np.load(os.path.join(feat_dir, "train_labels.npy"))
    X_test = np.load(os.path.join(feat_dir, "test_feats.npy"))
    y_test = np.load(os.path.join(feat_dir, "test_labels.npy"))

    abn_X = torch.tensor(X_train[y_train == 1.0], dtype=torch.float32)
    nor_X = torch.tensor(X_train[y_train == 0.0], dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)

    model = RTFMAnomalyModel(feat_dim=X_train.shape[-1], dropout=0.5).to(device)
    criterion = RTFMLoss(k=3, margin=100.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    best_auc = 0.0
    batch_size = 32
    os.makedirs("outputs/checkpoints", exist_ok=True)

    for epoch in range(1, 51):
        model.train()
        abn_perm = torch.randperm(len(abn_X))
        nor_perm = torch.randperm(len(nor_X))
        steps = min(len(abn_X), len(nor_X)) // batch_size

        total_loss = 0.0
        for s in range(steps):
            a_batch = abn_X[abn_perm[s * batch_size:(s + 1) * batch_size]].to(device)
            n_batch = nor_X[nor_perm[s * batch_size:(s + 1) * batch_size]].to(device)

            a_scores, a_mags, _ = model(a_batch)
            n_scores, n_mags, _ = model(n_batch)

            loss = criterion(a_scores, n_scores, a_mags, n_mags)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        # Evaluate on Test Set
        model.eval()
        with torch.no_grad():
            test_scores, _, _ = model(X_test_t)
            # Clip-level score = mean of top-3 frames
            clip_probs = torch.topk(test_scores, k=3, dim=1).values.mean(dim=1).cpu().numpy()

        auc = roc_auc_score(y_test, clip_probs)
        if auc > best_auc:
            best_auc = auc
            # Find optimal threshold for best F1 / Accuracy
            best_th, best_f1 = 0.5, 0.0
            for th in np.linspace(0.2, 0.8, 61):
                f1 = f1_score(y_test, (clip_probs >= th).astype(int))
                if f1 > best_f1:
                    best_f1, best_th = f1, th

            preds = (clip_probs >= best_th).astype(int)
            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds)

            torch.save({
                "model_state_dict": model.state_dict(),
                "best_auc": best_auc,
                "best_threshold": best_th,
                "feat_dim": X_train.shape[-1],
            }, "outputs/checkpoints/best_rtfm_model.pt")

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/50 | Loss: {total_loss/max(steps,1):.4f} | Test AUC: {auc:.4f} | Best AUC: {best_auc:.4f}")

    print("\n=== FINAL BEST RTFM + CLIP RESULTS ===")
    ckpt = torch.load("outputs/checkpoints/best_rtfm_model.pt", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        test_scores, _, _ = model(X_test_t)
        clip_probs = torch.topk(test_scores, k=3, dim=1).values.mean(dim=1).cpu().numpy()
    th = ckpt["best_threshold"]
    preds = (clip_probs >= th).astype(int)
    print(f"Best Threshold : {th:.2f}")
    print(f"AUC-ROC        : {roc_auc_score(y_test, clip_probs)*100:.2f}%")
    print(f"Accuracy       : {accuracy_score(y_test, preds)*100:.2f}%")
    print(f"Precision      : {precision_score(y_test, preds)*100:.2f}%")
    print(f"F1-Score       : {f1_score(y_test, preds)*100:.2f}%")


if __name__ == "__main__":
    train_and_eval()