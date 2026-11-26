import os
import argparse
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm

from data.dataloaders.dataset import UCFCrimeClipDataset
from src.models.full_framework import ExplainableAnomalyFramework
from training.losses import AnomalyDetectionLoss


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def compute_false_alarm_rate(y_true, y_prob, threshold=0.5):
    y_true = np.array(y_true)
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    normal_mask = y_true == 0
    if normal_mask.sum() == 0:
        return 0.0
    false_positives = (y_pred[normal_mask] == 1).sum()
    return float(false_positives / normal_mask.sum())


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, use_amp):
    model.train()
    total_loss = 0.0

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch in pbar:
        rgb = batch["rgb"].to(device, non_blocking=True)
        motion = batch["motion"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(rgb, motion)
            loss, cls_l, sm_l = criterion(out["logit"], labels, out["temp_weights"])

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_probs = []

    pbar = tqdm(loader, desc="Val  ", leave=False)
    for batch in pbar:
        rgb = batch["rgb"].to(device, non_blocking=True)
        motion = batch["motion"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(rgb, motion)
            loss, _, _ = criterion(out["logit"], labels, out["temp_weights"])
            probs = torch.sigmoid(out["logit"])

        total_loss += loss.item()
        all_labels.extend(labels.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / max(len(loader), 1)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    acc = accuracy_score(all_labels, [1 if p >= 0.5 else 0 for p in all_probs])
    far = compute_false_alarm_rate(all_labels, all_probs, threshold=0.5)

    return avg_loss, auc, acc, far


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs in config.yaml")
    parser.add_argument("--max_clips", type=int, default=3, help="Max clips sampled per video")
    args = parser.parse_args()

    with open("configs/config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    with open("configs/model_config.yaml", "r") as f:
        model_cfg = yaml.safe_load(f)

    set_seed(cfg["project"]["seed"])
    device = torch.device(cfg["project"]["device"] if torch.cuda.is_available() else "cpu")
    use_amp = cfg["project"]["use_amp"] and device.type == "cuda"

    os.makedirs(cfg["paths"]["checkpoints"], exist_ok=True)

    # Datasets & DataLoaders
    train_ds = UCFCrimeClipDataset(
        root_dir=cfg["paths"]["raw_data"],
        split="Train",
        clip_length=cfg["data"]["clip_length"],
        frame_size=tuple(cfg["data"]["frame_size"]),
        max_clips_per_video=args.max_clips,
    )
    val_ds = UCFCrimeClipDataset(
        root_dir=cfg["paths"]["raw_data"],
        split="Test",
        clip_length=cfg["data"]["clip_length"],
        frame_size=tuple(cfg["data"]["frame_size"]),
        max_clips_per_video=args.max_clips,
    )

    print(f"Loaded Train clips: {len(train_ds)} | Test/Val clips: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    # Model, Loss, Optimizer, Scheduler
    model = ExplainableAnomalyFramework(model_cfg).to(device)
    criterion = AnomalyDetectionLoss(pos_weight=1.0, smooth_lambda=0.01)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    epochs = args.epochs if args.epochs is not None else cfg["training"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = 0.0
    patience_counter = 0
    patience_limit = cfg["training"]["early_stopping_patience"]
    best_ckpt_path = os.path.join(cfg["paths"]["checkpoints"], "best_model.pt")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, use_amp)
        val_loss, val_auc, val_acc, val_far = evaluate(model, val_loader, criterion, device, use_amp)
        scheduler.step()

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f} | FAR: {val_far:.4f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc": val_auc,
                    "model_cfg": model_cfg,
                },
                best_ckpt_path,
            )
            print(f"  -> Saved new best checkpoint (AUC: {best_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    print(f"Training complete. Best Val AUC: {best_auc:.4f} | Saved at: {best_ckpt_path}")


if __name__ == "__main__":
    main()