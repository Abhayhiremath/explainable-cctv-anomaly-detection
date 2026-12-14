import os
import sys
from pathlib import Path
import numpy as np
import torch
import timm
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dataloaders.dataset import UCFCrimeClipDataset


def extract_split(split: str, out_dir: str, clip_length: int = 16, max_clips: int = 4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting CLIP ViT-B/16 features for [{split}] on {device}...")

    # Pretrained CLIP ViT-B/16 via timm (768-dim features)
    backbone = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True, num_classes=0).to(device)
    backbone.eval()

    ds = UCFCrimeClipDataset("data/raw", split=split, clip_length=clip_length, max_clips_per_video=max_clips)
    os.makedirs(out_dir, exist_ok=True)

    feats_list, labels_list, ids_list = [], [], []
    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc=f"{split}"):
            sample = ds[i]
            rgb = sample["rgb"].to(device)  # (T, 3, 224, 224)
            f = backbone(rgb).cpu().numpy()  # (T, 768)
            feats_list.append(f.astype(np.float32))
            labels_list.append(float(sample["label"].item()))
            ids_list.append(sample["video_id"])

    np.save(os.path.join(out_dir, f"{split.lower()}_feats.npy"), np.stack(feats_list))
    np.save(os.path.join(out_dir, f"{split.lower()}_labels.npy"), np.array(labels_list, dtype=np.float32))
    np.save(os.path.join(out_dir, f"{split.lower()}_ids.npy"), np.array(ids_list))
    print(f"Saved {len(feats_list)} clips to {out_dir}")


if __name__ == "__main__":
    extract_split("Train", "data/clip_features", clip_length=16, max_clips=4)
    extract_split("Test", "data/clip_features", clip_length=16, max_clips=2)