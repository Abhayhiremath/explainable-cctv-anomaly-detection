import os
import re
from collections import defaultdict
from PIL import Image
import torch
from torch.utils.data import Dataset
from data.dataloaders.transforms import ClipTransform


CLASS_NAMES = [
    "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
    "Fighting", "NormalVideos", "RoadAccidents", "Robbery",
    "Shooting", "Shoplifting", "Stealing", "Vandalism"
]


class UCFCrimeClipDataset(Dataset):
    """
    Loads pre-extracted UCF-Crime PNG frames grouped by video ID into
    temporal clips [T, 3, H, W] + motion cues [T, 3, H, W] for multimodal fusion.
    """
    def __init__(
        self,
        root_dir: str,
        split: str = "Train",
        clip_length: int = 16,
        frame_size=(224, 224),
        max_clips_per_video: int = 5,
    ):
        self.split_dir = os.path.join(root_dir, split)
        self.clip_length = clip_length
        self.is_train = split.lower() == "train"
        self.transform = ClipTransform(frame_size=frame_size, is_train=self.is_train)

        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
        self.samples = []  # List of (frame_paths_list, binary_label, class_idx, video_id)

        self._build_index(max_clips_per_video)

    def _parse_frame_filename(self, filename: str):
        # Example: Abuse028_x264_1000.png -> video_id="Abuse028_x264", frame_num=1000
        match = re.match(r"(.+)_(\d+)\.(png|jpg|jpeg)$", filename, re.IGNORECASE)
        if not match:
            return None, -1
        return match.group(1), int(match.group(2))

    def _build_index(self, max_clips_per_video: int):
        for class_name in sorted(os.listdir(self.split_dir)):
            class_dir = os.path.join(self.split_dir, class_name)
            if not os.path.isdir(class_dir) or class_name not in self.class_to_idx:
                continue

            binary_label = 0.0 if class_name == "NormalVideos" else 1.0
            class_idx = self.class_to_idx[class_name]

            videos = defaultdict(list)
            for fname in os.listdir(class_dir):
                vid_id, frame_num = self._parse_frame_filename(fname)
                if vid_id is not None:
                    videos[vid_id].append((frame_num, os.path.join(class_dir, fname)))

            for vid_id, frames in videos.items():
                frames.sort(key=lambda x: x[0])
                paths = [p for _, p in frames]
                total = len(paths)

                if total == 0:
                    continue

                # Slice video into non-overlapping temporal clips
                if total < self.clip_length:
                    # Pad by repeating last frame if video is shorter than clip_length
                    padded = paths + [paths[-1]] * (self.clip_length - total)
                    self.samples.append((padded, binary_label, class_idx, vid_id))
                else:
                    step = max(self.clip_length, total // max_clips_per_video)
                    count = 0
                    for start in range(0, total - self.clip_length + 1, step):
                        clip_paths = paths[start : start + self.clip_length]
                        self.samples.append((clip_paths, binary_label, class_idx, vid_id))
                        count += 1
                        if count >= max_clips_per_video:
                            break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_paths, binary_label, class_idx, vid_id = self.samples[idx]

        pil_frames = [Image.open(p).convert("RGB") for p in frame_paths]
        rgb_clip = self.transform(pil_frames)  # [T, 3, H, W]

        # Motion modality: temporal frame difference (fast, real-time friendly)
        motion_clip = torch.zeros_like(rgb_clip)
        motion_clip[1:] = torch.abs(rgb_clip[1:] - rgb_clip[:-1])

        return {
            "rgb": rgb_clip,
            "motion": motion_clip,
            "label": torch.tensor(binary_label, dtype=torch.float32),
            "class_idx": torch.tensor(class_idx, dtype=torch.long),
            "video_id": vid_id,
        }