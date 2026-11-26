import random
import torch
from torchvision import transforms
from torchvision.transforms import functional as F


class ClipTransform:
    """
    Applies consistent spatial transforms across all frames in a video clip,
    with illumination and occlusion augmentations during training.
    """
    def __init__(self, frame_size=(224, 224), is_train: bool = True):
        self.frame_size = frame_size
        self.is_train = is_train
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.random_erasing = transforms.RandomErasing(p=0.25, scale=(0.02, 0.15))

    def __call__(self, frames):
        """
        Args:
            frames: list of PIL Images of length T
        Returns:
            Tensor of shape [T, 3, H, W]
        """
        do_flip = self.is_train and random.random() < 0.5
        brightness = random.uniform(0.7, 1.3) if self.is_train else 1.0
        contrast = random.uniform(0.7, 1.3) if self.is_train else 1.0

        processed = []
        for img in frames:
            img = F.resize(img, self.frame_size)
            if do_flip:
                img = F.hflip(img)
            if self.is_train:
                # Simulates CCTV lighting & illumination variations
                img = F.adjust_brightness(img, brightness)
                img = F.adjust_contrast(img, contrast)

            tensor = F.to_tensor(img)
            tensor = F.normalize(tensor, mean=self.mean, std=self.std)

            if self.is_train:
                # Simulates partial occlusions in crowded CCTV scenes
                tensor = self.random_erasing(tensor)

            processed.append(tensor)

        return torch.stack(processed, dim=0)  # [T, 3, H, W]