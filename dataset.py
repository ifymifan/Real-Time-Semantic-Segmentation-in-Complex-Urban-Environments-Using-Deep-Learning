import os

import cv2
import torch
from torch.utils.data import Dataset


class CityscapesDataset(Dataset):

    def __init__(self, image_dir, mask_dir, image_size=(512, 1024)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size

        if not os.path.isdir(image_dir):
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        if not os.path.isdir(mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

        self.images = sorted(
            name for name in os.listdir(image_dir)
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        self.masks = sorted(
            name for name in os.listdir(mask_dir)
            if name.lower().endswith((".png", ".jpg", ".jpeg"))
        )

        if not self.images:
            raise ValueError(f"No images found in {image_dir}")
        if len(self.images) != len(self.masks):
            raise ValueError(
                f"Image/mask count mismatch: {len(self.images)} images, "
                f"{len(self.masks)} masks"
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.masks[index])

        image = cv2.imread(image_path)
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")

        height, width = self.image_size
        image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2, 0, 1).float().div(255.0)
        mask = torch.from_numpy(mask).long()

        return image, mask