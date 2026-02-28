import random
import pandas as pd
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

class CSVFullDataset(Dataset):
    """Full-image dataset used for SRCNN, validation & fine-tune."""

    def __init__(self, csv_path, train=False):
        if isinstance(csv_path, (list, tuple)):
            self.df = pd.DataFrame(csv_path)
        else:
            self.df = pd.read_csv(str(csv_path))
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Open and convert to RGB (standardizes 0-255 range)
        lr = Image.open(row["lr"]).convert("RGB")
        hr = Image.open(row["hr"]).convert("RGB")
        
        # TF.to_tensor automatically divides 0-255 images by 255.0
        # resulting in a FloatTensor range [0.0, 1.0]
        lr_t = TF.to_tensor(lr)
        hr_t = TF.to_tensor(hr)
        
        return lr_t, hr_t


class PatchDataset(Dataset):
    """Patch-based dataset for SRResNet training."""

    def __init__(self, csv_path, lr_patch=64, scale=4, train=True):
        if isinstance(csv_path, (list, tuple)):
            self.df = pd.DataFrame(csv_path)
        else:
            self.df = pd.read_csv(str(csv_path))
        self.lr_patch = lr_patch
        self.scale = scale
        self.hr_patch = lr_patch * scale
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        lr = Image.open(row["lr"]).convert("RGB")
        hr = Image.open(row["hr"]).convert("RGB")
        w, h = lr.size

        # Random Crop Logic
        if w < self.lr_patch or h < self.lr_patch:
            # If image is too small, resize it up (fallback)
            lr_crop = TF.resize(lr, (self.lr_patch, self.lr_patch))
            hr_crop = TF.resize(hr, (self.hr_patch, self.hr_patch))
        else:
            x = random.randint(0, w - self.lr_patch)
            y = random.randint(0, h - self.lr_patch)
            
            lr_crop = lr.crop((x, y, x + self.lr_patch, y + self.lr_patch))
            hr_crop = hr.crop(
                (
                    x * self.scale,
                    y * self.scale,
                    (x + self.lr_patch) * self.scale,
                    (y + self.lr_patch) * self.scale,
                )
            )

        # Augmentation (Flips)
        if self.train:
            if random.random() < 0.5:
                lr_crop = lr_crop.transpose(Image.FLIP_LEFT_RIGHT)
                hr_crop = hr_crop.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                lr_crop = lr_crop.transpose(Image.FLIP_TOP_BOTTOM)
                hr_crop = hr_crop.transpose(Image.FLIP_TOP_BOTTOM)

        return TF.to_tensor(lr_crop), TF.to_tensor(hr_crop)