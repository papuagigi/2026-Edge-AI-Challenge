import os
import re
from typing import Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def get_class_names(train_dir: str) -> List[str]:
    """Class index mapping = sorted(os.listdir(train_dir)). Used everywhere."""
    return sorted([d for d in os.listdir(train_dir)
                   if os.path.isdir(os.path.join(train_dir, d))])


def class_to_idx(class_names: List[str]) -> dict:
    return {c: i for i, c in enumerate(class_names)}


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        return np.array(img)


class LabeledImageFolderDataset(Dataset):
    """ImageFolder-like dataset that uses albumentations transform.
    Class indices are taken from `class_names` (built once from train_dir)."""

    def __init__(self, root: str, class_names: List[str],
                 transform: Optional[Callable] = None):
        self.root = root
        self.class_names = class_names
        self.cls2idx = class_to_idx(class_names)
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        for cname in class_names:
            cdir = os.path.join(root, cname)
            if not os.path.isdir(cdir):
                continue
            for fname in sorted(os.listdir(cdir), key=_natural_key):
                if fname.lower().endswith(IMG_EXTS):
                    self.samples.append((os.path.join(cdir, fname),
                                         self.cls2idx[cname]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = _load_rgb(path)
        if self.transform is not None:
            out = self.transform(image=img)
            img = out["image"]
        return img, label


class HiddenTestDataset(Dataset):
    """Flat directory dataset for hidden test. Returns (image, filename)."""

    def __init__(self, root: str, transform: Optional[Callable] = None):
        self.root = root
        self.transform = transform
        files = [f for f in os.listdir(root)
                 if f.lower().endswith(IMG_EXTS)
                 and os.path.isfile(os.path.join(root, f))]
        self.files: List[str] = sorted(files, key=_natural_key)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        fname = self.files[idx]
        img = _load_rgb(os.path.join(self.root, fname))
        if self.transform is not None:
            out = self.transform(image=img)
            img = out["image"]
        return img, fname
