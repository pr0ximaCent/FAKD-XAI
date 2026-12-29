"""Brain Tumor MRI dataset: folders of images, one folder per class.

data/brain-tumor-mri/
    Training/{glioma,meningioma,notumor,pituitary}/*.jpg
    Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
"""

import hashlib
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
MEAN = STD = (0.5, 0.5, 0.5)


def list_images(folder):
    """Return a table with one row per image: path and class name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} not found. Run: python scripts/download_data.py")
    rows = [
        {"path": str(p), "label": d.name}
        for d in sorted(folder.iterdir())
        if d.is_dir()
        for p in sorted(d.iterdir())
        if p.suffix.lower() in IMAGE_TYPES
    ]
    if not rows:
        raise ValueError(f"no images inside {folder}")
    return pd.DataFrame(rows)


def make_splits(data_dir, val_fraction=0.2, seed=42):
    """Training folder -> train + validation (same class balance). Testing folder -> test."""
    root = Path(data_dir)
    full, test = list_images(root / "Training"), list_images(root / "Testing")
    train, val = train_test_split(
        full, test_size=val_fraction, random_state=seed, stratify=full["label"]
    )
    return tuple(t.reset_index(drop=True) for t in (train, val, test))


def exact_duplicates(train, test):
    """Test images whose file content also appears in the training table."""
    digest = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
    seen = set(train["path"].map(digest))
    return test[test["path"].map(digest).isin(seen)]


def load_rgb(path):
    """Open any image as RGB. Transparent areas become white."""
    image = Image.open(path)
    if image.mode == "RGBA":
        white = Image.new("RGB", image.size, (255, 255, 255))
        white.paste(image, mask=image.split()[3])
        return white
    return image.convert("RGB")


def build_transform(size=224, train=False):
    steps = [transforms.Resize((size, size))]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(15)]
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class MRIDataset(Dataset):
    def __init__(self, table, classes, transform):
        self.table = table.reset_index(drop=True)
        self.index = {name: i for i, name in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        return self.transform(load_rgb(row["path"])), self.index[row["label"]]


def make_loaders(cfg, limit=None, workers=2):
    """Return the three loaders and the class names. `limit` keeps only a few images."""
    train, val, test = make_splits(cfg.data_dir, cfg.val_fraction, cfg.seed)
    classes = sorted(train["label"].unique())
    if limit:
        take = lambda t, n: t.groupby("label").head(max(1, n // len(classes)))
        train, val, test = take(train, limit), take(val, limit // 2), take(test, limit // 2)

    def loader(table, is_train):
        data = MRIDataset(table, classes, build_transform(cfg.image_size, is_train))
        return DataLoader(
            data,
            batch_size=cfg.batch_size,
            shuffle=is_train,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )

    return loader(train, True), loader(val, False), loader(test, False), classes
