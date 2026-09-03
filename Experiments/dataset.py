"""
PlantDoc dataset: class discovery, sample collection, transforms, and DataLoader factory.
"""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from sklearn.model_selection import train_test_split

from config import TRAIN_DIR, TEST_DIR, DROP_CLASSES, VAL_SPLIT, RANDOM_SEED

# ImageNet statistics for pre-trained model normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Class / index helpers ──────────────────────────────────────────────────────

def get_classes(root: Path, drop: set = DROP_CLASSES):
    """Return sorted class list and class→index dict from a folder-per-class root."""
    classes = sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and d.name not in drop
    )
    return classes, {c: i for i, c in enumerate(classes)}


def collect_samples(root: Path, class_to_idx: dict):
    """Walk root and return [(abs_path, label_idx), ...] for every image found."""
    samples = []
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    for cls_name, idx in class_to_idx.items():
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in cls_dir.iterdir():
            if img_path.suffix.lower() in IMG_EXTS:
                samples.append((str(img_path), idx))
    return samples


# ── Dataset class ─────────────────────────────────────────────────────────────

class PlantDocDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples     # [(path, label_idx), ...]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, Path(path).name   # filename used in artifact generation


# ── Transforms ────────────────────────────────────────────────────────────────

def get_transforms(model_name: str, is_train: bool) -> T.Compose:
    """
    Returns the appropriate transform pipeline for the given model.

    EfficientNet-B3 → 300×300, standard augmentation.
    ConvNeXt-Tiny   → 224×224, RandAugment added for training.
    """
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if model_name == "efficientnet_b3":
        size = 300
        if is_train:
            return T.Compose([
                T.Resize((size, size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(20),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                T.ToTensor(),
                norm,
            ])
        return T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            norm,
        ])

    elif model_name == "convnext_tiny":
        size = 224
        if is_train:
            return T.Compose([
                T.Resize((size + 32, size + 32)),
                T.RandomCrop(size),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(20),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                T.RandAugment(num_ops=2, magnitude=9),
                T.ToTensor(),
                norm,
            ])
        return T.Compose([
            T.Resize(int(size * 256 / 224)),   # 256 for 224 crop
            T.CenterCrop(size),
            T.ToTensor(),
            norm,
        ])

    raise ValueError(f"Unknown model_name: {model_name}")


# ── Dataset factory ───────────────────────────────────────────────────────────

def build_datasets(model_name: str):
    """
    Build train / val / test splits.

    Train and val come from TRAIN_DIR with a stratified 85/15 split.
    Test comes from TEST_DIR (held-out; never touched during training).
    Classes are determined from TRAIN_DIR (after dropping unusable classes).

    Returns:
        train_ds, val_ds, test_ds, classes (list), class_to_idx (dict)
    """
    classes, class_to_idx = get_classes(TRAIN_DIR)

    all_train   = collect_samples(TRAIN_DIR, class_to_idx)
    test_samples = collect_samples(TEST_DIR, class_to_idx)

    # Stratified split of the training pool
    paths, labels = zip(*all_train)
    tr_paths, va_paths, tr_labels, va_labels = train_test_split(
        paths, labels,
        test_size    = VAL_SPLIT,
        random_state = RANDOM_SEED,
        stratify     = labels,
    )

    train_tf = get_transforms(model_name, is_train=True)
    eval_tf  = get_transforms(model_name, is_train=False)

    train_ds = PlantDocDataset(list(zip(tr_paths, tr_labels)), train_tf)
    val_ds   = PlantDocDataset(list(zip(va_paths, va_labels)), eval_tf)
    test_ds  = PlantDocDataset(test_samples,                   eval_tf)

    return train_ds, val_ds, test_ds, classes, class_to_idx


# ── Class-weight helper ───────────────────────────────────────────────────────

def compute_class_weights(samples, num_classes: int) -> torch.Tensor:
    """
    Inverse-frequency weights for Focal / Weighted-CE loss.
    Normalised so the mean weight equals 1.
    """
    counts = torch.zeros(num_classes)
    for _, label in samples:
        counts[label] += 1
    counts   = counts.clamp(min=1.0)
    weights  = 1.0 / counts
    weights  = weights / weights.mean()   # keep scale ~ 1
    return weights
