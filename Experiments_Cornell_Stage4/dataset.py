"""
Cornell dataset: class discovery, sample collection, transforms, and DataLoader factory.

The dataset lives in DatasetReal/Stage4_copy/ with three subfolders
(Early_Blight, Late_Blight, Septoria_Leaf_Spot), each containing PNG images.
There is no predefined train/test split, so we create a stratified
80/10/10 split programmatically.
"""
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from sklearn.model_selection import train_test_split

from config import (
    DATASET_ROOT, DISEASE_CLASSES,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, RANDOM_SEED,
)

# ImageNet statistics for pre-trained model normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ── Class / index helpers ──────────────────────────────────────────────────────

def get_classes() -> tuple[list[str], dict[str, int]]:
    """Return sorted class list and class→index dict for the 3 Cornell classes."""
    classes = DISEASE_CLASSES  # ["Early_Blight", "Late_Blight", "Septoria_Leaf_Spot"]
    return classes, {c: i for i, c in enumerate(classes)}


def collect_samples_from_folder(root: Path, class_to_idx: dict) -> list[tuple[str, int]]:
    """
    Walk root subfolders and return [(abs_path, label_idx), ...] for every image.

    Expected structure:
        root/
          Early_Blight/        *.png
          Late_Blight/         *.png
          Septoria_Leaf_Spot/  *.png
    """
    samples = []
    for cls_name, idx in class_to_idx.items():
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            # Skip macOS resource fork files (._*.png) and hidden files
            if img_path.name.startswith('._'):
                continue
            if img_path.suffix.lower() in IMG_EXTS and img_path.is_file():
                samples.append((str(img_path), idx))
    return samples


# ── Dataset class ─────────────────────────────────────────────────────────────

class CornellDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples     # [(path, label_idx), ...]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Skip corrupt/unreadable files (e.g. macOS ._ resource forks)
            print(f"  [WARN] Skipping unreadable image: {path}")
            return self.__getitem__((idx + 1) % len(self.samples))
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
    Build train / val / test splits from the Cornell dataset.

    Since no predefined split exists, we create a stratified
    80/10/10 split (train/val/test) with a fixed random seed for reproducibility.

    Returns:
        train_ds, val_ds, test_ds, classes (list), class_to_idx (dict)
    """
    classes, class_to_idx = get_classes()

    all_samples = collect_samples_from_folder(DATASET_ROOT, class_to_idx)
    print(f"  Total samples collected: {len(all_samples)}")

    if not all_samples:
        print(f"\n  [ERROR] No images found in: {DATASET_ROOT}")
        print(f"          Expected subfolders: {list(class_to_idx.keys())}")
        print(f"          Resolved path exists: {DATASET_ROOT.exists()}")
        if DATASET_ROOT.exists():
            print(f"          Contents: {list(DATASET_ROOT.iterdir())}")
        else:
            print(f"          Path does NOT exist — check config.py DATASET_ROOT.")
            print(f"          On the server, the project root is derived from")
            print(f"          the location of this Experiments_Cornell_Dataset_Stage4/ folder.")
        raise FileNotFoundError(
            f"No images found in {DATASET_ROOT}. "
            f"Ensure the dataset is downloaded and folders are named: "
            f"{list(class_to_idx.keys())}"
        )

    # Split paths and labels
    paths, labels = zip(*all_samples)

    # First split: train vs. (val + test)
    tr_paths, holdout_paths, tr_labels, holdout_labels = train_test_split(
        paths, labels,
        test_size    = VAL_SPLIT + TEST_SPLIT,
        random_state = RANDOM_SEED,
        stratify     = labels,
    )

    # Second split: val vs. test from the holdout
    val_ratio_of_holdout = VAL_SPLIT / (VAL_SPLIT + TEST_SPLIT)
    va_paths, te_paths, va_labels, te_labels = train_test_split(
        holdout_paths, holdout_labels,
        test_size    = 1.0 - val_ratio_of_holdout,
        random_state = RANDOM_SEED,
        stratify      = holdout_labels,
    )

    train_tf = get_transforms(model_name, is_train=True)
    eval_tf  = get_transforms(model_name, is_train=False)

    train_ds = CornellDataset(list(zip(tr_paths, tr_labels)), train_tf)
    val_ds   = CornellDataset(list(zip(va_paths, va_labels)), eval_tf)
    test_ds  = CornellDataset(list(zip(te_paths, te_labels)), eval_tf)

    # Print split summary
    from collections import Counter
    tr_counts = Counter(tr_labels)
    va_counts = Counter(va_labels)
    te_counts = Counter(te_labels)
    print(f"\n  Stratified split summary:")
    print(f"  {'Class':<8} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print(f"  {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    for i, cls in enumerate(classes):
        total = tr_counts.get(i, 0) + va_counts.get(i, 0) + te_counts.get(i, 0)
        print(f"  {cls:<8} {tr_counts.get(i,0):>8} {va_counts.get(i,0):>8} "
              f"{te_counts.get(i,0):>8} {total:>8}")
    print(f"  {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8}")
    print(f"  {'Total':<8} {len(train_ds):>8} {len(val_ds):>8} "
          f"{len(test_ds):>8} {len(all_samples):>8}\n")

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