import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def find_image_path(images_dir, image_id):
    direct_candidate = images_dir / image_id
    if direct_candidate.exists() and direct_candidate.is_file():
        return direct_candidate # Pour les images sans extension

    for candidate in images_dir.glob(f"{image_id}.*"):
        if candidate.is_file():
            return candidate # Pour toutes les autres extensions
        
    return None


def read_train_rows(csv_path):
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_test_rows(csv_path):
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_label_mapping(rows):
    classes = sorted({row["Class"] for row in rows})
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    idx_to_class = {idx: label for label, idx in class_to_idx.items()}
    return class_to_idx, idx_to_class


def build_train_samples(rows, images_dir, class_to_idx):
    samples = []
    missing_ids = []

    for row in rows:
        image_id = row["Id"]
        image_path = find_image_path(images_dir, image_id)
        if image_path is None:
            missing_ids.append(image_id)
            continue
        if not is_valid_image(image_path):
            missing_ids.append(image_id)
            continue
        samples.append((image_path, class_to_idx[row["Class"]]))
    return samples, missing_ids


def build_test_samples(rows, images_dir):
    samples = []
    missing_ids = []

    for row in rows:
        image_id = row["Id"]
        image_path = find_image_path(images_dir, image_id)
        if image_path is None:
            missing_ids.append(image_id)
            continue
        if not is_valid_image(image_path):
            missing_ids.append(image_id)
            continue
        samples.append((image_path, image_id))
    return samples, missing_ids


def is_valid_image(image_path):
    try:
        with Image.open(image_path) as image:
            image.verify()
        return True
    except Exception:
        return False


class CoinTrainDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class CoinTestDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, image_id = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, image_id
