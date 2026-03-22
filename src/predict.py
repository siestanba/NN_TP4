import csv
import json

import torch
from torch.utils.data import DataLoader

from config import Config
from dataset import CoinTestDataset, build_test_samples, read_test_rows
from model_alexnet import build_alexnet
from transforms import get_eval_transforms
from utils import get_device


@torch.no_grad()
def main() -> None:
    cfg = Config()
    cfg.submissions_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = cfg.checkpoints_dir / "best_alexnet.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not cfg.label_mapping_path.exists():
        raise FileNotFoundError(f"Label mapping not found: {cfg.label_mapping_path}")

    with cfg.label_mapping_path.open("r", encoding="utf-8") as f:
        idx_to_class_raw = json.load(f)["idx_to_class"]
    idx_to_class = {int(k): v for k, v in idx_to_class_raw.items()}

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_alexnet(num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])

    device = get_device()
    model = model.to(device)
    model.eval()

    test_rows = read_test_rows(cfg.test_csv)
    test_samples, missing_ids = build_test_samples(test_rows, cfg.test_images_dir)
    if missing_ids:
        print(f"Warning: {len(missing_ids)} test images were missing and ignored.")

    loader = DataLoader(
        CoinTestDataset(test_samples, transform=get_eval_transforms(cfg.image_size)),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    predictions = {}
    for images, image_ids in loader:
        images = images.to(device)
        logits = model(images)
        pred_idx = logits.argmax(dim=1).cpu().tolist()
        for image_id, idx in zip(image_ids, pred_idx):
            predictions[str(image_id)] = idx_to_class[idx]

    submission_path = cfg.submissions_dir / "submission.csv"
    with submission_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Class"])
        for row in test_rows:
            image_id = str(row["Id"])
            writer.writerow([image_id, predictions.get(image_id, "placeholder")])

    print(f"Submission saved to {submission_path}")


if __name__ == "__main__":
    main()
