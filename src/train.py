import csv
import json
import random
from collections import Counter

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from dataset import CoinTrainDataset, build_label_mapping, build_train_samples, read_train_rows
from evaluate import evaluate
from model_alexnet import build_alexnet
from transforms import get_eval_transforms, get_train_transforms
from utils import get_device, set_seed


def save_history_csv(history, csv_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        for row in history:
            writer.writerow(
                [
                    row["epoch"],
                    f"{row['train_loss']:.6f}",
                    f"{row['train_acc']:.6f}",
                    f"{row['val_loss']:.6f}",
                    f"{row['val_acc']:.6f}",
                ]
            )


def save_curves_plot(history, png_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Warning: plotting skipped (matplotlib unavailable): {exc}")
        return

    png_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, marker="o", label="train_loss")
    axes[0].plot(epochs, val_loss, marker="o", label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="train_acc")
    axes[1].plot(epochs, val_acc, marker="o", label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)


def split_samples_stratified(samples, val_ratio, seed):
    by_label = {}
    for sample in samples:
        label = sample[1]
        if label not in by_label:
            by_label[label] = []
        by_label[label].append(sample)

    rng = random.Random(seed)
    train_samples = []
    val_samples = []

    for label in sorted(by_label.keys()):
        label_samples = by_label[label]
        rng.shuffle(label_samples)

        if len(label_samples) <= 1:
            n_val = 0
        else:
            n_val = int(round(len(label_samples) * val_ratio))
            n_val = max(1, n_val)
            n_val = min(n_val, len(label_samples) - 1)

        val_samples.extend(label_samples[:n_val])
        train_samples.extend(label_samples[n_val:])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


def main():
    cfg = Config()
    set_seed(cfg.seed)
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg.logs_dir.mkdir(parents=True, exist_ok=True)

    rows = read_train_rows(cfg.train_csv)
    class_to_idx, idx_to_class = build_label_mapping(rows)
    samples, missing_ids = build_train_samples(rows, cfg.train_images_dir, class_to_idx)
    train_samples, val_samples = split_samples_stratified(samples, cfg.val_ratio, cfg.seed)

    train_counts = Counter(label for _, label in train_samples)
    val_counts = Counter(label for _, label in val_samples)
    effective_val_ratio = len(val_samples) / max(1, len(samples))

    print(f"Train rows in CSV: {len(rows)}")
    print(f"Classes: {len(class_to_idx)}")
    print(f"Missing images ignored: {len(missing_ids)}")
    if missing_ids:
        print("Missing Ids:", ", ".join(missing_ids))
    print(f"Train split: {len(train_samples)} | Val split: {len(val_samples)}")
    print(f"Observed val ratio: {effective_val_ratio:.4f}")
    print(f"Classes in train split: {len(train_counts)} | Classes in val split: {len(val_counts)}")

    train_dataset = CoinTrainDataset(train_samples, transform=get_train_transforms(cfg.image_size))
    val_dataset = CoinTrainDataset(val_samples, transform=get_eval_transforms(cfg.image_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    device = get_device()
    model = build_alexnet(num_classes=len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    best_val_acc = 0.0
    best_ckpt_path = cfg.checkpoints_dir / "best_alexnet.pt"
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += batch_size

            progress.set_postfix(train_loss=running_loss / seen, train_acc=running_correct / seen)

        train_loss = running_loss / seen if seen else 0.0
        train_acc = running_correct / seen if seen else 0.0
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        save_history_csv(history, cfg.history_csv_path)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({"model_state_dict": model.state_dict(), "num_classes": len(class_to_idx)}, best_ckpt_path)
            with cfg.label_mapping_path.open("w", encoding="utf-8") as f:
                json.dump({"idx_to_class": idx_to_class}, f, ensure_ascii=False, indent=2)
            print(f"Saved new best checkpoint to {best_ckpt_path}")

    save_curves_plot(history, cfg.curves_png_path)
    print(f"Training finished. Best val_acc={best_val_acc:.4f}")
    print(f"History CSV saved to {cfg.history_csv_path}")
    print(f"Curves PNG saved to {cfg.curves_png_path}")


if __name__ == "__main__":
    main()
