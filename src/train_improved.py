"""
train_improved.py
=================
Training script for ImprovedSkinModel with:
  • MixUp augmentation
  • Label smoothing
  • AdamW + OneCycleLR scheduler
  • Early stopping (patience=7)
  • Best F1 checkpointing

Usage
-----
  python src/train_improved.py \
    --train-dir data/train \
    --val-dir data/val \
    --epochs 50 \
    --batch-size 32 \
    --lr 3e-4
"""

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

from ImprovedSkinModel import ImprovedSkinModel, TemperatureScaledModel, NUM_CLASSES, CONDITIONS

# ── Setup ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"🔧 Device: {DEVICE}")


# ── MixUp ────────────────────────────────────────────────────────────────────
def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0) -> tuple:
    """
    MixUp augmentation: blends two random samples.
    Returns mixed images and lambda (blend coefficient).
    """
    if alpha <= 0:
        return x, y, 1.0

    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    idx = torch.randperm(batch_size)

    x_mix = lam * x + (1 - lam) * x[idx]
    y_mix = lam * y + (1 - lam) * y[idx]

    return x_mix, y_mix, lam


class MultiLabelDataset(Dataset):
    """
    Loads images from an ImageFolder structure.
    Returns (image, one-hot or multi-label targets).
    """

    def __init__(self, img_dir: str, transform=None):
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.samples = []
        self.condition_to_idx = {c: i for i, c in enumerate(CONDITIONS)}

        # Traverse condition folders
        for cond_dir in self.img_dir.iterdir():
            if not cond_dir.is_dir():
                continue
            cond_name = cond_dir.name.lower()
            if cond_name not in self.condition_to_idx:
                continue

            cond_idx = self.condition_to_idx[cond_name]
            for img_path in cond_dir.glob('*.jpg'):
                self.samples.append((img_path, cond_idx))

        logger.info(f"Loaded {len(self.samples)} images from {img_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, cond_idx = self.samples[idx]
        image = transforms.functional.to_pil_image(torch.zeros(3, 224, 224))
        try:
            from PIL import Image
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Error loading {img_path}: {e}")

        if self.transform:
            image = self.transform(image)

        # One-hot target
        target = torch.zeros(NUM_CLASSES)
        target[cond_idx] = 1.0

        return image, target


def get_transforms(train: bool = True):
    """Data augmentation pipeline."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


# ── Training loop ────────────────────────────────────────────────────────────
class Trainer:
    def __init__(self, model, train_loader, val_loader, device, args):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.args = args

        # Optimizer: AdamW
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=1e-4,
        )

        # Scheduler: OneCycleLR
        total_steps = len(train_loader) * args.epochs
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy='cos',
            cycle_momentum=True,
            base_momentum=0.85,
            max_momentum=0.95,
        )

        # Loss: BCE with label smoothing
        self.criterion = nn.BCEWithLogitsLoss()
        self.label_smoothing = 0.1

        # Tracking
        self.best_f1 = 0.0
        self.patience_counter = 0
        self.best_epoch = 0

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)

            # MixUp
            images, labels, lam = mixup(images, labels, alpha=0.2)

            # Label smoothing
            labels = labels * (1 - self.label_smoothing) + (self.label_smoothing / NUM_CLASSES)

            # Forward
            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)

            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{self.args.epochs} | "
                    f"Batch {batch_idx+1}/{len(self.train_loader)} | "
                    f"Loss: {loss.item():.4f} | "
                    f"LR: {self.scheduler.get_last_lr()[0]:.2e}"
                )

        avg_loss = total_loss / len(self.train_loader)
        logger.info(f"Epoch {epoch+1} train loss: {avg_loss:.4f}")
        return avg_loss

    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []

        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            val_loss += loss.item()

            # Get predictions
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(int)

            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())

        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)

        # Metrics
        val_loss /= len(self.val_loader)
        f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        acc = accuracy_score(all_labels, all_preds)

        logger.info(
            f"Epoch {epoch+1} val loss: {val_loss:.4f} | "
            f"F1 (macro): {f1_macro:.4f} | Accuracy: {acc:.4f}"
        )

        # Early stopping + best checkpoint
        if f1_macro > self.best_f1:
            self.best_f1 = f1_macro
            self.best_epoch = epoch
            self.patience_counter = 0
            self.save_checkpoint(epoch, f1_macro)
            logger.info(f"✅ New best F1: {f1_macro:.4f} — checkpoint saved.")
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.args.patience:
                logger.info(f"⏸️  Early stopping triggered (patience={self.args.patience})")
                return True

        return False

    def save_checkpoint(self, epoch, f1):
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': epoch,
            'best_f1': f1,
            'num_classes': NUM_CLASSES,
            'conditions': CONDITIONS,
        }
        ckpt_path = Path('models') / 'improved_skin_model.pth'
        Path('models').mkdir(exist_ok=True)
        torch.save(checkpoint, ckpt_path)
        logger.info(f"💾 Checkpoint saved: {ckpt_path}")

    def train(self):
        for epoch in range(self.args.epochs):
            self.train_epoch(epoch)
            should_stop = self.validate(epoch)
            if should_stop:
                break

        logger.info(
            f"\n{'='*60}\n"
            f"Training complete!\n"
            f"Best F1: {self.best_f1:.4f} (epoch {self.best_epoch+1})\n"
            f"Model saved: models/improved_skin_model.pth\n"
            f"{'='*60}"
        )


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Train ImprovedSkinModel')
    parser.add_argument('--train-dir', type=str, default='data/train', help='Training data directory')
    parser.add_argument('--val-dir', type=str, default='data/val', help='Validation data directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    args = parser.parse_args()

    logger.info(f"🚀 Training ImprovedSkinModel with args: {args}")

    # Datasets
    train_ds = MultiLabelDataset(args.train_dir, transform=get_transforms(train=True))
    val_ds = MultiLabelDataset(args.val_dir, transform=get_transforms(train=False))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Model
    model = ImprovedSkinModel(num_classes=NUM_CLASSES, pretrained=True)
    model.to(DEVICE)
    logger.info(f"📦 Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Trainer
    trainer = Trainer(model, train_loader, val_loader, DEVICE, args)
    trainer.train()


if __name__ == '__main__':
    main()
