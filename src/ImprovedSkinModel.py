"""
ImprovedSkinModel.py
====================
EfficientNet-B3 backbone with:
  • SEBlock  — channel attention (Squeeze-and-Excitation)
  • Dual-head classifier — avg-pool head + max-pool head, predictions averaged
  • TemperatureScaledModel — wrapper for post-hoc calibration
  • from_checkpoint() classmethod — safe checkpoint loader

Usage
-----
  from ImprovedSkinModel import ImprovedSkinModel, TemperatureScaledModel, NUM_CLASSES

  # Training
  model = ImprovedSkinModel(num_classes=NUM_CLASSES)

  # Inference (with calibration)
  base = ImprovedSkinModel(num_classes=NUM_CLASSES)
  model = TemperatureScaledModel.from_checkpoint(base, 'models/improved_skin_model.pth')
  probs = model.predict_proba(image_tensor)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────────────
CONDITIONS = ['acne', 'blackheads', 'dark spots', 'dryness', 'normal', 'oily', 'pores', 'wrinkles']
NUM_CLASSES = len(CONDITIONS)

# ── Squeeze-and-Excitation Block ─────────────────────────────────────────────
class SEBlock(nn.Module):
    """Channel attention: recalibrates feature responses adaptively."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excite = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.excite(self.squeeze(x)).view(b, c, 1, 1)
        return x * scale


# ── Dual-Head Classifier ─────────────────────────────────────────────────────
class DualHead(nn.Module):
    """
    Two independent MLP heads:
      • avg_head  — operates on global average-pooled features
      • max_head  — operates on global max-pooled features
    Final logit = (avg_logits + max_logits) / 2
    """
    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        def head():
            return nn.Sequential(
                nn.Flatten(),
                nn.BatchNorm1d(in_features),
                nn.Dropout(dropout),
                nn.Linear(in_features, 512, bias=False),
                nn.SiLU(inplace=True),
                nn.BatchNorm1d(512),
                nn.Dropout(dropout / 2),
                nn.Linear(512, num_classes),
            )

        self.avg_head = head()
        self.max_head = head()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_feat = self.avg_pool(x)
        max_feat = self.max_pool(x)
        return (self.avg_head(avg_feat) + self.max_head(max_feat)) / 2.0


# ── Main Model ───────────────────────────────────────────────────────────────
class ImprovedSkinModel(nn.Module):
    """
    EfficientNet-B3 backbone + SEBlock on final feature map + DualHead.

    Parameters
    ----------
    num_classes : int
        Number of skin conditions to predict (default: 8).
    dropout : float
        Dropout rate for the classifier heads.
    freeze_backbone_epochs : int
        Not used during inference; kept as a metadata hint for the trainer.
    pretrained : bool
        Load ImageNet-pretrained backbone weights.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.4,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ── Backbone ──────────────────────────────────────────────────────
        weights = tv_models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.efficientnet_b3(weights=weights)
        in_features = backbone.classifier[1].in_features  # 1536

        # Drop the original classifier; keep only the feature extractor
        self.features = backbone.features  # ConvStem + MBConv blocks

        # ── SE attention on final feature map (1536-ch) ──────────────────
        self.se = SEBlock(in_features, reduction=16)

        # ── Dual-head classifier ─────────────────────────────────────────
        self.head = DualHead(in_features, num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits (apply sigmoid for probabilities)."""
        feat = self.features(x)   # (B, 1536, H', W')
        feat = self.se(feat)      # channel attention
        return self.head(feat)    # (B, num_classes)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, device: str = 'cpu', **model_kwargs) -> 'ImprovedSkinModel':
        """
        Load model weights from a checkpoint file.

        Checkpoint format (saved by train_improved.py):
          {
            'model_state_dict':      <OrderedDict>,
            'num_classes':           int,
            'conditions':            List[str],
            'best_f1':               float,
            'epoch':                 int,
          }
        """
        ckpt = torch.load(checkpoint_path, map_location=device)
        num_classes = ckpt.get('num_classes', NUM_CLASSES)
        model = cls(num_classes=num_classes, pretrained=False, **model_kwargs)
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        return model


# ── Temperature Scaling Wrapper ───────────────────────────────────────────────
class TemperatureScaledModel(nn.Module):
    """
    Post-hoc calibration wrapper.
    Learns a single temperature T that scales logits before softmax/sigmoid.
    Lower T → sharper peaks; higher T → flatter (more uncertain) predictions.

    Usage during training calibration:
        cal_model = TemperatureScaledModel(base_model)
        cal_model.calibrate(val_loader, device)
        torch.save({'temperature': cal_model.temperature.item()}, 'models/temperature.pt')
    """

    def __init__(self, model: ImprovedSkinModel):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return logits / self.temperature.clamp(min=0.1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return calibrated probabilities via sigmoid."""
        return torch.sigmoid(self(x))

    def calibrate(self, val_loader, device: str = 'cpu', lr: float = 0.01, max_iter: int = 50):
        """
        Optimise temperature on a validation set using NLL loss.
        Only the temperature parameter is updated.
        """
        self.to(device)
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.BCEWithLogitsLoss()

        all_logits, all_labels = [], []
        self.model.eval()
        for images, labels in val_loader:
            images = images.to(device)
            with torch.no_grad():
                all_logits.append(self.model(images).cpu())
                all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels).float()

        def eval_step():
            optimizer.zero_grad()
            scaled = all_logits.to(device) / self.temperature.clamp(min=0.1)
            loss = criterion(scaled, all_labels.to(device))
            loss.backward()
            return loss

        optimizer.step(eval_step)
        print(f"✅ Calibrated temperature: {self.temperature.item():.4f}")

    @classmethod
    def from_checkpoint(
        cls,
        base_model: ImprovedSkinModel,
        checkpoint_path: str,
        device: str = 'cpu',
    ) -> 'TemperatureScaledModel':
        """
        Load base model weights + optionally a saved temperature value.
        Returns a TemperatureScaledModel ready for inference.
        """
        ckpt = torch.load(checkpoint_path, map_location=device)
        base_model.load_state_dict(ckpt['model_state_dict'])
        base_model.eval()

        wrapped = cls(base_model)
        if 'temperature' in ckpt:
            wrapped.temperature.data.fill_(ckpt['temperature'])
            print(f"✅ Loaded temperature: {ckpt['temperature']:.4f}")
        else:
            print("⚠️  No temperature in checkpoint — using default T=1.5")

        wrapped.to(device)
        wrapped.eval()
        return wrapped


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == '__main__':
    model = ImprovedSkinModel(pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    print(f"Output shape: {logits.shape}")           # (2, 8)
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")
    probs = torch.sigmoid(logits)
    print(f"Sample probs: {probs[0].detach().numpy().round(3)}")
    print("✅ ImprovedSkinModel forward pass OK")
