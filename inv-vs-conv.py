"""
=============================================================================
Involutional Neural Network vs Convolutional Neural Network
CIFAR-10 Classification with XAI (GradCAM) & Comprehensive Metrics
=============================================================================

This module implements:
  - Involution-based neural network (InvNet) using self-attention-like spatial filters
  - Standard convolutional neural network (ConvNet) as baseline
  - Training, evaluation, and comparison on CIFAR-10
  - Metrics: Accuracy, F1, Precision, Recall (macro + per-class)
  - Visualizations: training curves, confusion matrices, per-class bar charts
  - GradCAM-based Explainability (XAI) for both models

Paper Reference:
  "Involution: Inverting the Inherence of Convolution for Visual Recognition"
  Li et al., CVPR 2021 — https://arxiv.org/abs/2103.06255
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Union

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import Tensor
from torch.utils.data import DataLoader, Subset

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------
CIFAR10_CLASSES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
NUM_CLASSES: int = 10
CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2023, 0.1994, 0.2010)

# ---------------------------------------------------------------------------
# Configuration dataclass (plain dict alternative kept for compatibility)
# ---------------------------------------------------------------------------


def make_config(
    *,
    batch_size: int = 128,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    data_root: str = "./data",
    output_dir: str = "./outputs",
    device: Optional[str] = None,
    num_workers: int = 2,
    subset_size: Optional[int] = None,  # set to e.g. 5000 for quick tests
) -> dict:
    """
    Build and validate the experiment configuration dictionary.

    Parameters
    ----------
    batch_size    : Mini-batch size for DataLoader.
    epochs        : Total training epochs.
    lr            : Initial learning rate for Adam.
    weight_decay  : L2 regularisation strength.
    seed          : Random seed for reproducibility.
    data_root     : Path where CIFAR-10 will be downloaded / cached.
    output_dir    : Directory for saved figures and checkpoints.
    device        : 'cuda', 'mps', or 'cpu'. Auto-detected when None.
    num_workers   : DataLoader worker processes.
    subset_size   : Optional subset of training data (for fast iteration).

    Returns
    -------
    dict  : Validated configuration dictionary.

    Raises
    ------
    ValueError  : If any numeric parameter is out of valid range.
    """
    # --- Validate numeric ranges ------------------------------------------
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if lr <= 0:
        raise ValueError(f"lr must be > 0, got {lr}")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
    if subset_size is not None and subset_size < 1:
        raise ValueError(f"subset_size must be >= 1 or None, got {subset_size}")

    # --- Auto-detect device -----------------------------------------------
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    cfg = dict(
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        data_root=data_root,
        output_dir=output_dir,
        device=device,
        num_workers=num_workers,
        subset_size=subset_size,
    )
    logger.info("Config: %s", cfg)
    return cfg


# =============================================================================
# Data loading
# =============================================================================


def get_transforms(train: bool) -> transforms.Compose:
    """
    Return data augmentation / normalisation pipeline.

    Training pipeline applies random crops and horizontal flips for
    regularisation. Validation / test pipeline applies only normalisation.

    Parameters
    ----------
    train : True → augmentation + normalisation; False → normalisation only.

    Returns
    -------
    transforms.Compose : Composed transform pipeline.
    """
    if train:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def load_cifar10(cfg: dict) -> tuple[DataLoader, DataLoader]:
    """
    Download (if needed) and return CIFAR-10 train / test DataLoaders.

    Parameters
    ----------
    cfg : Configuration dictionary from `make_config`.

    Returns
    -------
    tuple[DataLoader, DataLoader] : (train_loader, test_loader).

    Raises
    ------
    RuntimeError : If data cannot be downloaded or loaded.
    """
    logger.info("Loading CIFAR-10 from '%s'...", cfg["data_root"])
    try:
        train_dataset = torchvision.datasets.CIFAR10(
            root=cfg["data_root"],
            train=True,
            download=True,
            transform=get_transforms(train=True),
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=cfg["data_root"],
            train=False,
            download=True,
            transform=get_transforms(train=False),
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load CIFAR-10: {exc}") from exc

    # Optional subset for fast debugging / CI runs
    if cfg.get("subset_size"):
        n = cfg["subset_size"]
        indices = np.random.choice(
            len(train_dataset), min(n, len(train_dataset)), replace=False
        ).tolist()
        train_dataset = Subset(train_dataset, indices)
        logger.info("Using %d-sample training subset.", n)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=(cfg["device"] == "cuda"),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=(cfg["device"] == "cuda"),
    )
    logger.info(
        "Train batches: %d | Test batches: %d", len(train_loader), len(test_loader)
    )
    return train_loader, test_loader


# =============================================================================
# Involution operator
# =============================================================================


class Involution2d(nn.Module):
    """
    2-D Involution layer (Li et al., CVPR 2021).

    Unlike convolution — which uses *location-agnostic* kernels shared across
    all spatial positions — an involution kernel is generated *per spatial
    position* from the input feature itself, making it location-specific and
    channel-sharing.  This inverts the two key properties of convolution.

    Kernel generation
    -----------------
    For each (H, W) location x:
        K(x) = W2 · BN · W1 · AvgPool(x)           [shape: r² · G × 1 × 1]
    The kernel K(x) is then reshaped to (G, r², 1, 1) and applied to the
    channel-grouped input through an unfold-multiply-sum operation.

    Parameters
    ----------
    in_channels  : Number of input channels C.
    out_channels : Number of output channels (must equal in_channels for
                   the basic formulation).
    kernel_size  : Spatial kernel size r.
    stride       : Stride for the unfold (and optional average-pool).
    reduce_ratio : Channel reduction ratio ρ in the kernel generator MLP
                   (r in the paper, default 4).
    groups       : Number of channel groups G (paper default 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        reduce_ratio: int = 4,
        groups: int = 1,
    ) -> None:
        super().__init__()
        # Basic sanity checks
        if out_channels != in_channels:
            raise ValueError(
                "Involution requires out_channels == in_channels "
                f"(got {in_channels} vs {out_channels})."
            )
        if in_channels % groups != 0:
            raise ValueError(
                f"in_channels ({in_channels}) must be divisible by groups ({groups})."
            )

        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.padding = kernel_size // 2  # 'same' padding for stride-1

        # ------------------------------------------------------------------
        # Kernel generator: channel-reducing MLP with BN
        # Maps (C,) → (r²·G,) per spatial location
        # ------------------------------------------------------------------
        mid_channels = max(in_channels // reduce_ratio, 1)
        self.kernel_gen = nn.Sequential(
            # Spatial downsampling to aggregate context
            nn.AvgPool2d(kernel_size=stride, stride=stride)
            if stride > 1
            else nn.Identity(),
            # 1×1 conv acts as the first linear projection (W1)
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            # Second projection maps back to r²·G (W2)
            nn.Conv2d(mid_channels, kernel_size * kernel_size * groups, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the involution layer.

        Steps
        -----
        1. Generate per-location kernels from x via kernel_gen.
        2. Unfold x into sliding local patches.
        3. Group-wise multiply patches with kernels and sum → output.

        Parameters
        ----------
        x : Input tensor of shape (B, C, H, W).

        Returns
        -------
        Tensor : Output of shape (B, C, H', W') where H'=H//stride, W'=W//stride.
        """
        B, C, H, W = x.shape
        r = self.kernel_size
        G = self.groups
        s = self.stride

        # Step 1 — generate kernels: (B, r²·G, H', W')
        kernel = self.kernel_gen(x)
        H_out = H // s
        W_out = W // s

        # Reshape to (B, G, r², H', W') for group-wise multiplication
        kernel = kernel.view(B, G, r * r, H_out, W_out)

        # Step 2 — unfold input into (B, C·r², H', W') patches
        # nn.Unfold extracts r×r neighbourhoods over the spatial dims
        unfolded = F.unfold(
            x,
            kernel_size=r,
            padding=self.padding,
            stride=s,
        )  # (B, C·r², H'·W')
        unfolded = unfolded.view(B, G, C // G, r * r, H_out * W_out)

        # Step 3 — element-wise multiply and sum over the r² dimension
        # kernel:   (B, G, 1,     r², H'·W')
        # unfolded: (B, G, C//G,  r², H'·W')
        kernel = kernel.view(B, G, 1, r * r, H_out * W_out)
        out = (kernel * unfolded).sum(dim=3)  # (B, G, C//G, H'·W')
        out = out.view(B, C, H_out, W_out)
        return out


# =============================================================================
# Building blocks shared by both networks
# =============================================================================


def make_bn_act(channels: int) -> nn.Sequential:
    """BatchNorm2d → ReLU activation block."""
    return nn.Sequential(
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


def make_inv_block(
    channels: int, kernel_size: int = 3, stride: int = 1
) -> nn.Sequential:
    """
    Involution block: Involution → BN → ReLU → pointwise Conv → BN → ReLU.

    The pointwise convolution after involution provides cross-channel mixing,
    since the involution operator itself is channel-sharing within each group.

    Parameters
    ----------
    channels    : Number of input (= output) channels.
    kernel_size : Spatial kernel size for the involution.
    stride      : Spatial stride.

    Returns
    -------
    nn.Sequential : The composed block.
    """
    return nn.Sequential(
        Involution2d(channels, channels, kernel_size=kernel_size, stride=stride),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
        # Pointwise conv for cross-channel information mixing
        nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


def make_conv_block(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
) -> nn.Sequential:
    """
    Standard convolution block: Conv2d → BN → ReLU.

    Parameters
    ----------
    in_ch       : Input channel count.
    out_ch      : Output channel count.
    kernel_size : Spatial kernel size.
    stride      : Spatial stride.
    padding     : Zero-padding.

    Returns
    -------
    nn.Sequential : The composed block.
    """
    return nn.Sequential(
        nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        ),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


# =============================================================================
# InvNet — Involutional Neural Network for CIFAR-10
# =============================================================================


class InvNet(nn.Module):
    """
    Involutional Neural Network for CIFAR-10 classification.

    Architecture overview (input 3×32×32)
    --------------------------------------
    Stem      : 3×3 Conv  3→32, BN, ReLU                   → 32×32×32
    Stage 1   : 2× InvBlock (channels=32)                   → 32×32×32
    Down 1    : 1×1 Conv 32→64, stride-2 MaxPool            → 64×16×16
    Stage 2   : 2× InvBlock (channels=64)                   → 64×16×16
    Down 2    : 1×1 Conv 64→128, stride-2 MaxPool           → 128×8×8
    Stage 3   : 2× InvBlock (channels=128)                  → 128×8×8
    Head      : AdaptiveAvgPool → Flatten → Dropout → FC    → 10

    The model stores intermediate feature maps in `self.feature_maps` for
    use by the GradCAM hook registration.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # ----------------------------------------------------------------
        # Stem: standard 3×3 conv to lift input channels to 32
        # ----------------------------------------------------------------
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # ----------------------------------------------------------------
        # Stage 1 — involution at 32 channels, 32×32 spatial
        # ----------------------------------------------------------------
        self.stage1 = nn.Sequential(
            make_inv_block(32),
            make_inv_block(32),
        )

        # Channel/spatial downsampling between stages
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
        )

        # ----------------------------------------------------------------
        # Stage 2 — involution at 64 channels, 16×16 spatial
        # ----------------------------------------------------------------
        self.stage2 = nn.Sequential(
            make_inv_block(64),
            make_inv_block(64),
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
        )

        # ----------------------------------------------------------------
        # Stage 3 — deepest involution stage, 128 channels, 8×8 spatial
        # ----------------------------------------------------------------
        self.stage3 = nn.Sequential(
            make_inv_block(128),
            make_inv_block(128),
        )

        # ----------------------------------------------------------------
        # Classification head
        # ----------------------------------------------------------------
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

        # Container populated by GradCAM registration
        self.feature_maps: dict[str, Tensor] = {}
        self._apply_weight_init()

    def _apply_weight_init(self) -> None:
        """
        Kaiming He initialisation for Conv layers;
        constant initialisation for BN affine parameters.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : Input tensor (B, 3, 32, 32).

        Returns
        -------
        Tensor : Logits (B, num_classes).
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.head(x)


# =============================================================================
# ConvNet — Standard Convolutional Baseline
# =============================================================================


class ConvNet(nn.Module):
    """
    Standard Convolutional Neural Network for CIFAR-10 (baseline model).

    Architecture mirrors InvNet's stage structure so that comparisons are
    as fair as possible: same channel progression (32→64→128), same number
    of processing blocks per stage, same classification head.

    Architecture overview (input 3×32×32)
    --------------------------------------
    Stem      : 3×3 Conv  3→32, BN, ReLU                   → 32×32×32
    Stage 1   : 2× ConvBlock (32→32)                        → 32×32×32
    Down 1    : MaxPool stride-2, 1×1 Conv 32→64            → 64×16×16
    Stage 2   : 2× ConvBlock (64→64)                        → 64×16×16
    Down 2    : MaxPool stride-2, 1×1 Conv 64→128           → 128×8×8
    Stage 3   : 2× ConvBlock (128→128)                      → 128×8×8
    Head      : AdaptiveAvgPool → Flatten → Dropout → FC    → 10
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage1 = nn.Sequential(
            make_conv_block(32, 32),
            make_conv_block(32, 32),
        )

        self.down1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
        )

        self.stage2 = nn.Sequential(
            make_conv_block(64, 64),
            make_conv_block(64, 64),
        )

        self.down2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
        )

        self.stage3 = nn.Sequential(
            make_conv_block(128, 128),
            make_conv_block(128, 128),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

        # Container populated by GradCAM hook
        self.feature_maps: dict[str, Tensor] = {}
        self._apply_weight_init()

    def _apply_weight_init(self) -> None:
        """Kaiming He initialisation for all Conv and Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : Input tensor (B, 3, 32, 32).

        Returns
        -------
        Tensor : Logits (B, num_classes).
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down1(x)
        x = self.stage2(x)
        x = self.down2(x)
        x = self.stage3(x)
        return self.head(x)


# =============================================================================
# GradCAM implementation
# =============================================================================


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (GradCAM).

    GradCAM produces a coarse localisation heatmap highlighting which regions
    of the input image were most influential for the predicted (or specified)
    class.  It works by:
      1. Registering forward/backward hooks on the target convolutional layer.
      2. Running a forward pass to capture feature maps A^k (H'×W').
      3. Back-propagating the class score to get ∂y^c/∂A^k.
      4. Computing importance weights α^c_k = (1/Z) Σ_{i,j} ∂y^c/∂A^k_{ij}.
      5. Producing the heatmap L^c = ReLU(Σ_k α^c_k · A^k).

    Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep
    Networks via Gradient-based Localization", ICCV 2017.

    Parameters
    ----------
    model        : A PyTorch model (InvNet or ConvNet).
    target_layer : The nn.Module layer to hook (typically the last conv / inv stage).
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[Tensor] = None
        self._gradients: Optional[Tensor] = None

        # Register hooks — forward hook saves activations, backward hook saves grads
        self._fwd_hook = target_layer.register_forward_hook(self._save_activations)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradients)

    # ------------------------------------------------------------------
    # Hook callbacks
    # ------------------------------------------------------------------

    def _save_activations(
        self,
        module: nn.Module,
        inp: tuple,
        out: Tensor,
    ) -> None:
        """Forward hook: cache the layer output (feature maps)."""
        self._activations = out.detach()

    def _save_gradients(
        self,
        module: nn.Module,
        grad_in: tuple,
        grad_out: tuple,
    ) -> None:
        """Backward hook: cache the gradient w.r.t. the layer output."""
        self._gradients = grad_out[0].detach()

    # ------------------------------------------------------------------
    # Main computation
    # ------------------------------------------------------------------

    def generate(
        self,
        input_tensor: Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate a GradCAM heatmap for a single input image.

        Parameters
        ----------
        input_tensor  : Preprocessed image tensor of shape (1, C, H, W).
        target_class  : Class index to explain.  If None, uses argmax(logits).

        Returns
        -------
        np.ndarray : Normalised heatmap in [0, 1], shape (H, W).
        """
        # Ensure gradients flow
        input_tensor = input_tensor.requires_grad_(True)

        # Forward pass
        self.model.eval()
        logits = self.model(input_tensor)  # (1, num_classes)

        # Determine class to explain
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        # Zero any existing gradients then back-propagate the class score
        self.model.zero_grad()
        class_score = logits[0, target_class]
        class_score.backward()

        # ------------------------------------------------------------------
        # Compute importance weights: global-average-pool of gradients
        # ------------------------------------------------------------------
        if self._gradients is None or self._activations is None:
            raise RuntimeError("GradCAM hooks did not fire.  Check target_layer.")

        # α^c_k = mean over spatial dims of ∂y^c / ∂A^k
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)

        # Weighted combination of activations, then ReLU
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)

        # ------------------------------------------------------------------
        # Upsample to input spatial resolution and normalise to [0, 1]
        # ------------------------------------------------------------------
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()

        # Avoid division by zero
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self) -> None:
        """Remove registered hooks to prevent memory leaks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()


# =============================================================================
# Training utilities
# =============================================================================


def count_parameters(model: nn.Module) -> int:
    """Return number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[float, float]:
    """
    Run one full training epoch.

    Parameters
    ----------
    model     : Network being trained.
    loader    : Training DataLoader.
    criterion : Loss function (CrossEntropyLoss).
    optimizer : Gradient-based optimiser.
    device    : 'cuda', 'mps', or 'cpu'.

    Returns
    -------
    tuple[float, float] : (mean_loss, accuracy) over all training batches.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)  # set_to_none is slightly faster

        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping to stabilise training (especially early epochs)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate model on a DataLoader.

    Parameters
    ----------
    model     : Network to evaluate.
    loader    : DataLoader (typically test set).
    criterion : Loss function.
    device    : Compute device string.

    Returns
    -------
    tuple : (mean_loss, accuracy, all_labels, all_predictions)
        - mean_loss   : Average cross-entropy loss.
        - accuracy    : Top-1 accuracy in [0, 1].
        - all_labels  : Ground-truth labels (numpy array).
        - all_preds   : Predicted class indices (numpy array).
    """
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    all_labels_arr = np.array(all_labels)
    all_preds_arr = np.array(all_preds)
    acc = (all_labels_arr == all_preds_arr).mean()
    return total_loss / len(all_labels), acc, all_labels_arr, all_preds_arr


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """
    Compute classification metrics.

    Parameters
    ----------
    y_true : Ground-truth class indices.
    y_pred : Predicted class indices.

    Returns
    -------
    dict : Keys = 'accuracy', 'f1_macro', 'precision_macro', 'recall_macro'.
    """
    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} vs {len(y_pred)}.")

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: dict,
    model_name: str,
) -> dict:
    """
    Full training loop with learning-rate scheduling and metric tracking.

    Uses:
      - Adam optimiser with weight decay
      - CosineAnnealingLR scheduler (smooth annealing to lr/100)
      - CrossEntropyLoss with label smoothing (0.1) for regularisation

    Parameters
    ----------
    model        : Model instance to train.
    train_loader : Training DataLoader.
    test_loader  : Test / validation DataLoader.
    cfg          : Configuration dictionary.
    model_name   : Human-readable name used in log messages.

    Returns
    -------
    dict : Training history with keys:
        'train_loss', 'train_acc', 'test_loss', 'test_acc',
        'test_labels', 'test_preds', 'epoch_times', 'total_time'.
    """
    device = cfg["device"]
    model = model.to(device)
    logger.info(
        "[%s] Parameters: %s | Device: %s",
        model_name,
        f"{count_parameters(model):,}",
        device,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] / 100
    )

    history: dict = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "epoch_times": [],
    }
    best_acc = 0.0

    logger.info("[%s] Starting training for %d epochs...", model_name, cfg["epochs"])
    total_start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        te_loss, te_acc, _, _ = evaluate(model, test_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - epoch_start

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        history["epoch_times"].append(elapsed)

        if te_acc > best_acc:
            best_acc = te_acc

        if epoch % 5 == 0 or epoch == 1 or epoch == cfg["epochs"]:
            logger.info(
                "[%s] Epoch %3d/%d | tr_loss=%.4f tr_acc=%.3f | "
                "te_loss=%.4f te_acc=%.3f | lr=%.2e | %.1fs",
                model_name,
                epoch,
                cfg["epochs"],
                tr_loss,
                tr_acc,
                te_loss,
                te_acc,
                optimizer.param_groups[0]["lr"],
                elapsed,
            )

    total_time = time.time() - total_start
    history["total_time"] = total_time
    logger.info(
        "[%s] Training complete — best test acc: %.4f | total: %.1fs",
        model_name,
        best_acc,
        total_time,
    )

    # Final evaluation for confusion matrix / full metrics
    _, _, history["test_labels"], history["test_preds"] = evaluate(
        model, test_loader, criterion, device
    )
    return history


# =============================================================================
# Visualisation helpers
# =============================================================================


def _save_fig(fig: plt.Figure, output_dir: str, filename: str) -> None:
    """
    Save a matplotlib figure to `output_dir/filename` as PNG (300 dpi).

    Parameters
    ----------
    fig        : Matplotlib Figure object.
    output_dir : Directory path string.
    filename   : Output filename (without path).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fpath = os.path.join(output_dir, filename)
    fig.savefig(fpath, dpi=300, bbox_inches="tight")
    logger.info("Saved figure → %s", fpath)
    plt.close(fig)


def plot_training_curves(
    inv_history: dict,
    conv_history: dict,
    output_dir: str,
) -> None:
    """
    Plot side-by-side training/test loss and accuracy curves for both models.

    Parameters
    ----------
    inv_history  : History dict returned by `train_model` for InvNet.
    conv_history : History dict returned by `train_model` for ConvNet.
    output_dir   : Directory to save the figure.
    """
    epochs = range(1, len(inv_history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Curves: InvNet vs ConvNet", fontsize=15, fontweight="bold")

    # --- Loss ---
    ax = axes[0]
    ax.plot(
        epochs, inv_history["train_loss"], "b-", label="InvNet train", linewidth=1.5
    )
    ax.plot(epochs, inv_history["test_loss"], "b--", label="InvNet test", linewidth=1.5)
    ax.plot(
        epochs, conv_history["train_loss"], "r-", label="ConvNet train", linewidth=1.5
    )
    ax.plot(
        epochs, conv_history["test_loss"], "r--", label="ConvNet test", linewidth=1.5
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax = axes[1]
    ax.plot(epochs, inv_history["train_acc"], "b-", label="InvNet train", linewidth=1.5)
    ax.plot(epochs, inv_history["test_acc"], "b--", label="InvNet test", linewidth=1.5)
    ax.plot(
        epochs, conv_history["train_acc"], "r-", label="ConvNet train", linewidth=1.5
    )
    ax.plot(
        epochs, conv_history["test_acc"], "r--", label="ConvNet test", linewidth=1.5
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save_fig(fig, output_dir, "training_curves.png")


def plot_confusion_matrices(
    inv_history: dict,
    conv_history: dict,
    output_dir: str,
) -> None:
    """
    Plot normalised confusion matrices for both models side by side.

    Parameters
    ----------
    inv_history  : History dict for InvNet (must contain 'test_labels', 'test_preds').
    conv_history : History dict for ConvNet.
    output_dir   : Output directory.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("Confusion Matrices (row-normalised)", fontsize=14, fontweight="bold")

    for ax, history, title in zip(
        axes,
        [inv_history, conv_history],
        ["InvNet", "ConvNet"],
    ):
        cm = confusion_matrix(
            history["test_labels"], history["test_preds"], normalize="true"
        )
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CIFAR10_CLASSES,
            yticklabels=CIFAR10_CLASSES,
            ax=ax,
            cbar_kws={"shrink": 0.8},
            linewidths=0.3,
            linecolor="white",
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("True", fontsize=10)
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    _save_fig(fig, output_dir, "confusion_matrices.png")


def plot_per_class_metrics(
    inv_history: dict,
    conv_history: dict,
    output_dir: str,
) -> None:
    """
    Bar chart comparing per-class F1, Precision, and Recall for both models.

    Parameters
    ----------
    inv_history  : History dict for InvNet.
    conv_history : History dict for ConvNet.
    output_dir   : Output directory.
    """
    metrics_funcs = {
        "F1": lambda yt, yp: f1_score(yt, yp, average=None, zero_division=0),
        "Precision": lambda yt, yp: precision_score(
            yt, yp, average=None, zero_division=0
        ),
        "Recall": lambda yt, yp: recall_score(yt, yp, average=None, zero_division=0),
    }
    x = np.arange(NUM_CLASSES)
    width = 0.35

    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
    fig.suptitle("Per-Class Metrics: InvNet vs ConvNet", fontsize=14, fontweight="bold")

    for ax, (metric_name, fn) in zip(axes, metrics_funcs.items()):
        inv_scores = fn(inv_history["test_labels"], inv_history["test_preds"])
        conv_scores = fn(conv_history["test_labels"], conv_history["test_preds"])

        bars1 = ax.bar(
            x - width / 2,
            inv_scores,
            width,
            label="InvNet",
            color="#4C72B0",
            alpha=0.85,
        )
        bars2 = ax.bar(
            x + width / 2,
            conv_scores,
            width,
            label="ConvNet",
            color="#DD8452",
            alpha=0.85,
        )

        # Annotate bar heights
        for bar in bars1:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        for bar in bars2:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(CIFAR10_CLASSES, rotation=30, ha="right")
        ax.set_ylabel(metric_name)
        ax.set_title(f"Per-Class {metric_name}")
        ax.set_ylim(0, 1.12)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save_fig(fig, output_dir, "per_class_metrics.png")


def plot_metric_comparison(
    inv_metrics: dict[str, float],
    conv_metrics: dict[str, float],
    output_dir: str,
) -> None:
    """
    Grouped bar chart comparing macro-level metrics of InvNet vs ConvNet.

    Parameters
    ----------
    inv_metrics  : Metric dict for InvNet (from `compute_metrics`).
    conv_metrics : Metric dict for ConvNet.
    output_dir   : Output directory.
    """
    labels = ["Accuracy", "F1 (Macro)", "Precision (Macro)", "Recall (Macro)"]
    keys = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]

    inv_vals = [inv_metrics[k] for k in keys]
    conv_vals = [conv_metrics[k] for k in keys]

    x = np.arange(len(labels))
    width = 0.3

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(
        x - width / 2, inv_vals, width, label="InvNet", color="#4C72B0", alpha=0.85
    )
    bars2 = ax.bar(
        x + width / 2, conv_vals, width, label="ConvNet", color="#DD8452", alpha=0.85
    )

    for bar in list(bars1) + list(bars2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{bar.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "Overall Metric Comparison: InvNet vs ConvNet", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save_fig(fig, output_dir, "metric_comparison.png")


def plot_epoch_times(
    inv_history: dict,
    conv_history: dict,
    output_dir: str,
) -> None:
    """
    Plot per-epoch wall-clock time for both models.

    Useful for comparing computational cost of involution vs convolution
    operations at the same architectural depth.

    Parameters
    ----------
    inv_history  : History dict for InvNet.
    conv_history : History dict for ConvNet.
    output_dir   : Output directory.
    """
    epochs = range(1, len(inv_history["epoch_times"]) + 1)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(
        epochs,
        inv_history["epoch_times"],
        "b-o",
        label="InvNet",
        markersize=3,
        linewidth=1.5,
    )
    ax.plot(
        epochs,
        conv_history["epoch_times"],
        "r-o",
        label="ConvNet",
        markersize=3,
        linewidth=1.5,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Time (s)")
    ax.set_title("Per-Epoch Training Time", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Annotate total times
    ax.text(
        0.98,
        0.95,
        f"InvNet total: {inv_history['total_time']:.1f}s\n"
        f"ConvNet total: {conv_history['total_time']:.1f}s",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.7),
    )

    plt.tight_layout()
    _save_fig(fig, output_dir, "epoch_times.png")


# =============================================================================
# GradCAM visualisation
# =============================================================================


def _denormalise(img_tensor: Tensor) -> np.ndarray:
    """
    Reverse CIFAR-10 normalisation and return a HWC uint8 numpy array.

    Parameters
    ----------
    img_tensor : Normalised CHW tensor.

    Returns
    -------
    np.ndarray : (H, W, 3) array with pixel values in [0, 255].
    """
    mean = np.array(CIFAR10_MEAN)
    std = np.array(CIFAR10_STD)
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)  # CHW → HWC
    img = img * std + mean
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def visualise_gradcam(
    inv_model: nn.Module,
    conv_model: nn.Module,
    test_loader: DataLoader,
    cfg: dict,
    num_samples: int = 8,
) -> None:
    """
    Produce and save a GradCAM visualisation grid for both models.

    For each sample the figure shows three columns:
      1. Original image
      2. InvNet GradCAM heatmap overlaid on image
      3. ConvNet GradCAM heatmap overlaid on image

    Parameters
    ----------
    inv_model   : Trained InvNet instance.
    conv_model  : Trained ConvNet instance.
    test_loader : Test DataLoader (samples are drawn from first batch).
    cfg         : Configuration dictionary.
    num_samples : Number of images to visualise.
    """
    device = cfg["device"]
    output_dir = cfg["output_dir"]

    # Register GradCAM on the last involution/conv stage of each model
    inv_cam = GradCAM(inv_model, inv_model.stage3[-1])
    conv_cam = GradCAM(conv_model, conv_model.stage3[-1])

    # Retrieve one batch of test images
    images, labels = next(iter(test_loader))
    images = images[:num_samples]
    labels = labels[:num_samples]

    # Custom heatmap colormap: transparent at low activations, vivid at high
    cmap_jet = plt.get_cmap("jet")

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3))
    col_titles = ["Original", "InvNet GradCAM", "ConvNet GradCAM"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=12, fontweight="bold", pad=8)

    for idx in range(num_samples):
        img_tensor = images[idx : idx + 1].to(device)
        label_name = CIFAR10_CLASSES[labels[idx].item()]

        # Raw image for display
        raw_img = _denormalise(images[idx])

        # Generate GradCAM maps
        inv_heatmap = inv_cam.generate(img_tensor)
        conv_heatmap = conv_cam.generate(img_tensor)

        # --- Column 0: original image ---
        axes[idx, 0].imshow(raw_img)
        axes[idx, 0].set_ylabel(
            label_name,
            fontsize=10,
            fontweight="bold",
            rotation=0,
            labelpad=40,
            va="center",
        )
        axes[idx, 0].axis("off")

        # --- Columns 1 & 2: heatmap overlay ---
        for col_idx, heatmap in enumerate([inv_heatmap, conv_heatmap], start=1):
            # Upscale heatmap to display resolution
            hm_coloured = cmap_jet(heatmap)[:, :, :3]  # (H, W, 3) RGB
            hm_coloured = (hm_coloured * 255).astype(np.uint8)
            # Alpha-blend: 50% original, 50% heatmap
            overlay = (0.5 * raw_img + 0.5 * hm_coloured).astype(np.uint8)
            axes[idx, col_idx].imshow(overlay)
            axes[idx, col_idx].axis("off")

    fig.suptitle(
        "GradCAM Explanations: InvNet vs ConvNet",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    _save_fig(fig, output_dir, "gradcam_comparison.png")

    # Always clean up hooks to prevent memory leaks
    inv_cam.remove_hooks()
    conv_cam.remove_hooks()


def print_classification_reports(
    inv_history: dict,
    conv_history: dict,
) -> None:
    """
    Print sklearn classification reports (per-class precision/recall/F1)
    for both models.

    Parameters
    ----------
    inv_history  : History dict for InvNet.
    conv_history : History dict for ConvNet.
    """
    for name, history in [("InvNet", inv_history), ("ConvNet", conv_history)]:
        print(f"\n{'=' * 60}")
        print(f"  Classification Report — {name}")
        print(f"{'=' * 60}")
        print(
            classification_report(
                history["test_labels"],
                history["test_preds"],
                target_names=CIFAR10_CLASSES,
                digits=4,
            )
        )


def print_summary_table(
    inv_metrics: dict[str, float],
    conv_metrics: dict[str, float],
    inv_history: dict,
    conv_history: dict,
    inv_params: int,
    conv_params: int,
) -> None:
    """
    Print a formatted summary table comparing both models across all metrics.

    Parameters
    ----------
    inv_metrics  : Macro metrics dict for InvNet.
    conv_metrics : Macro metrics dict for ConvNet.
    inv_history  : History dict for InvNet (for timing).
    conv_history : History dict for ConvNet.
    inv_params   : Parameter count for InvNet.
    conv_params  : Parameter count for ConvNet.
    """
    header = f"{'Metric':<22} {'InvNet':>12} {'ConvNet':>12} {'Δ (Inv−Conv)':>14}"
    sep = "─" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")

    rows = [
        ("Accuracy", inv_metrics["accuracy"], conv_metrics["accuracy"]),
        ("F1 (Macro)", inv_metrics["f1_macro"], conv_metrics["f1_macro"]),
        (
            "Precision (Macro)",
            inv_metrics["precision_macro"],
            conv_metrics["precision_macro"],
        ),
        ("Recall (Macro)", inv_metrics["recall_macro"], conv_metrics["recall_macro"]),
        ("Total Train Time", inv_history["total_time"], conv_history["total_time"]),
        ("Parameters", inv_params, conv_params),
    ]

    for label, inv_val, conv_val in rows:
        if label == "Parameters":
            print(
                f"{label:<22} {inv_val:>12,} {conv_val:>12,} {inv_val - conv_val:>+14,}"
            )
        elif label == "Total Train Time":
            print(
                f"{label:<22} {inv_val:>11.1f}s {conv_val:>11.1f}s {inv_val - conv_val:>+13.1f}s"
            )
        else:
            diff = inv_val - conv_val
            print(f"{label:<22} {inv_val:>12.4f} {conv_val:>12.4f} {diff:>+14.4f}")

    print(sep)


# =============================================================================
# Main entry point
# =============================================================================


def main() -> None:
    """
    Orchestrates the full experiment:
      1. Configuration setup and reproducibility seeding.
      2. CIFAR-10 data loading.
      3. Build and train InvNet.
      4. Build and train ConvNet.
      5. Evaluate and compute metrics.
      6. Generate all visualisations (curves, confusion matrices, GradCAM, etc.).
      7. Print summary table.
    """
    # -----------------------------------------------------------------------
    # 1. Configuration
    # -----------------------------------------------------------------------
    cfg = make_config(
        batch_size=128,
        epochs=30,
        lr=1e-3,
        weight_decay=1e-4,
        seed=42,
        data_root="./data",
        output_dir="./outputs",
        # subset_size=5000,  # Uncomment for a quick ~5-minute test run
    )

    # Reproducibility: set seeds for Python, NumPy, and PyTorch
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if cfg["device"] == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        # Deterministic CUDA ops (slight performance cost, better reproducibility)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 2. Data
    # -----------------------------------------------------------------------
    train_loader, test_loader = load_cifar10(cfg)

    # -----------------------------------------------------------------------
    # 3. InvNet
    # -----------------------------------------------------------------------
    inv_model = InvNet(num_classes=NUM_CLASSES)
    inv_params = count_parameters(inv_model)
    logger.info("InvNet parameters: %s", f"{inv_params:,}")

    inv_history = train_model(
        inv_model, train_loader, test_loader, cfg, model_name="InvNet"
    )

    # -----------------------------------------------------------------------
    # 4. ConvNet
    # -----------------------------------------------------------------------
    conv_model = ConvNet(num_classes=NUM_CLASSES)
    conv_params = count_parameters(conv_model)
    logger.info("ConvNet parameters: %s", f"{conv_params:,}")

    conv_history = train_model(
        conv_model, train_loader, test_loader, cfg, model_name="ConvNet"
    )

    # -----------------------------------------------------------------------
    # 5. Metrics
    # -----------------------------------------------------------------------
    inv_metrics = compute_metrics(inv_history["test_labels"], inv_history["test_preds"])
    conv_metrics = compute_metrics(
        conv_history["test_labels"], conv_history["test_preds"]
    )

    logger.info("InvNet  final metrics: %s", inv_metrics)
    logger.info("ConvNet final metrics: %s", conv_metrics)

    # -----------------------------------------------------------------------
    # 6. Visualisations
    # -----------------------------------------------------------------------
    logger.info("Generating visualisations...")

    plot_training_curves(inv_history, conv_history, cfg["output_dir"])
    plot_confusion_matrices(inv_history, conv_history, cfg["output_dir"])
    plot_per_class_metrics(inv_history, conv_history, cfg["output_dir"])
    plot_metric_comparison(inv_metrics, conv_metrics, cfg["output_dir"])
    plot_epoch_times(inv_history, conv_history, cfg["output_dir"])

    # GradCAM explanations — move models to correct device for hook-based inference
    inv_model = inv_model.to(cfg["device"])
    conv_model = conv_model.to(cfg["device"])
    try:
        visualise_gradcam(inv_model, conv_model, test_loader, cfg, num_samples=8)
    except Exception as exc:
        # GradCAM can fail on certain hardware/backends; log and continue
        logger.warning("GradCAM visualisation failed: %s", exc)

    # -----------------------------------------------------------------------
    # 7. Console report
    # -----------------------------------------------------------------------
    print_classification_reports(inv_history, conv_history)
    print_summary_table(
        inv_metrics,
        conv_metrics,
        inv_history,
        conv_history,
        inv_params,
        conv_params,
    )

    logger.info("All outputs saved to '%s'. Experiment complete.", cfg["output_dir"])


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
