"""
Swin-SSM-RothC: physics-constrained SOC prediction framework
================================================================================
It implements:
  1) Swin Transformer spatial encoder for 15 x 15 neighborhood patches with 27 channels.
  2) Mamba-style selective SSM temporal encoder for 12 monthly steps with 3 variables.
  3) Task-specific heads for SOC_DL, Q10, and DPM/RPM.
  4) Differentiable RothC-style monthly SOC module from 1990 to 2024.
  5) Fusion: SOC_Final = alpha * SOC_DL + (1 - alpha) * SOC_RothC.
  6) Composite loss: MSE(SOC_Final, SOC_obs) + KL Gaussian prior penalties.
  7) Cross-validation hyperparameter search and independent test evaluation.

Expected data format
--------------------
The recommended input is an .npz file for the training set and another .npz file for
independent testing. Each .npz should contain the following arrays:

Required arrays:
  y_soc             : shape [N]
                      Observed SOC content.

  spatial_patches   : shape [N, 27, 15, 15]
                      Multi-channel neighborhood patches around each soil sample.
                      These 27 channels correspond to non-time-series variables.
                      The script pads 15 x 15 to 16 x 16 before Swin partitioning.

  temporal_seq      : shape [N, 12, 3]
                      Monthly sequence for the SSM encoder.
                      The three variables should be ordered as [MNDVI, MAT, MTP]
                      or a consistent order documented by the user.

  rothc_drivers     : shape [N, 35, 12, 3]
                      Monthly RothC forcing from 1990 to 2024 inclusive.
                      35 years x 12 months x 3 variables.
                      The last dimension must be [temperature, precipitation, open-pan evaporation/PET].

  clay              : shape [N]
                      Clay content, preferably percentage [%].

  bulk_density      : shape [N]
                      Bulk density, usually g cm^-3.

  soil_depth        : shape [N]
                      Soil depth, usually cm.

  initial_soc       : shape [N]
                      Initial SOC content used to initialize RothC, e.g. SOC in 1990.

  manure            : shape [N, 35, 12] or [N]
                      Monthly manure/C input. If [N], the value is repeated for all months.

Optional arrays:
  sample_id         : shape [N]
                      Sample identifiers.

Author: Xiangtian Meng.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Reproducibility utilities
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """Set random seeds to improve reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# =============================================================================
# 2. Metrics and plotting
# =============================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute common regression metrics for SOC prediction."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))
    # RPIQ is often more robust than RPD for skewed soil properties.
    iqr = float(np.percentile(y_true, 75) - np.percentile(y_true, 25))
    rpiq = float(iqr / rmse) if rmse > 0 else np.nan
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "Bias": bias, "RPIQ": rpiq}


def save_scatter(y_true: np.ndarray, y_pred: np.ndarray, out_png: Path, out_pdf: Path, title: str) -> None:
    metrics = regression_metrics(y_true, y_pred)
    plt.figure(figsize=(5.2, 5.2))
    plt.scatter(y_true, y_pred, s=12, alpha=0.65)
    mn = min(float(np.min(y_true)), float(np.min(y_pred)))
    mx = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1)
    plt.xlabel("Observed SOC")
    plt.ylabel("Predicted SOC")
    plt.title(title)
    txt = f"R² = {metrics['R2']:.3f}\nRMSE = {metrics['RMSE']:.3f}\nMAE = {metrics['MAE']:.3f}\nRPIQ = {metrics['RPIQ']:.3f}"
    plt.text(0.05, 0.95, txt, transform=plt.gca().transAxes, va="top", ha="left")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()


def save_loss_curve(log_df: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    plt.figure(figsize=(6.2, 4.2))
    if "train_loss" in log_df:
        plt.plot(log_df["epoch"], log_df["train_loss"], label="Training loss")
    if "val_loss" in log_df:
        plt.plot(log_df["epoch"], log_df["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.savefig(out_pdf)
    plt.close()


# =============================================================================
# 3. Dataset and normalization
# =============================================================================

class NPZScaler:
    """
    Standardize selected input arrays using training-set statistics only.

    Notes:
    - Spatial patches are standardized channel-wise over N,H,W.
    - Temporal sequences are standardized variable-wise over N,T.
    - RothC monthly climate drivers are standardized only for neural-network inputs
      if used by the network. Here RothC drivers are process inputs and are not
      standardized, because the physical module needs real units.
    - Target SOC is not standardized because the physical fusion and loss should
      remain in SOC units.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.spatial_mean = None
        self.spatial_std = None
        self.temporal_mean = None
        self.temporal_std = None

    def fit(self, spatial: np.ndarray, temporal: np.ndarray) -> "NPZScaler":
        self.spatial_mean = spatial.mean(axis=(0, 2, 3), keepdims=True)
        self.spatial_std = spatial.std(axis=(0, 2, 3), keepdims=True) + self.eps
        self.temporal_mean = temporal.mean(axis=(0, 1), keepdims=True)
        self.temporal_std = temporal.std(axis=(0, 1), keepdims=True) + self.eps
        return self

    def transform_spatial(self, spatial: np.ndarray) -> np.ndarray:
        return (spatial - self.spatial_mean) / self.spatial_std

    def transform_temporal(self, temporal: np.ndarray) -> np.ndarray:
        return (temporal - self.temporal_mean) / self.temporal_std

    def state_dict(self) -> Dict[str, list]:
        return {
            "spatial_mean": self.spatial_mean.tolist(),
            "spatial_std": self.spatial_std.tolist(),
            "temporal_mean": self.temporal_mean.tolist(),
            "temporal_std": self.temporal_std.tolist(),
        }


class SOCRothCDataset(Dataset):

    REQUIRED_KEYS = [
        "y_soc",
        "spatial_patches",
        "temporal_seq",
        "rothc_drivers",
        "clay",
        "bulk_density",
        "soil_depth",
        "initial_soc",
        "manure",
    ]

    def __init__(self, npz_path: str | Path, scaler: Optional[NPZScaler] = None, fit_scaler: bool = False):
        self.npz_path = Path(npz_path)
        data = np.load(self.npz_path, allow_pickle=True)
        for key in self.REQUIRED_KEYS:
            if key not in data:
                raise KeyError(f"Missing required key '{key}' in {self.npz_path}. See script header for expected .npz format.")

        y = data["y_soc"].astype(np.float32).reshape(-1)
        spatial = data["spatial_patches"].astype(np.float32)
        temporal = data["temporal_seq"].astype(np.float32)
        rothc = data["rothc_drivers"].astype(np.float32)
        clay = data["clay"].astype(np.float32).reshape(-1)
        bd = data["bulk_density"].astype(np.float32).reshape(-1)
        depth = data["soil_depth"].astype(np.float32).reshape(-1)
        init_soc = data["initial_soc"].astype(np.float32).reshape(-1)
        manure = data["manure"].astype(np.float32)

        # Validate shapes against the manuscript-aligned design.
        n = y.shape[0]
        if spatial.shape != (n, 27, 15, 15):
            raise ValueError(f"spatial_patches must have shape [N, 27, 15, 15], got {spatial.shape}.")
        if temporal.shape != (n, 12, 3):
            raise ValueError(f"temporal_seq must have shape [N, 12, 3], got {temporal.shape}.")
        if rothc.shape != (n, 35, 12, 3):
            raise ValueError(f"rothc_drivers must have shape [N, 35, 12, 3], got {rothc.shape}.")
        if manure.ndim == 1:
            manure = np.repeat(manure.reshape(n, 1, 1), 35, axis=1)
            manure = np.repeat(manure, 12, axis=2)
        if manure.shape != (n, 35, 12):
            raise ValueError(f"manure must have shape [N] or [N, 35, 12], got {manure.shape}.")

        if scaler is None:
            scaler = NPZScaler()
        if fit_scaler:
            scaler.fit(spatial, temporal)
        self.scaler = scaler
        spatial = scaler.transform_spatial(spatial)
        temporal = scaler.transform_temporal(temporal)

        self.y = torch.from_numpy(y)
        self.spatial = torch.from_numpy(spatial)
        self.temporal = torch.from_numpy(temporal)
        self.rothc = torch.from_numpy(rothc)
        self.clay = torch.from_numpy(clay)
        self.bd = torch.from_numpy(bd)
        self.depth = torch.from_numpy(depth)
        self.init_soc = torch.from_numpy(init_soc)
        self.manure = torch.from_numpy(manure)
        self.sample_id = data["sample_id"] if "sample_id" in data else np.arange(n).astype(str)

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "y_soc": self.y[idx],
            "spatial_patches": self.spatial[idx],
            "temporal_seq": self.temporal[idx],
            "rothc_drivers": self.rothc[idx],
            "clay": self.clay[idx],
            "bulk_density": self.bd[idx],
            "soil_depth": self.depth[idx],
            "initial_soc": self.init_soc[idx],
            "manure": self.manure[idx],
        }


# =============================================================================
# 4. Swin Transformer spatial encoder
# =============================================================================

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition feature maps into non-overlapping windows.

    Args:
        x: [B, H, W, C]
    Returns:
        windows: [num_windows*B, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """Reverse window partition."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention used in Swin Transformer."""

    def __init__(self, dim: int, window_size: int, num_heads: int, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinBlock(nn.Module):
    """Swin Transformer block with optional shifted windows."""

    def __init__(self, dim: int, input_resolution: Tuple[int, int], num_heads: int, window_size: int = 4, shift_size: int = 0, mlp_ratio: float = 4.0, drop: float = 0.1):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        H, W = input_resolution
        if min(H, W) <= window_size:
            self.window_size = min(H, W)
            self.shift_size = 0
        assert 0 <= self.shift_size < self.window_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, self.window_size, num_heads, proj_drop=drop, attn_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop=drop)

        if self.shift_size > 0:
            self.register_buffer("attn_mask", self.calculate_mask(H, W), persistent=False)
        else:
            self.attn_mask = None

    def calculate_mask(self, H: int, W: int) -> torch.Tensor:
        img_mask = torch.zeros((1, H, W, 1))
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging(nn.Module):
    """Patch merging layer in Swin Transformer."""

    def __init__(self, input_resolution: Tuple[int, int], dim: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W
        assert H % 2 == 0 and W % 2 == 0
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class BasicLayer(nn.Module):
    """A stage of Swin blocks followed by optional patch merging."""

    def __init__(self, dim: int, input_resolution: Tuple[int, int], depth: int, num_heads: int, window_size: int, downsample: bool, drop: float):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                drop=drop,
            )
            for i in range(depth)
        ])
        self.downsample = PatchMerging(input_resolution, dim) if downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class SwinTinySpatialEncoder(nn.Module):
    """
    Lightweight Swin-Tiny-style spatial encoder.

    Manuscript settings:
      - input patch: 15 x 15 neighborhood, padded to 16 x 16
      - input channels: 27 non-time-series variables
      - patch size: 2
      - embedding dimension: 96
      - depths: [2, 2, 6, 2]
      - heads: [3, 6, 12, 24]
      - window size: 4
      - dropout: 0.1

    The final representation is obtained by global average pooling.
    """

    def __init__(self, in_chans: int = 27, patch_size: int = 2, embed_dim: int = 96, depths: List[int] = [2, 2, 6, 2], num_heads: List[int] = [3, 6, 12, 24], window_size: int = 4, drop: float = 0.1):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.pad_to = 16
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_drop = nn.Dropout(drop)

        resolutions = [(8, 8), (4, 4), (2, 2), (1, 1)]
        dims = [embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
        layers = []
        for i in range(4):
            layers.append(
                BasicLayer(
                    dim=dims[i],
                    input_resolution=resolutions[i],
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    downsample=(i < 3),
                    drop=drop,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(dims[-1])
        self.out_dim = dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 27, 15, 15]
        if x.shape[-2:] != (15, 15):
            raise ValueError(f"Swin encoder expects [B, 27, 15, 15], got {tuple(x.shape)}")
        # Zero-pad 15 x 15 to 16 x 16 as described in the manuscript.
        x = F.pad(x, pad=(0, 1, 0, 1), mode="constant", value=0.0)
        x = self.patch_embed(x)  # [B, 96, 8, 8]
        x = x.flatten(2).transpose(1, 2)  # [B, 64, 96]
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x = x.mean(dim=1)  # global average pooling over final-stage tokens
        return x


# =============================================================================
# 5. Mamba-style selective SSM temporal encoder
# =============================================================================

class SelectiveSSMBlock(nn.Module):
    """
    Mamba-style selective state-space block.

    """

    def __init__(self, d_model: int = 256, d_state: int = 16, expand: int = 2, d_conv: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=d_conv - 1, groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, self.d_inner * 2 + self.d_state)
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.dropout = nn.Dropout(dropout)
        # Stable negative transition parameters. A = -softplus(A_log).
        self.A_log = nn.Parameter(torch.randn(self.d_inner, self.d_state) * 0.02)
        self.D = nn.Parameter(torch.ones(self.d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        B, T, _ = x.shape
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)
        # Causal depthwise convolution over the temporal dimension.
        u = x_inner.transpose(1, 2)
        u = self.conv1d(u)[..., :T]
        u = F.silu(u.transpose(1, 2))  # [B, T, d_inner]

        params = self.x_proj(u)
        delta_raw, B_raw, C_raw = torch.split(params, [self.d_inner, self.d_inner, self.d_state], dim=-1)
        delta = F.softplus(delta_raw) + 1e-4
        B_t = torch.tanh(B_raw)
        C_t = torch.tanh(C_raw)
        A = -F.softplus(self.A_log)  # [d_inner, d_state]

        state = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            dt = delta[:, t, :].unsqueeze(-1)  # [B, d_inner, 1]
            At = torch.exp(dt * A.unsqueeze(0))
            Bt = (dt * B_t[:, t, :].unsqueeze(-1))
            state = At * state + Bt
            y_t = (state * C_t[:, t, :].unsqueeze(1)).sum(dim=-1) + self.D.unsqueeze(0) * u[:, t, :]
            ys.append(y_t)
        y = torch.stack(ys, dim=1)
        y = y * F.silu(z)
        y = self.out_proj(y)
        y = self.dropout(y)
        return y


class SSMTemporalEncoder(nn.Module):
    """
    Selective SSM temporal encoder for monthly variables.

    Settings:
      - sequence length: 12 monthly steps
      - variables: MNDVI, MAT, MTP, or another documented 3-variable order
      - n_layers = 4
      - model width = 256
      - state dimension = 16
      - expansion ratio = 2
      - 1D convolution kernel size = 4
      - dropout = 0.1
    """

    def __init__(self, input_dim: int = 3, d_model: int = 256, n_layers: int = 4, d_state: int = 16, expand: int = 2, d_conv: int = 4, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([SelectiveSSMBlock(d_model, d_state, expand, d_conv, dropout) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 12, 3]
        if x.shape[1:] != (12, 3):
            raise ValueError(f"SSM encoder expects [B, 12, 3], got {tuple(x.shape)}")
        h = self.input_proj(x)
        for block, norm in zip(self.layers, self.norms):
            h = h + block(norm(h))
        h = self.final_norm(h)
        # Use mean pooling over 12 months as advanced temporal information (ATI).
        return h.mean(dim=1)


# =============================================================================
# 6. Differentiable RothC module
# =============================================================================

class DifferentiableRothC(nn.Module):
    """
    Differentiable RothC-style monthly SOC module.

    This module explicitly represents the five RothC carbon pools:
      DPM: decomposable plant material
      RPM: resistant plant material
      BIO: microbial biomass
      HUM: humified organic matter
      IOM: inert organic matter

    Inputs:
      rothc_drivers: [B, 35, 12, 3], variables ordered as [temperature, precipitation, PET]
      clay: [B]
      bulk_density: [B]
      soil_depth: [B]
      initial_soc: [B]
      manure: [B, 35, 12]
      q10: [B]
      dpm_rpm: [B]

    Output:
      SOC_RothC: [B], averaged SOC over the selected target years.
    """

    def __init__(self, start_year: int = 1990, end_year: int = 2024, target_average: str = "all", eps: float = 1e-6):
        super().__init__()
        self.start_year = start_year
        self.end_year = end_year
        self.n_years = end_year - start_year + 1
        self.target_average = target_average
        self.eps = eps

        # Annual decomposition rates commonly associated with RothC pools.
        # Converted to monthly inside forward().
        self.register_buffer("k_year", torch.tensor([10.0, 0.30, 0.66, 0.02], dtype=torch.float32))

    def _temperature_modifier_q10(self, temp: torch.Tensor, q10: torch.Tensor, ref_temp: float = 10.0) -> torch.Tensor:
        """Q10 temperature response, differentiable and constrained to positive values."""
        return torch.pow(q10.unsqueeze(-1).clamp(1.01, 5.0), (temp - ref_temp) / 10.0).clamp(0.01, 10.0)

    def _moisture_modifier(self, precip: torch.Tensor, pet: torch.Tensor) -> torch.Tensor:
        """Simple differentiable monthly moisture modifier based on precipitation/PET ratio."""
        ratio = precip / (pet + self.eps)
        # Smooth saturation; low when dry, approaching 1 under moist conditions.
        modifier = ratio / (ratio + 0.5)
        return modifier.clamp(0.05, 1.2)

    def _clay_partition(self, clay: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        clay_frac = (clay / 100.0).clamp(0.01, 0.80)
        hum_frac = (0.35 + 0.25 * clay_frac).clamp(0.25, 0.60)
        bio_frac = (0.05 + 0.05 * clay_frac).clamp(0.03, 0.12)
        co2_frac = (1.0 - hum_frac - bio_frac).clamp(0.25, 0.70)
        total = hum_frac + bio_frac + co2_frac
        return co2_frac / total, bio_frac / total, hum_frac / total

    def _initial_pools(self, initial_soc: torch.Tensor, dpm_rpm: torch.Tensor) -> torch.Tensor:
        """Initialize five conceptual pools from initial SOC and DPM/RPM ratio."""
        B = initial_soc.shape[0]
        soc = initial_soc.clamp_min(0.01)
        # IOM fraction is represented as a modest stable fraction for differentiability.
        # Replace with Falloon et al. IOM equation if stock units and consistent units are available.
        iom = 0.049 * torch.pow(soc, 1.139).clamp(max=soc * 0.50)
        active = (soc - iom).clamp_min(0.01)
        dpm_rpm = dpm_rpm.clamp(0.2, 5.0)
        dpm0 = active * (dpm_rpm / (1.0 + dpm_rpm)) * 0.08
        rpm0 = active * (1.0 / (1.0 + dpm_rpm)) * 0.25
        bio0 = active * 0.03
        hum0 = (active - dpm0 - rpm0 - bio0).clamp_min(0.01)
        pools = torch.stack([dpm0, rpm0, bio0, hum0, iom], dim=1)
        return pools

    def forward(self, rothc_drivers: torch.Tensor, clay: torch.Tensor, bulk_density: torch.Tensor, soil_depth: torch.Tensor, initial_soc: torch.Tensor, manure: torch.Tensor, q10: torch.Tensor, dpm_rpm: torch.Tensor) -> torch.Tensor:
        B = initial_soc.shape[0]
        if rothc_drivers.shape[1:] != (self.n_years, 12, 3):
            raise ValueError(f"rothc_drivers must be [B, {self.n_years}, 12, 3], got {tuple(rothc_drivers.shape)}")

        pools = self._initial_pools(initial_soc, dpm_rpm)
        k_month = self.k_year.to(rothc_drivers.device).view(1, 4) / 12.0
        co2_frac, bio_frac, hum_frac = self._clay_partition(clay)

        annual_soc = []
        for y in range(self.n_years):
            for m in range(12):
                temp = rothc_drivers[:, y, m, 0]
                precip = rothc_drivers[:, y, m, 1]
                pet = rothc_drivers[:, y, m, 2]
                temp_mod = self._temperature_modifier_q10(temp, q10).squeeze(-1)
                moist_mod = self._moisture_modifier(precip, pet)
                rate_mod = (temp_mod * moist_mod).unsqueeze(1)

                # Carbon input from manure is split by predicted DPM/RPM.
                c_input = manure[:, y, m].clamp_min(0.0)
                ratio = dpm_rpm.clamp(0.2, 5.0)
                input_dpm = c_input * ratio / (1.0 + ratio)
                input_rpm = c_input / (1.0 + ratio)
                pools[:, 0] = pools[:, 0] + input_dpm
                pools[:, 1] = pools[:, 1] + input_rpm

                # Decompose active pools DPM, RPM, BIO, HUM. IOM is inert.
                active = pools[:, :4].clamp_min(0.0)
                decomposed = active * (1.0 - torch.exp(-k_month * rate_mod))
                pools[:, :4] = active - decomposed

                dec_total = decomposed.sum(dim=1)
                pools[:, 2] = pools[:, 2] + dec_total * bio_frac
                pools[:, 3] = pools[:, 3] + dec_total * hum_frac
                # CO2 fraction leaves the SOC system.

                pools = pools.clamp_min(0.0)
            annual_soc.append(pools.sum(dim=1))

        annual_soc = torch.stack(annual_soc, dim=1)  # [B, 35]

        if self.target_average == "1990s":
            # 1990-1995, inclusive -> first 6 years.
            return annual_soc[:, 0:6].mean(dim=1)
        if self.target_average == "2000s":
            # 1996-2005 -> indices 6:16.
            return annual_soc[:, 6:16].mean(dim=1)
        if self.target_average == "2010s":
            # 2006-2015 -> indices 16:26.
            return annual_soc[:, 16:26].mean(dim=1)
        if self.target_average == "2020s":
            # 2016-2024 -> indices 26:35.
            return annual_soc[:, 26:35].mean(dim=1)
        # Default: average 1990-2024. Change this to match your sample's target period.
        return annual_soc.mean(dim=1)


# =============================================================================
# 7. Full Swin-SSM-RothC model
# =============================================================================

class PositiveRangeHead(nn.Module):
    """Regression head with soft range constraints for physical parameters."""

    def __init__(self, in_dim: int, hidden_dim: int, min_val: float, max_val: float, dropout: float = 0.1):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x).squeeze(-1)
        return self.min_val + (self.max_val - self.min_val) * torch.sigmoid(raw)


class SOCRegressionHead(nn.Module):
    """SOC prediction head."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),  # SOC is non-negative.
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SwinSSMRothCModel(nn.Module):
    """Complete Swin-SSM-RothC model."""

    def __init__(self, alpha: float = 0.75, target_average: str = "all", dropout: float = 0.1, ssm_width: int = 256):
        super().__init__()
        self.alpha = float(alpha)
        self.spatial_encoder = SwinTinySpatialEncoder(drop=dropout)
        self.temporal_encoder = SSMTemporalEncoder(d_model=ssm_width, dropout=dropout)
        fused_dim = self.spatial_encoder.out_dim + self.temporal_encoder.out_dim
        self.fusion_norm = nn.LayerNorm(fused_dim)
        self.soc_head = SOCRegressionHead(fused_dim, hidden_dim=256, dropout=dropout)
        self.q10_head = PositiveRangeHead(fused_dim, hidden_dim=256, min_val=0.8, max_val=5.0, dropout=dropout)
        self.dpmrpm_head = PositiveRangeHead(fused_dim, hidden_dim=256, min_val=0.2, max_val=5.0, dropout=dropout)
        self.rothc = DifferentiableRothC(target_average=target_average)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ASI = self.spatial_encoder(batch["spatial_patches"])
        ATI = self.temporal_encoder(batch["temporal_seq"])
        fused = self.fusion_norm(torch.cat([ASI, ATI], dim=1))

        soc_dl = self.soc_head(fused)
        q10 = self.q10_head(fused)
        dpmrpm = self.dpmrpm_head(fused)
        soc_rothc = self.rothc(
            rothc_drivers=batch["rothc_drivers"],
            clay=batch["clay"],
            bulk_density=batch["bulk_density"],
            soil_depth=batch["soil_depth"],
            initial_soc=batch["initial_soc"],
            manure=batch["manure"],
            q10=q10,
            dpm_rpm=dpmrpm,
        )
        soc_final = self.alpha * soc_dl + (1.0 - self.alpha) * soc_rothc
        return {
            "SOC_DL": soc_dl,
            "Q10": q10,
            "DPM_RPM": dpmrpm,
            "SOC_RothC": soc_rothc,
            "SOC_Final": soc_final,
            "ASI": ASI,
            "ATI": ATI,
        }


# =============================================================================
# 8. Loss function
# =============================================================================

@dataclass
class LossConfig:
    lambda_q10: float = 0.01
    lambda_dpmrpm: float = 0.01
    q10_prior_mean: float = 2.0
    q10_prior_sd: float = 0.5
    dpmrpm_prior_mean: float = 1.44
    dpmrpm_prior_sd: float = 0.2
    main_loss: str = "mse"


def gaussian_prior_penalty(x: torch.Tensor, mean: float, sd: float) -> torch.Tensor:
    """
    KL Gaussian prior penalty for deterministic neural outputs.

    For deterministic predictions without predicted variance, minimizing
    ((x - mean)^2 / (2*sd^2)) is equivalent to minimizing the negative log prior
    up to a constant. This acts as the manuscript's KL-like soft constraint.
    """
    return torch.mean((x - mean) ** 2 / (2.0 * sd ** 2))


def compute_loss(outputs: Dict[str, torch.Tensor], y: torch.Tensor, cfg: LossConfig) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred = outputs["SOC_Final"]
    if cfg.main_loss == "mse":
        main = F.mse_loss(pred, y)
    elif cfg.main_loss == "mae":
        main = F.l1_loss(pred, y)
    else:
        raise ValueError("main_loss must be 'mse' or 'mae'.")

    q10_prior = gaussian_prior_penalty(outputs["Q10"], cfg.q10_prior_mean, cfg.q10_prior_sd)
    dpm_prior = gaussian_prior_penalty(outputs["DPM_RPM"], cfg.dpmrpm_prior_mean, cfg.dpmrpm_prior_sd)
    total = main + cfg.lambda_q10 * q10_prior + cfg.lambda_dpmrpm * dpm_prior
    return total, {
        "main_loss": float(main.detach().cpu()),
        "q10_prior": float(q10_prior.detach().cpu()),
        "dpmrpm_prior": float(dpm_prior.detach().cpu()),
        "total_loss": float(total.detach().cpu()),
    }


# =============================================================================
# 9. Training and evaluation
# =============================================================================

@dataclass
class TrainConfig:
    batch_size: int = 32
    max_epochs: int = 200
    patience: int = 25
    lr: float = 1e-5
    weight_decay: float = 0.0
    alpha: float = 0.75
    dropout: float = 0.1
    ssm_width: int = 256
    target_average: str = "all"
    num_workers: int = 0
    seed: int = 42


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def train_one_model(train_ds: Dataset, val_ds: Dataset, cfg: TrainConfig, loss_cfg: LossConfig, device: torch.device, out_dir: Optional[Path] = None) -> Tuple[SwinSSMRothCModel, pd.DataFrame, Dict[str, float]]:
    set_seed(cfg.seed)
    model = SwinSSMRothCModel(alpha=cfg.alpha, target_average=cfg.target_average, dropout=cfg.dropout, ssm_width=cfg.ssm_width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, drop_last=False)

    best_val = float("inf")
    best_state = None
    patience_counter = 0
    logs = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            loss, parts = compute_loss(outputs, batch["y_soc"], loss_cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch_to_device(batch, device)
                outputs = model(batch)
                loss, parts = compute_loss(outputs, batch["y_soc"], loss_cfg)
                val_losses.append(float(loss.detach().cpu()))
                y_true.append(batch["y_soc"].detach().cpu().numpy())
                y_pred.append(outputs["SOC_Final"].detach().cpu().numpy())

        y_true_np = np.concatenate(y_true)
        y_pred_np = np.concatenate(y_pred)
        met = regression_metrics(y_true_np, y_pred_np)
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        logs.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in met.items()}})

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    log_df = pd.DataFrame(logs)
    final_metrics = evaluate_model(model, val_loader, device)["metrics"]
    if out_dir is not None:
        torch.save(model.state_dict(), out_dir / "best_model.pt")
        log_df.to_csv(out_dir / "training_log.csv", index=False, encoding="utf-8-sig")
    return model, log_df, final_metrics


def evaluate_model(model: SwinSSMRothCModel, loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    model.eval()
    all_y, all_final, all_dl, all_rothc, all_q10, all_dpm = [], [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch)
            all_y.append(batch["y_soc"].detach().cpu().numpy())
            all_final.append(outputs["SOC_Final"].detach().cpu().numpy())
            all_dl.append(outputs["SOC_DL"].detach().cpu().numpy())
            all_rothc.append(outputs["SOC_RothC"].detach().cpu().numpy())
            all_q10.append(outputs["Q10"].detach().cpu().numpy())
            all_dpm.append(outputs["DPM_RPM"].detach().cpu().numpy())

    y = np.concatenate(all_y)
    final = np.concatenate(all_final)
    pred_df = pd.DataFrame({
        "SOC_obs": y,
        "SOC_Final": final,
        "SOC_DL": np.concatenate(all_dl),
        "SOC_RothC": np.concatenate(all_rothc),
        "Q10_pred": np.concatenate(all_q10),
        "DPM_RPM_pred": np.concatenate(all_dpm),
    })
    return {"metrics": regression_metrics(y, final), "predictions": pred_df}


# =============================================================================
# 10. Cross-validation and final training
# =============================================================================

def make_config_from_params(base: TrainConfig, params: Dict[str, Any]) -> TrainConfig:
    d = asdict(base)
    d.update(params)
    return TrainConfig(**d)


def cross_validate(dataset: SOCRothCDataset, base_cfg: TrainConfig, loss_cfg: LossConfig, device: torch.device, output_dir: Path, n_splits: int = 5) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Cross-validation hyperparameter search."""
    # Compact grid by default. You may expand it for the final manuscript run.
    grid = [
        {"alpha": a, "dropout": dr, "lr": lr}
        for a in [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]
        for dr in [0.1]
        for lr in [1e-5]
    ]

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=base_cfg.seed)
    rows = []
    best_params = None
    best_score = float("inf")

    indices = np.arange(len(dataset))
    for param_id, params in enumerate(grid, start=1):
        fold_metrics = []
        for fold, (tr_idx, va_idx) in enumerate(kf.split(indices), start=1):
            fold_cfg = make_config_from_params(base_cfg, params)
            train_subset = Subset(dataset, tr_idx.tolist())
            val_subset = Subset(dataset, va_idx.tolist())
            _, _, met = train_one_model(train_subset, val_subset, fold_cfg, loss_cfg, device)
            fold_metrics.append(met)
            rows.append({"param_id": param_id, "fold": fold, **params, **met})

        mean_rmse = float(np.mean([m["RMSE"] for m in fold_metrics]))
        if mean_rmse < best_score:
            best_score = mean_rmse
            best_params = params

    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(output_dir / "cv_results.csv", index=False, encoding="utf-8-sig")
    with open(output_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump({"best_params": best_params, "selection_metric": "mean CV RMSE", "best_score": best_score}, f, indent=2)
    return best_params, cv_df


# =============================================================================
# 11. Synthetic demo data generator
# =============================================================================

def make_demo_npz(train_path: Path, test_path: Path, n_train: int = 96, n_test: int = 32, seed: int = 42) -> None:
    """Create small synthetic data to verify code execution only."""
    rng = np.random.default_rng(seed)

    def make(n: int) -> Dict[str, np.ndarray]:
        spatial = rng.normal(0, 1, size=(n, 27, 15, 15)).astype(np.float32)
        temporal = rng.normal(0, 1, size=(n, 12, 3)).astype(np.float32)
        temp = rng.normal(8, 10, size=(n, 35, 12, 1))
        pr = rng.gamma(2.0, 30.0, size=(n, 35, 12, 1))
        pet = rng.gamma(2.0, 25.0, size=(n, 35, 12, 1)) + 1.0
        rothc = np.concatenate([temp, pr, pet], axis=-1).astype(np.float32)
        clay = rng.uniform(10, 45, size=n).astype(np.float32)
        bd = rng.uniform(1.0, 1.5, size=n).astype(np.float32)
        depth = np.full(n, 20.0, dtype=np.float32)
        initial_soc = rng.uniform(15, 45, size=n).astype(np.float32)
        manure = rng.uniform(0.05, 0.5, size=(n, 35, 12)).astype(np.float32)
        # Synthetic SOC: nonlinear combination, only for testing.
        y = (0.55 * initial_soc + 0.25 * clay + 2.0 * temporal[:, :, 0].mean(axis=1) + rng.normal(0, 2, size=n)).astype(np.float32)
        y = np.clip(y, 1, None)
        return dict(
            y_soc=y,
            spatial_patches=spatial,
            temporal_seq=temporal,
            rothc_drivers=rothc,
            clay=clay,
            bulk_density=bd,
            soil_depth=depth,
            initial_soc=initial_soc,
            manure=manure,
            sample_id=np.array([f"S{i:05d}" for i in range(n)]),
        )

    np.savez_compressed(train_path, **make(n_train))
    np.savez_compressed(test_path, **make(n_test))


# =============================================================================
# 12. Main entry point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manuscript-aligned Swin-SSM-RothC SOC prediction model")
    parser.add_argument("--train_npz", type=str, default="train_swin_ssm_rothc.npz")
    parser.add_argument("--test_npz", type=str, default="test_swin_ssm_rothc.npz")
    parser.add_argument("--output_dir", type=str, default="swin_ssm_rothc_output")
    parser.add_argument("--make_demo_data", action="store_true", help="Create synthetic .npz data to verify code execution only.")
    parser.add_argument("--skip_cv", action="store_true", help="Skip CV and use default hyperparameters.")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--target_average", type=str, default="all", choices=["all", "1990s", "2000s", "2010s", "2020s"])
    parser.add_argument("--main_loss", type=str, default="mse", choices=["mse", "mae"])
    parser.add_argument("--lambda_q10", type=float, default=0.01)
    parser.add_argument("--lambda_dpmrpm", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out_dir = ensure_dir(args.output_dir)
    device = get_device()

    train_npz = Path(args.train_npz)
    test_npz = Path(args.test_npz)
    if args.make_demo_data:
        make_demo_npz(train_npz, test_npz, seed=args.seed)
        print(f"Demo data written to {train_npz} and {test_npz}")

    # Fit scaler on training data only, then reuse it for independent testing.
    train_ds = SOCRothCDataset(train_npz, scaler=None, fit_scaler=True)
    test_ds = SOCRothCDataset(test_npz, scaler=train_ds.scaler, fit_scaler=False)

    with open(out_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(train_ds.scaler.state_dict(), f)

    base_cfg = TrainConfig(
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lr=args.lr,
        alpha=args.alpha,
        dropout=args.dropout,
        target_average=args.target_average,
        seed=args.seed,
    )
    loss_cfg = LossConfig(
        lambda_q10=args.lambda_q10,
        lambda_dpmrpm=args.lambda_dpmrpm,
        main_loss=args.main_loss,
    )

    if args.skip_cv:
        best_params = {"alpha": args.alpha, "dropout": args.dropout, "lr": args.lr}
        pd.DataFrame([{**best_params, "note": "CV skipped; default parameters used."}]).to_csv(out_dir / "cv_results.csv", index=False, encoding="utf-8-sig")
        with open(out_dir / "best_params.json", "w", encoding="utf-8") as f:
            json.dump({"best_params": best_params, "note": "CV skipped"}, f, indent=2)
    else:
        best_params, _ = cross_validate(train_ds, base_cfg, loss_cfg, device, out_dir, n_splits=args.n_splits)

    final_cfg = make_config_from_params(base_cfg, best_params)

    # Split training data into a final internal validation set for early stopping.
    all_indices = np.arange(len(train_ds))
    tr_idx, va_idx = train_test_split(all_indices, test_size=0.2, random_state=args.seed, shuffle=True)
    train_subset = Subset(train_ds, tr_idx.tolist())
    val_subset = Subset(train_ds, va_idx.tolist())

    model, log_df, val_metrics = train_one_model(train_subset, val_subset, final_cfg, loss_cfg, device, out_dir=out_dir)
    log_df.to_csv(out_dir / "training_log_final.csv", index=False, encoding="utf-8-sig")
    save_loss_curve(log_df, out_dir / "loss_curve_final.png", out_dir / "loss_curve_final.pdf")

    val_loader = DataLoader(val_subset, batch_size=final_cfg.batch_size, shuffle=False, num_workers=final_cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=final_cfg.batch_size, shuffle=False, num_workers=final_cfg.num_workers)

    val_eval = evaluate_model(model, val_loader, device)
    test_eval = evaluate_model(model, test_loader, device)

    val_eval["predictions"].to_csv(out_dir / "internal_validation_predictions.csv", index=False, encoding="utf-8-sig")
    test_eval["predictions"].to_csv(out_dir / "independent_test_predictions.csv", index=False, encoding="utf-8-sig")

    metrics_df = pd.DataFrame([
        {"Dataset": "Internal validation", **val_eval["metrics"]},
        {"Dataset": "Independent test", **test_eval["metrics"]},
    ])
    metrics_df.to_csv(out_dir / "final_metrics.csv", index=False, encoding="utf-8-sig")

    save_scatter(
        test_eval["predictions"]["SOC_obs"].values,
        test_eval["predictions"]["SOC_Final"].values,
        out_dir / "scatter_independent_test.png",
        out_dir / "scatter_independent_test.pdf",
        title="Independent test: Swin-SSM-RothC",
    )

    metadata = {
        "model": "Swin-SSM-RothC",
        "spatial_encoder": "Swin-Tiny style; 15x15 patches padded to 16x16; patch size 2; embed dim 96; depths [2,2,6,2]; heads [3,6,12,24]; window size 4",
        "temporal_encoder": "Mamba-style selective SSM; 4 layers; width 256; state dim 16; expansion 2; conv kernel 4",
        "rothc_module": "Differentiable RothC-style 5-pool monthly simulation from 1990 to 2024",
        "loss": asdict(loss_cfg),
        "train_config": asdict(final_cfg),
        "device": str(device),
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nFinished Swin-SSM-RothC run.")
    print(metrics_df)
    print(f"Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
