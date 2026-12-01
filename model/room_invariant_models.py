"""
room_invariant_models.py — Compact Room-Invariant Fall Detection Models
=======================================================================

Provides lightweight, room-invariant model architectures designed specifically
for small real-fall datasets and cross-room generalization:

  1. ``AttentiveStatisticsPooling`` — Learned temporal attention pooling
     (weighted mean + std), fixing the uniform ``mean(dim=1)`` dilution in the
     legacy ``AttentionLayer``.
  2. ``LightweightSpectrogramCNN`` (~35k params) — 2D-CNN on the 3-channel
     gain- & subcarrier-permutation-invariant STFT Doppler spectrogram.
  3. ``PrunedDopplerBiLSTM`` (~62k params, 15x smaller than legacy 968k) —
     Compact 1D-CNN + 1-layer BiLSTM + ``AttentiveStatisticsPooling``.
  4. ``FocalLoss`` & ``TemperatureScaler`` — Clean single-stage class-imbalance
     training and post-hoc probability calibration.
  5. ``ProductionFallModelBundle`` — Unified deployment artifact used by
     ``realtime_unified_monitor.py`` and ``realtime_detect.py``.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar


class AttentiveStatisticsPooling(nn.Module):
    """Learned temporal attention pooling producing weighted mean + weighted std.

    Unlike uniform ``mean(dim=1)``, this assigns learned scalar weights
    ``alpha_t`` to every time frame so a brief 0.4–1.0 s fall impact is
    amplified over static pre/post-fall frames.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.last_weights: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> out: (B, 2*D)."""
        scores = self.proj(x)                      # (B, T, 1)
        weights = F.softmax(scores, dim=1)         # (B, T, 1)
        self.last_weights = weights.detach().squeeze(-1)
        mean = torch.sum(weights * x, dim=1)       # (B, D)
        var = torch.sum(weights * (x - mean.unsqueeze(1)) ** 2, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))      # (B, D)
        return torch.cat([mean, std], dim=-1)      # (B, 2*D)


class LightweightSpectrogramCNN(nn.Module):
    """Compact 2D-CNN (~35k params) on Room-Invariant STFT Doppler Spectrograms.

    Input shape: ``(B, 3, F=23, T=16)``
    Output shape: ``(B, 2)`` logits (class 0 = Fall, class 1 = Non-Fall).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 20, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1)),  # (B, 20, 11, 16)
            nn.Dropout2d(0.15),

            nn.Conv2d(20, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),  # (B, 40, 5, 8)
            nn.Dropout2d(0.20),

            nn.Conv2d(40, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        # Pool frequency axis -> (B, T=8, 48), then attentive statistics pooling -> (B, 96)
        self.pool = AttentiveStatisticsPooling(48, hidden_dim=32)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(96, 32),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)         # (B, 48, F', T')
        h = h.mean(dim=2)            # (B, 48, T')
        h = h.permute(0, 2, 1)       # (B, T', 48)
        pooled = self.pool(h)        # (B, 96)
        return self.head(pooled)


class PrunedDopplerBiLSTM(nn.Module):
    """Pruned CNN-BiLSTM + Attentive Statistics Pooling (~62k params, 15x smaller
    than legacy 968k CSIFallDetector) operating on STFT Doppler sequences.

    Input shape: ``(B, 3, F=23, T=16)``
    Output shape: ``(B, 2)`` logits (class 0 = Fall, class 1 = Non-Fall).
    """

    def __init__(
        self,
        in_channels: int = 3,
        freq_bins: int = 23,
        hidden: int = 48,
        num_classes: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        in_feat = in_channels * freq_bins
        self.conv = nn.Sequential(
            nn.Conv1d(in_feat, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
        )
        self.lstm = nn.LSTM(
            input_size=48,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pool = AttentiveStatisticsPooling(2 * hidden, hidden_dim=48)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(4 * hidden, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T) -> (B, C*F, T)
        b, c, f, t = x.shape
        seq = x.reshape(b, c * f, t)
        h = self.conv(seq).permute(0, 2, 1)  # (B, T, 48)
        h, _ = self.lstm(h)                  # (B, T, 2*hidden)
        pooled = self.pool(h)                # (B, 4*hidden)
        return self.head(pooled)


class FocalLoss(nn.Module):
    """Binary/multi-class Focal Loss with mild label smoothing (no double weighting)."""

    def __init__(
        self,
        gamma: float = 1.5,
        alpha_fall: float = 0.60,
        label_smoothing: float = 0.04,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha_fall = float(alpha_fall)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        alpha = torch.where(
            targets == 0,
            torch.full_like(ce, self.alpha_fall),
            torch.full_like(ce, 1.0 - self.alpha_fall),
        )
        loss = alpha * ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing validation NLL for calibration."""
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)

    def nll(temp: float) -> float:
        scaled = logits / max(temp, 1e-3)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        log_probs = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))

    res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def calibrated_fall_prob(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Return calibrated P(Fall = class 0) from raw logits ``(N, 2)``."""
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-3)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled) / np.exp(scaled).sum(axis=1, keepdims=True)
    return probs[:, 0]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class ProductionFallModelBundle:
    """Self-contained room-invariant production inference bundle.

    Combines:
      * A calibrated classical-ML model (on the 34 room-invariant Doppler/envelope
        features) AND/OR a calibrated lightweight PyTorch spectrogram network
      * Exact DSP hyperparameters so offline and real-time cannot drift
      * Optimal decision threshold chosen on Real-Only 5-Fold CV
    """

    model_type: Literal["classical", "cnn2d", "bilstm", "hybrid_ensemble"]
    dsp_config: dict[str, Any]
    feature_names: list[str]
    threshold: float = 0.65
    ensemble_weights: tuple[float, float] = (0.5, 0.5)  # (classical_w, nn_w)
    classical_pipeline: Any = None                      # sklearn Pipeline (StandardScaler + clf)
    nn_arch: Optional[str] = None                       # "cnn2d" | "bilstm"
    nn_state_dict: Optional[dict[str, Any]] = None
    nn_spec_mean: Optional[np.ndarray] = None           # (3, 1, 1)
    nn_spec_std: Optional[np.ndarray] = None            # (3, 1, 1)
    nn_temperature: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    _nn_model_cache: Optional[nn.Module] = field(default=None, init=False, repr=False)
    _fast_tree_cache: Any = field(default=None, init=False, repr=False)

    def _ensure_nn(self, device: str = "cpu") -> Optional[nn.Module]:
        if self.nn_state_dict is None or self.nn_arch is None:
            return None
        if self._nn_model_cache is None:
            if self.nn_arch == "cnn2d":
                net: nn.Module = LightweightSpectrogramCNN()
            elif self.nn_arch == "bilstm":
                net = PrunedDopplerBiLSTM()
            else:
                raise ValueError(f"Unknown nn_arch: {self.nn_arch}")
            net.load_state_dict(self.nn_state_dict)
            net.to(device)
            net.eval()
            self._nn_model_cache = net
        return self._nn_model_cache

    def _predict_classical_single(self, feat_vec: np.ndarray) -> float:
        """Bit-identical fast single-sample ExtraTrees/RF inference (~10x faster
        than sklearn's per-call joblib dispatch overhead)."""
        if self._fast_tree_cache is None:
            try:
                steps = getattr(self.classical_pipeline, "steps", None)
                if steps and len(steps) == 2:
                    scaler, est = steps[0][1], steps[1][1]
                    if hasattr(scaler, "mean_") and hasattr(scaler, "scale_") and hasattr(est, "estimators_"):
                        idx_fall = list(est.classes_).index(0)
                        trees = [t.tree_ for t in est.estimators_]
                        self._fast_tree_cache = (
                            np.asarray(scaler.mean_, dtype=np.float64),
                            np.asarray(scaler.scale_, dtype=np.float64),
                            trees,
                            idx_fall,
                        )
                    else:
                        self._fast_tree_cache = False
                else:
                    self._fast_tree_cache = False
            except Exception:
                self._fast_tree_cache = False

        if self._fast_tree_cache:
            mean_, scale_, trees, idx_fall = self._fast_tree_cache
            xs = ((feat_vec.astype(np.float64) - mean_) / scale_).astype(np.float32).reshape(1, -1)
            acc = 0.0
            for tr in trees:
                v = tr.predict(xs)[0]
                s = float(v.sum())
                if s > 0.0:
                    acc += float(v[idx_fall]) / s
            return acc / len(trees)

        probs = self.classical_pipeline.predict_proba(feat_vec.reshape(1, -1))[0]
        classes = list(self.classical_pipeline.classes_)
        return float(probs[classes.index(0)])

    def predict_fall_proba(
        self,
        feat_vec: np.ndarray,
        spec_3d: Optional[np.ndarray] = None,
        device: str = "cpu",
    ) -> dict[str, float]:
        """Compute calibrated fall probability from one window's features/spectrogram."""
        p_cls = 0.0
        p_nn = 0.0

        if self.classical_pipeline is not None:
            p_cls = self._predict_classical_single(feat_vec)

        net = self._ensure_nn(device=device)
        if net is not None and spec_3d is not None:
            s = spec_3d.astype(np.float32)
            if self.nn_spec_mean is not None and self.nn_spec_std is not None:
                s = (s - self.nn_spec_mean) / (self.nn_spec_std + 1e-6)
            x = torch.from_numpy(s).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = net(x).cpu().numpy()
            p_nn = float(calibrated_fall_prob(logits, self.nn_temperature)[0])

        if self.model_type == "classical":
            p_final = p_cls
        elif self.model_type in ("cnn2d", "bilstm"):
            p_final = p_nn
        else:
            w_c, w_n = self.ensemble_weights
            p_final = float(w_c * p_cls + w_n * p_nn)

        return {
            "p_fall": float(np.clip(p_final, 0.0, 1.0)),
            "p_classical": float(p_cls),
            "p_nn": float(p_nn),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cache = self._nn_model_cache
        tree_cache = self._fast_tree_cache
        self._nn_model_cache = None
        self._fast_tree_cache = None
        try:
            with open(path, "wb") as fh:
                pickle.dump(self, fh)
        finally:
            self._nn_model_cache = cache
            self._fast_tree_cache = tree_cache

    @classmethod
    def load(cls, path: Path) -> "ProductionFallModelBundle":
        with open(path, "rb") as fh:
            bundle = pickle.load(fh)  # noqa: S301
        bundle._nn_model_cache = None
        bundle._fast_tree_cache = None
        return bundle
