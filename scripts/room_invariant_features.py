#!/usr/bin/env python3
"""
room_invariant_features.py — Room-Invariant Doppler/STFT & Envelope Feature Engine
===================================================================================

Shared by BOTH offline training/ablation (``model/ablation_benchmark.py``) and
real-time 24/7 home inference (``scripts/realtime_unified_monitor.py``,
``scripts/realtime_detect.py``) to guarantee exact train/inference parity.

Design Guarantees for Cross-Room Generalization
-----------------------------------------------
1. **Exact Multiplicative Gain Invariance**:
   Uses ``20 * log10(max(amp, 1e-3))`` before the causal 0.5–35 Hz SOS bandpass
   filter. Multiplying raw CSI amplitudes by any constant ``c > 0`` (distance,
   antenna gain, Tx power) adds ``20*log10(c)`` which the high-pass removes.
2. **Exact Subcarrier-Permutation Invariance**:
   Every feature and every STFT spectrogram channel is computed via symmetric
   or SVD-singular-value / power-spectrum aggregations across the 114 occupied
   HT-LTF carriers. Permuting subcarrier indices (moving to a completely
   different room multipath layout) produces identical features.
3. **Room-Baseline SNR Normalization**:
   Dynamic energy features are normalized against the room's quiet noise floor
   (``RoomBaseline`` from 10 s empty-room startup calibration + 24/7 slow
   adaptive tracking) rather than hardcoded absolute dB^2 thresholds.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann

sys.path.insert(0, str(Path(__file__).resolve().parent))
from csi_dsp import (
    CausalSOSFilter,
    WAVELENGTH_CH6_M,
    apply_agc_guard_offline,
    design_bandpass_sos,
    hampel_filter,
    resample_uniform,
    select_subcarriers,
    timestamps_to_seconds,
)

# Canonical feature names (34 room-invariant scalar features per window)
FEATURE_NAMES: list[str] = [
    # 1. Baseline-relative SNR energy dynamics (4)
    "log1p_snr_mean",
    "log1p_snr_peak",
    "log1p_cm_snr_peak",
    "log1p_fs_snr_peak",
    # 2. Self-normalized temporal envelope & impulsiveness (10)
    "crest_factor",
    "burst_contrast_p95_p25",
    "active_duty_cycle",
    "pre_to_peak_ratio",
    "post_to_peak_ratio",
    "post_to_pre_ratio",
    "peak_position_frac",
    "envelope_skew",
    "envelope_kurtosis",
    "periodicity_score",
    # 3. Spatial coherence / LoS-shadowing vs multipath (5)
    "cm_energy_frac",
    "cm_peak_frac",
    "svd_rank1_ratio",
    "svd_rank2_ratio",
    "subcarrier_var_cv",
    # 4. Self-normalized spectral shape — total & CM/FS bands (15)
    "band_0p5_2_frac",
    "band_2_5_frac",
    "band_5_10_frac",
    "band_10_20_frac",
    "band_20_35_frac",
    "cm_band_0p5_5_frac",
    "fs_band_5_20_frac",
    "high_to_low_ratio",
    "mid_to_low_ratio",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
    "v50_mps",
    "v95_mps",
    "burst_duration_s",
]

# STFT Spectrogram layout constants (fixed shape for lightweight 2D-CNN / BiLSTM)
DEFAULT_FS = 100.0
DEFAULT_WINDOW_SAMPLES = 200   # 2.0 s @ 100 Hz
DEFAULT_BANDPASS_LOW = 0.5
DEFAULT_BANDPASS_HIGH = 35.0   # Strictly below 60–75 Hz hardware Nyquist!
DEFAULT_BANDPASS_ORDER = 4
STFT_WIN_SAMPLES = 50          # 0.5 s Hann window → 2 Hz native resolution
STFT_HOP_SAMPLES = 10          # 0.1 s step
STFT_NFFT = 64                 # 33 bins (0..50 Hz @ 1.5625 Hz/bin); keep bins 1..23 (1.56..35.9 Hz → 23 bins)
STFT_FREQ_BINS = 23            # bins [1..24) covering ~1.56..35.9 Hz
STFT_TIME_FRAMES = 16          # fixed center-cropped/padded frame count for 2.0 s window


@dataclass
class RoomBaseline:
    """Empty-room quiet baseline statistics used for room-invariant SNR scaling."""

    energy_bg: float = 0.15   # Mean per-subcarrier variance (dB^2) in quiet room
    cm_bg: float = 0.05       # Common-mode variance (dB^2) in quiet room
    fs_bg: float = 0.10       # Frequency-selective variance (dB^2) in quiet room
    calibrated: bool = False
    n_samples: int = 0
    room_name: str = "default"

    def clamped(self) -> "RoomBaseline":
        return RoomBaseline(
            energy_bg=max(float(self.energy_bg), 0.04),
            cm_bg=max(float(self.cm_bg), 0.015),
            fs_bg=max(float(self.fs_bg), 0.025),
            calibrated=self.calibrated,
            n_samples=self.n_samples,
            room_name=self.room_name,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RoomBaseline":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: Path) -> "RoomBaseline":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def decompose_cm_fs(bp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose bandpassed CSI ``(T, F)`` into common-mode ``(T,)`` and
    frequency-selective residual ``(T, F)``. Both are permutation-invariant."""
    cm = bp.mean(axis=1)
    fs_mat = bp - cm[:, None]
    return cm, fs_mat


def compute_frame_energies(
    bp: np.ndarray,
    sub_win: int = 25,
    sub_hop: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute sliding sub-frame total, common-mode, and frequency-selective
    energies (dB^2) across all occupied subcarriers.

    Returns ``(e_total, e_cm, e_fs)``, each of shape ``(n_frames,)``.
    """
    T = bp.shape[0]
    if T < sub_win:
        cm, fs_mat = decompose_cm_fs(bp)
        e_cm = float(np.var(cm))
        e_fs = float(np.mean(np.var(fs_mat, axis=0)))
        return np.array([e_cm + e_fs]), np.array([e_cm]), np.array([e_fs])

    e_tot, e_cm_l, e_fs_l = [], [], []
    for s in range(0, T - sub_win + 1, sub_hop):
        seg = bp[s : s + sub_win]
        cm, fs_mat = decompose_cm_fs(seg)
        v_cm = float(np.var(cm))
        v_fs = float(np.mean(np.var(fs_mat, axis=0)))
        e_cm_l.append(v_cm)
        e_fs_l.append(v_fs)
        e_tot.append(v_cm + v_fs)
    return np.asarray(e_tot), np.asarray(e_cm_l), np.asarray(e_fs_l)


def estimate_recording_baseline(
    bp: np.ndarray,
    sub_win: int = 50,
    sub_hop: int = 10,
    percentile: float = 10.0,
) -> RoomBaseline:
    """Estimate quiet room baseline from the quiescent percentile of a clip."""
    e_tot, e_cm, e_fs = compute_frame_energies(bp, sub_win=sub_win, sub_hop=sub_hop)
    return RoomBaseline(
        energy_bg=float(np.percentile(e_tot, percentile)),
        cm_bg=float(np.percentile(e_cm, percentile)),
        fs_bg=float(np.percentile(e_fs, percentile)),
        calibrated=True,
        n_samples=int(bp.shape[0]),
    ).clamped()


def preprocess_raw_recording_room_invariant(
    t_sec: np.ndarray,
    amp_raw: np.ndarray,
    fs: float = DEFAULT_FS,
    low_hz: float = DEFAULT_BANDPASS_LOW,
    high_hz: float = DEFAULT_BANDPASS_HIGH,
    order: int = DEFAULT_BANDPASS_ORDER,
    hampel_window: int = 5,
    hampel_threshold: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Full room-invariant causal DSP chain for an offline recording.

    Chain: Select 114 HT-LTF carriers → AGCFaultGuard → Uniform 100 Hz resample
    → Exact gain-invariant ``20*log10(max(amp, 1e-3))`` → Hampel → Causal SOS BP.

    Returns ``(t_grid, bp_114, n_agc_glitches)``.
    """
    cols, _ = select_subcarriers(amp_raw)
    sel = amp_raw[:, cols]
    clean, n_glitches = apply_agc_guard_offline(sel)
    t_grid, amp_u = resample_uniform(t_sec, clean, fs)
    log_amp = 20.0 * np.log10(np.maximum(amp_u, 1e-3))
    h = hampel_filter(log_amp, half_window=hampel_window, n_sigmas=hampel_threshold)
    sos = design_bandpass_sos(fs, low_hz, high_hz, order)
    bp = CausalSOSFilter(sos).process(h)
    return t_grid, bp, n_glitches


def extract_window_features(
    bp_win: np.ndarray,
    baseline: RoomBaseline,
    fs: float = DEFAULT_FS,
) -> np.ndarray:
    """Extract the 34 gain-invariant, subcarrier-permutation-invariant features
    from a bandpassed CSI window ``bp_win`` of shape ``(T, F)``."""
    base = baseline.clamped()
    T, F = bp_win.shape
    eps = 1e-9

    # ── 1. Sub-frame envelope decomposition (0.25 s sub-frames, 0.10 s hop) ──
    e_tot, e_cm, e_fs = compute_frame_energies(bp_win, sub_win=min(25, T), sub_hop=10)
    e_mean = float(np.mean(e_tot))
    e_peak = float(np.max(e_tot))
    e_p95 = float(np.percentile(e_tot, 95))
    e_p25 = float(np.percentile(e_tot, 25))
    cm_peak = float(np.max(e_cm))
    fs_peak = float(np.max(e_fs))

    log1p_snr_mean = float(np.log1p(max(e_mean / base.energy_bg, 0.0)))
    log1p_snr_peak = float(np.log1p(max(e_peak / base.energy_bg, 0.0)))
    log1p_cm_snr_peak = float(np.log1p(max(cm_peak / base.cm_bg, 0.0)))
    log1p_fs_snr_peak = float(np.log1p(max(fs_peak / base.fs_bg, 0.0)))

    # ── 2. Self-normalized temporal envelope & periodicity ──────────────────
    crest_factor = float(e_peak / (e_mean + eps))
    burst_contrast = float(np.log1p(e_p95 / (e_p25 + eps)))
    active_duty = float(np.mean(e_tot >= 0.35 * e_peak)) if e_peak > eps else 0.0

    i_pk = int(np.argmax(e_tot))
    peak_pos_frac = float(i_pk / max(len(e_tot) - 1, 1))
    pre_seg = e_tot[:i_pk] if i_pk > 0 else e_tot[:1]
    post_seg = e_tot[i_pk + 1 :] if i_pk + 1 < len(e_tot) else e_tot[-1:]
    pre_mean = float(np.mean(pre_seg))
    post_mean = float(np.mean(post_seg))
    pre_to_peak = float(pre_mean / (e_peak + eps))
    post_to_peak = float(post_mean / (e_peak + eps))
    post_to_pre = float(np.log((post_mean + eps) / (pre_mean + eps)))

    e_centered = e_tot - e_mean
    e_std = float(np.std(e_tot)) + eps
    env_skew = float(np.mean((e_centered / e_std) ** 3))
    env_kurt = float(np.mean((e_centered / e_std) ** 4))

    # Periodicity: max normalized autocorrelation at walking step lags (0.3–1.1 s → lags 3..11)
    periodicity = 0.0
    if len(e_tot) >= 12 and float(np.dot(e_centered, e_centered)) > eps:
        denom = float(np.dot(e_centered, e_centered))
        ac_vals = []
        for lag in range(3, min(12, len(e_tot) - 2)):
            ac = float(np.dot(e_centered[:-lag], e_centered[lag:]) / denom)
            ac_vals.append(ac)
        if ac_vals:
            periodicity = float(max(ac_vals))

    # ── 3. Spatial coherence (exact permutation-invariant via SVD & CM/FS) ──
    cm_full, fs_full = decompose_cm_fs(bp_win)
    var_cm_full = float(np.var(cm_full))
    var_per_sc = np.var(bp_win, axis=0)
    var_fs_full = float(np.mean(np.var(fs_full, axis=0)))
    cm_energy_frac = float(var_cm_full / (var_cm_full + var_fs_full + eps))
    cm_peak_frac = float(cm_peak / (cm_peak + fs_peak + eps))

    # Singular values of centered matrix (invariant to subcarrier permutation)
    bp_zero = bp_win - bp_win.mean(axis=0, keepdims=True)
    svals = np.linalg.svd(bp_zero, compute_uv=False)
    s2 = svals ** 2
    s2_sum = float(np.sum(s2)) + eps
    svd_rank1 = float(s2[0] / s2_sum) if s2.size >= 1 else 0.0
    svd_rank2 = float(np.sum(s2[:2]) / s2_sum) if s2.size >= 2 else svd_rank1
    sc_var_cv = float(np.std(var_per_sc) / (np.mean(var_per_sc) + eps))

    # ── 4. Self-normalized spectral shape & Doppler velocity proxies ────────
    win_hann = hann(T, sym=False)
    spec_all = np.abs(np.fft.rfft(bp_zero * win_hann[:, None], axis=0)) ** 2
    psd_mean = spec_all.mean(axis=1)  # (n_freq,) permutation-invariant
    psd_cm = np.abs(np.fft.rfft((cm_full - cm_full.mean()) * win_hann)) ** 2
    psd_fs = (np.abs(np.fft.rfft((fs_full - fs_full.mean(axis=0, keepdims=True)) * win_hann[:, None], axis=0)) ** 2).mean(axis=1)
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)

    in_band = (freqs >= 0.5) & (freqs <= 35.0)
    f_b = freqs[in_band]
    p_b = psd_mean[in_band]
    p_tot = float(p_b.sum()) + eps
    p_norm = p_b / p_tot

    def _band_frac(psd_vec: np.ndarray, lo: float, hi: float, denom: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(psd_vec[m].sum() / (denom + eps))

    b_0p5_2 = _band_frac(psd_mean, 0.5, 2.0, p_tot)
    b_2_5 = _band_frac(psd_mean, 2.0, 5.0, p_tot)
    b_5_10 = _band_frac(psd_mean, 5.0, 10.0, p_tot)
    b_10_20 = _band_frac(psd_mean, 10.0, 20.0, p_tot)
    b_20_35 = _band_frac(psd_mean, 20.0, 35.01, p_tot)

    p_cm_tot = float(psd_cm[in_band].sum()) + eps
    p_fs_tot = float(psd_fs[in_band].sum()) + eps
    cm_b_0p5_5 = _band_frac(psd_cm, 0.5, 5.0, p_cm_tot)
    fs_b_5_20 = _band_frac(psd_fs, 5.0, 20.0, p_fs_tot)

    low_e = b_0p5_2 + b_2_5 + eps
    high_to_low = float(np.log1p((b_10_20 + b_20_35) / low_e))
    mid_to_low = float(np.log1p(b_5_10 / low_e))

    centroid = float(np.sum(f_b * p_norm))
    bw = float(np.sqrt(np.sum(((f_b - centroid) ** 2) * p_norm)))
    entropy = float(-np.sum(p_norm * np.log(p_norm + 1e-12)) / np.log(max(len(p_norm), 2)))

    cdf = np.cumsum(p_norm)
    f50 = float(f_b[int(np.argmax(cdf >= 0.50))]) if len(f_b) else 0.0
    f95 = float(f_b[int(np.argmax(cdf >= 0.95))]) if len(f_b) else 0.0
    v50 = f50 * WAVELENGTH_CH6_M / 2.0
    v95 = f95 * WAVELENGTH_CH6_M / 2.0

    # Contiguous burst duration >= 50% of peak sub-frame energy
    above = e_tot >= 0.50 * e_peak
    lo_i = i_pk
    while lo_i > 0 and above[lo_i - 1]:
        lo_i -= 1
    hi_i = i_pk
    while hi_i < len(e_tot) - 1 and above[hi_i + 1]:
        hi_i += 1
    burst_dur = float((hi_i - lo_i + 1) * (10.0 / fs))

    feats = np.array(
        [
            log1p_snr_mean,
            log1p_snr_peak,
            log1p_cm_snr_peak,
            log1p_fs_snr_peak,
            crest_factor,
            burst_contrast,
            active_duty,
            pre_to_peak,
            post_to_peak,
            post_to_pre,
            peak_pos_frac,
            env_skew,
            env_kurt,
            periodicity,
            cm_energy_frac,
            cm_peak_frac,
            svd_rank1,
            svd_rank2,
            sc_var_cv,
            b_0p5_2,
            b_2_5,
            b_5_10,
            b_10_20,
            b_20_35,
            cm_b_0p5_5,
            fs_b_5_20,
            high_to_low,
            mid_to_low,
            centroid,
            bw,
            entropy,
            v50,
            v95,
            burst_dur,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def extract_window_spectrogram(
    bp_win: np.ndarray,
    baseline: RoomBaseline,
    fs: float = DEFAULT_FS,
) -> np.ndarray:
    """Compute a 3-channel Room-Invariant STFT Doppler Spectrogram ``(3, 23, 16)``.

    Every channel is exact gain-invariant AND subcarrier-permutation-invariant:
      - Ch 0: Log-SNR STFT of Common-Mode motion (LoS shadowing), normalized by ``cm_bg``
      - Ch 1: Log-SNR STFT of Top-1 Frequency-Selective SVD motion, normalized by ``fs_bg``
      - Ch 2: Self-normalized Subcarrier-Mean PSD (pure time-frequency shape, 0 baseline dependency)
    """
    base = baseline.clamped()
    T, F = bp_win.shape
    eps = 1e-9

    cm, fs_mat = decompose_cm_fs(bp_win)
    # Top-1 frequency-selective temporal component via SVD (power spectrum is sign-invariant!)
    u_fs, s_fs, _ = np.linalg.svd(fs_mat, full_matrices=False)
    fs_pc1 = (u_fs[:, 0] * s_fs[0]) / np.sqrt(max(F, 1)) if s_fs.size > 0 else np.zeros(T)

    win = hann(min(STFT_WIN_SAMPLES, T), sym=False)
    sft = ShortTimeFFT(
        win,
        hop=STFT_HOP_SAMPLES,
        fs=fs,
        mfft=STFT_NFFT,
        fft_mode="onesided",
        scale_to="psd",
    )

    # Trim edge frames cleanly and resize/pad to exact STFT_TIME_FRAMES
    def _fit_frames(mat: np.ndarray) -> np.ndarray:
        # Keep frequency bins [1 .. 1 + STFT_FREQ_BINS) (~1.56..35.9 Hz)
        sub = mat[1 : 1 + STFT_FREQ_BINS, :]
        n_t = sub.shape[1]
        if n_t == STFT_TIME_FRAMES:
            return sub
        if n_t > STFT_TIME_FRAMES:
            start = (n_t - STFT_TIME_FRAMES) // 2
            return sub[:, start : start + STFT_TIME_FRAMES]
        pad_r = STFT_TIME_FRAMES - n_t
        return np.pad(sub, ((0, 0), (0, pad_r)), mode="edge")

    s_cm = _fit_frames(sft.spectrogram(cm))
    s_fs1 = _fit_frames(sft.spectrogram(fs_pc1))

    # Vectorized mean PSD across all 114 subcarriers (exact permutation-invariant, ~100x faster!)
    # sft.spectrogram(bp_win, axis=0) has shape (n_freq, F, n_frames) -> mean over axis=1 -> (n_freq, n_frames)
    s_all = sft.spectrogram(bp_win, axis=0).mean(axis=1)
    s_mean = _fit_frames(s_all)

    # Channel 0: Log-SNR Common-Mode (scale by cm_bg)
    ch0 = np.log1p(np.maximum(s_cm / (base.cm_bg / fs + eps), 0.0))
    # Channel 1: Log-SNR Top-1 Frequency-Selective (scale by fs_bg)
    ch1 = np.log1p(np.maximum(s_fs1 / (base.fs_bg / fs + eps), 0.0))
    # Channel 2: Self-normalized pure time-frequency shape (sum = 1 → log probability)
    s_norm = s_mean / (float(s_mean.sum()) + eps)
    ch2 = np.log1p(s_norm * (STFT_FREQ_BINS * STFT_TIME_FRAMES))

    spec = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    return np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)


# ═════════════════════════════════════════════════════════════════════════════
# Event-Aligned Labeling & Physics-Preserving Augmentation (Real Falls Only)
# ═════════════════════════════════════════════════════════════════════════════

def detect_fall_event_intervals(
    bp: np.ndarray,
    baseline: RoomBaseline,
    fs: float = DEFAULT_FS,
    peak_frac: float = 0.35,
    min_snr: float = 10.0,
) -> dict:
    """Programmatically identify the physical fall-impact region inside a real
    fall recording so quiet pre-fall / post-fall frames are NOT mislabeled as Fall.

    Returns a dict with ``peak_t_s``, ``peak_energy``, ``peak_snr``,
    ``event_mask_frames`` (bool array over 0.25s frames), and ``event_spans_s``.
    """
    base = baseline.clamped()
    e_tot, _, _ = compute_frame_energies(bp, sub_win=50, sub_hop=10)
    times = (np.arange(len(e_tot)) * 10 + 25) / fs
    e_peak = float(np.max(e_tot))
    i_pk = int(np.argmax(e_tot))
    thr = max(peak_frac * e_peak, min_snr * base.energy_bg)
    active = e_tot >= thr

    spans: list[tuple[float, float]] = []
    in_span = False
    s0 = 0.0
    for idx, flag in enumerate(active):
        if flag and not in_span:
            s0 = float(times[idx])
            in_span = True
        elif not flag and in_span:
            spans.append((s0, float(times[idx - 1])))
            in_span = False
    if in_span:
        spans.append((s0, float(times[-1])))

    return {
        "peak_t_s": float(times[i_pk]),
        "peak_energy": e_peak,
        "peak_snr": float(e_peak / base.energy_bg),
        "threshold": thr,
        "times_s": times,
        "energies": e_tot,
        "event_mask": active,
        "event_spans_s": spans,
    }


def extract_event_aligned_windows(
    bp: np.ndarray,
    is_fall_recording: bool,
    baseline: RoomBaseline,
    window_samples: int = DEFAULT_WINDOW_SAMPLES,
    stride_samples: int = 50,
    fs: float = DEFAULT_FS,
) -> tuple[list[np.ndarray], list[int], list[float]]:
    """Segment a bandpassed recording into event-aligned ``(windows, labels, t_centers)``.

    Labels follow repo convention: **0 = Fall**, **1 = Non-Fall**.

    For a real fall recording:
      - Windows whose peak 0.5 s energy >= max(0.35 * clip_peak, 10 * E_bg) → **0 (Fall)**
      - Clearly quiet windows whose peak 0.5 s energy < 3.0 * E_bg → **1 (Non-Fall)**
      - Ambiguous transition shoulders → skipped (clean label boundaries!)
    For any ADL recording (walking / sitting / lying / empty):
      - All windows → **1 (Non-Fall)**
    """
    base = baseline.clamped()
    T = bp.shape[0]
    windows: list[np.ndarray] = []
    labels: list[int] = []
    t_centers: list[float] = []

    if T < window_samples:
        return windows, labels, t_centers

    if is_fall_recording:
        ev = detect_fall_event_intervals(bp, base, fs=fs)
        clip_peak = ev["peak_energy"]
        fall_thr = max(0.35 * clip_peak, 10.0 * base.energy_bg)
        quiet_thr = 3.0 * base.energy_bg

        # Dense stride (25 samples = 0.25 s) around fall recordings so brief
        # physical impacts are captured cleanly across multiple natural alignments
        step = min(stride_samples, 25)
        for s in range(0, T - window_samples + 1, step):
            w = bp[s : s + window_samples]
            sub_e, _, _ = compute_frame_energies(w, sub_win=50, sub_hop=10)
            w_peak = float(np.max(sub_e))
            t_c = (s + window_samples / 2.0) / fs
            if w_peak >= fall_thr:
                windows.append(w)
                labels.append(0)  # Fall
                t_centers.append(t_c)
            elif w_peak < quiet_thr:
                windows.append(w)
                labels.append(1)  # Quiet pre/post-fall = Non-Fall
                t_centers.append(t_c)
    else:
        for s in range(0, T - window_samples + 1, stride_samples):
            windows.append(bp[s : s + window_samples])
            labels.append(1)
            t_centers.append((s + window_samples / 2.0) / fs)

    return windows, labels, t_centers


def augment_fall_window_physics(
    bp_win: np.ndarray,
    baseline: RoomBaseline,
    rng: np.random.Generator,
) -> tuple[np.ndarray, RoomBaseline]:
    """Physics-preserving augmentation for real CSI windows (training folds ONLY).

    Simulates moving to a different room / subject speed / antenna SNR without
    creating fake circular-roll seams or synthetic sine waves:
      1. Speed time-warping (0.85x .. 1.15x) via linear interpolation
      2. Random subcarrier permutation + 10–25% carrier dropout/attenuation
      3. SNR / amplitude scaling (0.55x .. 1.8x) with consistent baseline scaling
      4. Realistic thermal-floor noise injection calibrated to room baseline
      5. Mild baseline estimation jitter (0.65x .. 1.5x) for calibration robustness
    """
    T, F = bp_win.shape
    w = bp_win.copy()

    # 1. Vectorized speed time-warp (0.85x..1.15x) keeping window length T
    if rng.random() < 0.7:
        rate = float(rng.uniform(0.85, 1.15))
        idx_f = np.clip((np.linspace(0.0, 1.0, T) - 0.5) * rate + 0.5, 0.0, 1.0) * (T - 1)
        lo = np.floor(idx_f).astype(np.int64)
        hi = np.minimum(lo + 1, T - 1)
        alpha = (idx_f - lo)[:, None]
        w = (1.0 - alpha) * w[lo] + alpha * w[hi]

    # 2. Random subcarrier permutation & multipath fade simulation
    perm = rng.permutation(F)
    w = w[:, perm]
    if rng.random() < 0.6:
        drop_mask = rng.random(F) < rng.uniform(0.05, 0.20)
        w[:, drop_mask] *= rng.uniform(0.1, 0.4)

    # 3. Realistic scale perturbation (signal + baseline scaled together + mild mismatch)
    sig_scale = float(rng.uniform(0.60, 1.65))
    w = w * sig_scale
    base = baseline.clamped()
    base_jitter = float(rng.uniform(0.70, 1.45))
    scale2 = (sig_scale ** 2) * base_jitter
    aug_base = RoomBaseline(
        energy_bg=base.energy_bg * scale2,
        cm_bg=base.cm_bg * scale2,
        fs_bg=base.fs_bg * scale2,
        calibrated=True,
    ).clamped()

    # 4. Additive thermal noise scaled to baseline std
    if rng.random() < 0.6:
        noise_std = np.sqrt(aug_base.energy_bg) * float(rng.uniform(0.15, 0.45))
        w = w + rng.normal(0.0, noise_std, size=w.shape)

    return w, aug_base
