#!/usr/bin/env python3
"""
realtime_detect.py — 24/7 Headless CSI Fall Detection Runtime Engine
=====================================================================

Production-ready headless fall detector for continuous home monitoring on a PC
or edge Linux/Windows host.

Supports two modes:
  1. **Production Mode (Default)**:
     - Auto-detects BOTH compact Binary CSI frames (244 B, >350 Hz) and Legacy
       ASCII ``CSI_DATA`` lines with automatic 24/7 USB-UART reconnect.
     - Exact train/inference causal DSP parity:
       114 HT-LTF carriers → ``AGCFaultGuard`` (with hardware ``agc_gain`` hook)
       → ``StreamingResampler`` (100 Hz) → Gain-invariant ``20*log10(max(a,1e-3))``
       → ``StreamingHampel`` → ``CausalSOSFilter`` (0.5–35 Hz).
     - Room-invariant Doppler/STFT + Temporal-Envelope Hybrid Model
       (``model/saved/production_fall_model.pkl``).
     - ``RoomCalibrator`` (10 s startup empty-room calibration + 24/7 rolling
       adaptive baseline) + 3-Stage ``FallStateMachine`` (2.5 s post-fall
       stillness verification suppressing walking FPs + 15 s Long-Lie escalation).
     - ``NotificationManager`` (Telegram Bot with inline Acknowledge/False Alarm
       buttons + offline Local Buzzer fallback).
  2. **Legacy Mode (``--legacy``)**:
     - Runs the original PCA + 968k ``CSIFallDetector`` pipeline with critical
       bugs fixed (no dropped resampler rows, full checkpoint kwargs restored).

Usage:
    python scripts/realtime_detect.py --port COM3
    python scripts/realtime_detect.py --replay data/raw/fall_forward/sample_20260909_200400.csv --skip-cal
    python scripts/realtime_detect.py --mock --skip-cal
"""

from __future__ import annotations

import argparse
import collections
import logging
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Generator, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(_PROJECT_ROOT / "model"))

from cnn_lstm import CSIFallDetector
from csi_dsp import (
    AGCFaultGuard,
    CausalSOSFilter,
    HT40_OCCUPIED_ENTRIES,
    HT40_TOTAL_ENTRIES,
    StreamingHampel,  # re-exported for backward compatibility (e.g. realtime_activity_demo.py)
    StreamingResampler,
    design_bandpass_sos,
    select_subcarriers,
    timestamps_to_seconds,
)
from fall_state_machine import FallStateMachine, RoomCalibrator, StateEvent, SystemState
from dual_link import DualLinkProductionDetector, LinkWorker
from notifier import AlertPayload, NotificationManager
from parse_csi import CSIDataReader, extract_amplitude_phase
from room_invariant_features import (
    DEFAULT_BANDPASS_HIGH,
    DEFAULT_BANDPASS_LOW,
    DEFAULT_BANDPASS_ORDER,
    DEFAULT_FS,
    DEFAULT_WINDOW_SAMPLES,
    RoomBaseline,
    compute_frame_energies,
    extract_window_features,
    extract_window_spectrogram,
)
from room_invariant_models import ProductionFallModelBundle

logger = logging.getLogger("CSI_FALL_DETECTOR")

_LOW_RATE_WARN_HZ = 30.0


def load_config(config_path: Path) -> dict[str, Any]:
    """Load config.yaml with fallback defaults."""
    if not config_path.exists():
        logger.warning("Config file not found at %s; using internal defaults", config_path)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ═════════════════════════════════════════════════════════════════════════════
# Production Room-Invariant Detector (Default)
# ═════════════════════════════════════════════════════════════════════════════

class ProductionRealtimeFallDetector:
    """Room-invariant 24/7 streaming fall detector with calibration, 3-stage
    Long-Lie state machine, and async Telegram + local buzzer alerts."""

    def __init__(
        self,
        bundle_path: Path,
        config: dict[str, Any],
        threshold: Optional[float] = None,
        stride: int = 25,
        calibration_seconds: Optional[float] = None,
        beep_enabled: bool = True,
        enable_notifications: bool = True,
        initial_baseline: Optional[RoomBaseline] = None,
    ) -> None:
        self.config = config
        self.stride = int(stride)
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Production model bundle not found: {bundle_path}\n"
                f"Run 'python model/ablation_benchmark.py' first."
            )
        self.bundle = ProductionFallModelBundle.load(bundle_path)
        dsp = self.bundle.dsp_config
        self.fs = float(dsp.get("sample_rate", DEFAULT_FS))
        self.bp_low = float(dsp.get("bandpass_low_hz", DEFAULT_BANDPASS_LOW))
        self.bp_high = float(dsp.get("bandpass_high_hz", DEFAULT_BANDPASS_HIGH))
        self.bp_order = int(dsp.get("bandpass_order", DEFAULT_BANDPASS_ORDER))
        self.hampel_window = int(dsp.get("hampel_window", 5))
        self.hampel_threshold = float(dsp.get("hampel_threshold", 3.0))
        self.window_samples = int(dsp.get("window_samples", DEFAULT_WINDOW_SAMPLES))

        prod_cfg = config.get("production", {})
        cal_cfg = prod_cfg.get("calibration", {})
        sm_cfg = prod_cfg.get("state_machine", {})

        eff_threshold = float(threshold) if threshold is not None else max(float(self.bundle.threshold), 0.60)
        eff_cal_sec = (
            float(calibration_seconds)
            if calibration_seconds is not None
            else float(cal_cfg.get("startup_seconds", 10.0))
        )
        profile_path = _PROJECT_ROOT / prod_cfg.get("room_profile_path", "logs/room_profile.json")
        audit_path = _PROJECT_ROOT / prod_cfg.get("audit_log_path", "logs/fall_events.jsonl")

        self.calibrator = RoomCalibrator(
            calibration_seconds=eff_cal_sec,
            ema_alpha=float(cal_cfg.get("adaptive_ema_alpha", 0.015)),
            profile_path=profile_path,
            initial_baseline=initial_baseline,
        )

        self.notifier: Optional[NotificationManager] = None
        self.telegram = None
        if enable_notifications:
            self.notifier, self.telegram = NotificationManager.from_config(
                config,
                beep_enabled=beep_enabled,
                on_telegram_callback=self._handle_remote_action,
            )

        self.state_machine = FallStateMachine(
            calibrator=self.calibrator,
            fall_threshold=eff_threshold,
            impact_snr_min=float(sm_cfg.get("impact_snr_min", 14.0)),
            active_snr_thresh=float(sm_cfg.get("active_snr_thresh", 2.6)),
            verify_seconds=float(sm_cfg.get("verify_seconds", 2.5)),
            settle_margin_seconds=float(sm_cfg.get("settle_margin_seconds", 0.6)),
            stillness_snr_max=float(sm_cfg.get("stillness_snr_max", 4.8)),
            stillness_decay_ratio=float(sm_cfg.get("stillness_decay_ratio", 0.28)),
            escalation_seconds=float(sm_cfg.get("escalation_seconds", 15.0)),
            cooldown_seconds=float(sm_cfg.get("cooldown_seconds", 8.0)),
            audit_log_path=audit_path,
            on_event=self._handle_state_event,
        )

        # Streaming causal DSP chain (exact parity with room_invariant_features.py)
        self.guard = AGCFaultGuard(log_mag_thresh=0.69, uniformity_tol=0.35, hold_limit=3)
        self.resampler = StreamingResampler(self.fs)
        self.hampel = StreamingHampel(self.hampel_window, self.hampel_threshold)
        self.sos_filter = CausalSOSFilter(
            design_bandpass_sos(self.fs, self.bp_low, self.bp_high, self.bp_order)
        )

        self._subcarrier_cols: Optional[np.ndarray] = None
        self._last_good_sel: Optional[np.ndarray] = None
        self._startup_pkts: list[tuple[float, np.ndarray, Optional[int]]] = []
        self._startup_done = False
        self.filt_buf: collections.deque[np.ndarray] = collections.deque(maxlen=self.window_samples)
        self.filt_count = 0
        self.packet_counter = 0
        self._stream_time_s = 0.0
        self.last_events: list[StateEvent] = []

    def _handle_remote_action(self, action: str) -> None:
        is_fp = action == "false_alarm"
        self.state_machine.acknowledge_or_cancel(
            self._stream_time_s, is_false_alarm=is_fp, source="telegram"
        )
        logger.info("Remote Telegram caregiver action applied: %s", action)

    def _handle_state_event(self, ev: StateEvent) -> None:
        if ev.event_type == "FALL_CONFIRMED":
            print("\n" + "!" * 78)
            print(
                f"  [ALARM - {ev.wall_time}] *** FALL CONFIRMED! *** "
                f"Impact Conf={ev.p_fall * 100:.1f}% | Impact SNR={ev.snr:.1f}x | "
                f"Post-fall SNR={ev.details.get('tail_med_snr', 0):.1f}x"
            )
            print("!" * 78 + "\n")
            if self.notifier is not None:
                self.notifier.notify(
                    AlertPayload(
                        level="CONFIRMED",
                        title="FALL DETECTED (Confirmed)",
                        message="Impact followed by post-fall immobility detected. Please check on resident.",
                        p_fall=ev.p_fall,
                        snr=ev.snr,
                        energy_db2=ev.energy_db2,
                        wall_time=ev.wall_time,
                    )
                )
        elif ev.event_type == "FALL_ESCALATED":
            print("\n" + "#" * 78)
            print(
                f"  [URGENT ESCALATION - {ev.wall_time}] Resident still immobile "
                f"after {ev.details.get('immobile_seconds', 15)}s without acknowledgment!"
            )
            print("#" * 78 + "\n")
            if self.notifier is not None:
                self.notifier.notify(
                    AlertPayload(
                        level="ESCALATED",
                        title="URGENT: LONG-LIE ESCALATION",
                        message=f"No movement or acknowledgment for {ev.details.get('immobile_seconds', 15)}s after confirmed fall!",
                        p_fall=ev.p_fall,
                        snr=ev.snr,
                        energy_db2=ev.energy_db2,
                        wall_time=ev.wall_time,
                    )
                )

    def _ingest_clean(self, t: float, sel: np.ndarray, agc_gain: Optional[int]) -> Optional[dict[str, Any]]:
        is_ok, _ = self.guard.check(sel, agc_gain=agc_gain)
        if not is_ok and self._last_good_sel is not None:
            sel = self._last_good_sel.copy()
        else:
            self._last_good_sel = sel.copy()

        latest_output: Optional[dict[str, Any]] = None
        for row in self.resampler.push(t, sel):
            row_log = 20.0 * np.log10(np.maximum(row, 1e-3))
            h = self.hampel.process(row_log)
            if h is None:
                continue
            filt = self.sos_filter.process(h[None, :])[0]
            self.filt_buf.append(filt)
            self.filt_count += 1
            self._stream_time_s = self.filt_count / self.fs

            # Advance calibration / state machine every `stride` grid samples (0.25 s)
            if len(self.filt_buf) >= 50 and self.filt_count % self.stride == 0:
                buf_arr = np.asarray(self.filt_buf, dtype=np.float64)
                recent_50 = buf_arr[-50:]

                p_fall: Optional[float] = None
                win_pk_snr: Optional[float] = None
                if self.calibrator.is_calibrated and len(buf_arr) >= self.window_samples:
                    feat = extract_window_features(buf_arr, self.calibrator.baseline, fs=self.fs)
                    spec = extract_window_spectrogram(buf_arr, self.calibrator.baseline, fs=self.fs)
                    pred = self.bundle.predict_fall_proba(feat, spec)
                    p_fall = pred["p_fall"]
                    sub_e, _, _ = compute_frame_energies(buf_arr, sub_win=50, sub_hop=10)
                    win_pk_snr = float(np.max(sub_e) / self.calibrator.baseline.clamped().energy_bg)

                evs = self.state_machine.step(
                    self._stream_time_s,
                    recent_50,
                    p_fall=p_fall,
                    window_peak_snr=win_pk_snr,
                )
                self.last_events = evs
                latest_output = {
                    "t_s": self._stream_time_s,
                    "p_fall": self.state_machine.last_p_fall,
                    "snr": self.state_machine.last_snr,
                    "energy_db2": self.state_machine.last_energy_db2,
                    "baseline_db2": self.calibrator.baseline.energy_bg,
                    "state": self.state_machine.state.value,
                    "cal_progress": self.calibrator.progress(self._stream_time_s),
                    "verify_progress": self.state_machine.verify_progress(self._stream_time_s),
                    "events": evs,
                }
        return latest_output

    def process_packet(
        self,
        t: float,
        raw_amp: np.ndarray,
        agc_gain: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Process one packet ``(t_seconds, raw_amp)`` without dropping ANY resampled row."""
        self.packet_counter += 1
        arr = np.asarray(raw_amp, dtype=np.float64)
        if arr.size not in (HT40_TOTAL_ENTRIES, HT40_OCCUPIED_ENTRIES):
            if self._subcarrier_cols is None:
                self._subcarrier_cols, _ = select_subcarriers(arr[None, :])
            elif arr.size <= int(self._subcarrier_cols.max()):
                return None
        elif self._subcarrier_cols is None or arr.size != (
            HT40_TOTAL_ENTRIES if len(self._subcarrier_cols) == 114 and self._subcarrier_cols.max() >= 114 else HT40_OCCUPIED_ENTRIES
        ):
            self._subcarrier_cols, _ = select_subcarriers(arr[None, :])

        sel = arr[self._subcarrier_cols]

        # 5-packet startup median anchor prevents a corrupt packet-0 AGC glitch
        # from seeding CausalSOSFilter with a fake initial step!
        if not self._startup_done:
            self._startup_pkts.append((t, sel, agc_gain))
            if len(self._startup_pkts) < 5:
                return None
            self._startup_done = True
            med0 = np.median([p[1] for p in self._startup_pkts], axis=0)
            self._last_good_sel = med0.copy()
            self.guard.check(med0, agc_gain=self._startup_pkts[0][2])
            out_last = None
            for pt, psel, pagc in self._startup_pkts:
                out_last = self._ingest_clean(pt, psel, pagc) or out_last
            self._startup_pkts.clear()
            return out_last

        return self._ingest_clean(t, sel, agc_gain)

    def close(self) -> None:
        if self.telegram is not None:
            self.telegram.stop_callback_polling()
        if self.notifier is not None:
            self.notifier.stop()


# ═════════════════════════════════════════════════════════════════════════════
# Legacy Detector (Bug-Fixed Backward Compatibility)
# ═════════════════════════════════════════════════════════════════════════════

class RealtimeFallDetector:
    """Legacy PCA + 968k CNN-BiLSTM streaming detector (with resampler and
    checkpoint-loading bugs fixed)."""

    def __init__(
        self,
        model_path: Path,
        pipeline_state_path: Path,
        config: dict,
        threshold: float = 0.80,
        consecutive_required: int = 2,
        stride: int = 25,
        cooldown_seconds: float = 5.0,
        beep_enabled: bool = True,
    ) -> None:
        self.config = config
        self.threshold = threshold
        self.consecutive_required = consecutive_required
        self.stride = stride
        self.cooldown_seconds = cooldown_seconds
        self.notifier, _ = NotificationManager.from_config(config, beep_enabled=beep_enabled)

        if not pipeline_state_path.exists():
            raise FileNotFoundError(
                f"Preprocessing pipeline state not found: {pipeline_state_path}"
            )
        with open(pipeline_state_path, "rb") as f:
            st = pickle.load(f)

        self.pca_model = st["pca_model"]
        self.scaler = st["scaler"]
        self.subcarrier_cols = st.get("subcarrier_cols")
        self.n_raw_subcarriers = st.get("n_raw_subcarriers", HT40_TOTAL_ENTRIES)
        self.log_amplitude = bool(st.get("log_amplitude", True))
        self.hampel_window = int(st.get("hampel_window", 5))
        self.hampel_threshold = float(st.get("hampel_threshold", 3.0))
        bp = st.get("bandpass", (0.5, 40.0, 4))
        self.bandpass_low, self.bandpass_high, self.bandpass_order = (
            float(bp[0]), float(bp[1]), int(bp[2]),
        )
        self.fs = float(st.get("sample_rate", 100.0))
        self.window_size = int(st.get("window_size", 100))

        self.sos_filter = CausalSOSFilter(
            design_bandpass_sos(
                self.fs, self.bandpass_low, self.bandpass_high, self.bandpass_order
            )
        )
        self.resampler = StreamingResampler(self.fs)
        self.hampel = StreamingHampel(self.hampel_window, self.hampel_threshold)
        self.guard = AGCFaultGuard(log_mag_thresh=0.69, uniformity_tol=0.35, hold_limit=3)
        self._last_good_sel = None
        self.filt_buf: collections.deque[np.ndarray] = collections.deque(maxlen=self.window_size)
        self.filt_count = 0

        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(str(model_path), map_location=self.device, weights_only=False)
        m_cfg = checkpoint.get("model_config", {})
        input_features = m_cfg.get("input_features", self.pca_model.n_components_)

        self.model = CSIFallDetector(
            input_features=input_features,
            num_classes=m_cfg.get("num_classes", 2),
            lstm_hidden=m_cfg.get("lstm_hidden", 128),
            lstm_layers=m_cfg.get("lstm_layers", 2),
            lstm_dropout=m_cfg.get("lstm_dropout", 0.3),
            attention_heads=m_cfg.get("attention_heads", 4),
            attention_dropout=m_cfg.get("attention_dropout", 0.1),
            cnn_dropout=m_cfg.get("cnn_dropout", 0.2),
            cnn_filters=m_cfg.get("cnn_filters", [64, 128]),
            kernel_size=m_cfg.get("kernel_size", 3),
            fc_hidden=m_cfg.get("fc_hidden", 64),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.packet_counter = 0
        self.consecutive_fall_count = 0
        self.last_alert_time = 0.0

    def trigger_alarm(self, p_fall: float) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        print("\n" + "!" * 78)
        print(f"  [ALARM - {timestamp}] *** FALL DETECTED! *** Confidence: {p_fall * 100:.1f}%")
        print("!" * 78 + "\n")
        self.notifier.notify(
            AlertPayload(
                level="CONFIRMED",
                title="FALL DETECTED (Legacy Mode)",
                message="Fall confidence crossed legacy threshold.",
                p_fall=p_fall,
                wall_time=timestamp,
            )
        )

    def process_packet(
        self,
        t: float,
        raw_amp: np.ndarray,
        agc_gain: Optional[int] = None,
    ) -> Optional[tuple[float, float, str]]:
        """Process one packet WITHOUT prematurely returning inside the resampler loop."""
        self.packet_counter += 1
        arr = np.asarray(raw_amp, dtype=np.float64)
        if arr.size == HT40_OCCUPIED_ENTRIES:
            sel = arr
        elif arr.size == self.n_raw_subcarriers and self.subcarrier_cols is not None:
            sel = arr[self.subcarrier_cols]
        else:
            return None

        is_ok, _ = self.guard.check(sel, agc_gain=agc_gain)
        if not is_ok and self._last_good_sel is not None:
            sel = self._last_good_sel.copy()
        else:
            self._last_good_sel = sel.copy()

        latest_result: Optional[tuple[float, float, str]] = None
        for row in self.resampler.push(t, sel):
            if self.log_amplitude:
                row = 20.0 * np.log10(row + 1.0)
            h = self.hampel.process(row)
            if h is None:
                continue
            filt = self.sos_filter.process(h[None, :])[0]
            self.filt_buf.append(filt)
            self.filt_count += 1

            if len(self.filt_buf) >= self.window_size and self.filt_count % self.stride == 0:
                res = self._infer_window()
                if res is not None:
                    latest_result = res
        return latest_result

    def _infer_window(self) -> Optional[tuple[float, float, str]]:
        window = np.asarray(self.filt_buf, dtype=np.float64)
        reduced = self.pca_model.transform(window)
        normed = self.scaler.transform(reduced)
        tensor_in = torch.tensor(normed, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        p_fall = float(probs[0])
        p_daily = float(probs[1])
        now = time.monotonic()
        status = "NORMAL"

        if p_fall >= self.threshold:
            self.consecutive_fall_count += 1
            if self.consecutive_fall_count >= self.consecutive_required:
                status = "FALL_DETECTED"
                if now - self.last_alert_time > self.cooldown_seconds:
                    self.trigger_alarm(p_fall)
                    self.last_alert_time = now
            else:
                status = "VERIFYING"
        else:
            self.consecutive_fall_count = 0

        return p_fall, p_daily, status

    def close(self) -> None:
        self.notifier.stop()


# ═════════════════════════════════════════════════════════════════════════════
# Stream sources — yield (t_seconds, amplitude, agc_gain_or_None)
# ═════════════════════════════════════════════════════════════════════════════

def stream_from_serial(
    port: str,
    baud_rate: int,
    protocol: str = "auto",
    auto_reconnect: bool = True,
    monitor_seconds: float = 10.0,
) -> Generator[tuple[float, np.ndarray, Optional[int]], None, None]:
    """Yield ``(t_sec, amp, agc_gain)`` from ESP32-S3 (Binary or ASCII auto-detect)."""
    logger.info("Connecting to ESP32-S3 on %s @ %d baud (protocol=%s)...", port, baud_rate, protocol)
    with CSIDataReader(
        port=port,
        baud_rate=baud_rate,
        protocol=protocol,  # type: ignore[arg-type]
        auto_reconnect=auto_reconnect,
    ) as reader:
        logger.info("Connected! Streaming live CSI packets...")
        t = 0.0
        prev_raw = None
        n_pkts = 0
        t_mon = time.monotonic()

        while True:
            try:
                pkt = reader.read_one()
            except Exception:
                logger.exception("Serial read failed — stopping cleanly")
                return
            if pkt is None:
                continue
            raw = pkt.get("local_timestamp")
            if isinstance(raw, int):
                if prev_raw is None:
                    prev_raw = raw
                else:
                    d = raw - prev_raw
                    if d < 0:
                        d += 2 ** 32
                    if 0 < d < 2 ** 31:
                        t += d / 1e6
                        prev_raw = raw
            else:
                t += 1.0 / 100.0

            amp, _ = extract_amplitude_phase(pkt.get("raw_data", []), is_binary=pkt.get("is_binary"))
            if amp.size not in (HT40_TOTAL_ENTRIES, HT40_OCCUPIED_ENTRIES):
                continue
            yield t, amp, pkt.get("agc_gain")

            n_pkts += 1
            if time.monotonic() - t_mon >= monitor_seconds:
                rate = n_pkts / (time.monotonic() - t_mon)
                if rate < _LOW_RATE_WARN_HZ:
                    logger.warning(
                        "Low packet rate: %.1f pkt/s (nominal 100). Fidelity above %.1f Hz is lost.",
                        rate, rate / 2,
                    )
                n_pkts = 0
                t_mon = time.monotonic()


def stream_from_csv(
    csv_path: Path,
    loop: bool = False,
    realtime_pacing: bool = False,
) -> Generator[tuple[float, np.ndarray, Optional[int]], None, None]:
    """Replay a recorded CSV using its true hardware timestamps."""
    import pandas as pd

    logger.info("Replaying CSI recording from %s...", csv_path)
    df = pd.read_csv(csv_path)
    amp_cols = [c for c in df.columns if c.startswith("amplitude_")]
    if not amp_cols:
        raise ValueError(f"No amplitude columns found in {csv_path}")
    amps = df[amp_cols].values.astype(np.float64)
    if "timestamp" in df.columns:
        t_sec = timestamps_to_seconds(df["timestamp"].values.astype(np.float64))
    else:
        t_sec = np.arange(len(amps)) / 100.0

    offset = 0.0
    while True:
        prev_t = 0.0
        for t, row in zip(t_sec, amps):
            if realtime_pacing and t > prev_t:
                time.sleep(min(float(t - prev_t), 0.1))
            prev_t = float(t)
            yield float(offset + t), row, None
        if not loop:
            break
        offset += float(t_sec[-1]) + 0.02


def stream_mock(
    n_subcarriers: int = HT40_OCCUPIED_ENTRIES,
    target_hz: float = 100.0,
) -> Generator[tuple[float, np.ndarray, Optional[int]], None, None]:
    """Synthetic CSI stream simulating quiet → walking → fall + stillness."""
    logger.info("Starting mock CSI stream (%d subcarriers, %.0f Hz)...", n_subcarriers, target_hz)
    delay = 1.0 / target_hz
    rng = np.random.default_rng(7)
    t = 0
    while True:
        cycle = t % 1500
        if cycle < 300:
            # Quiet room
            amp = 32.0 + rng.normal(0, 0.35, n_subcarriers)
        elif cycle < 650:
            # Continuous walking (frequency-selective)
            phase_sc = np.linspace(0, 6 * np.pi, n_subcarriers)
            amp = 32.0 + 4.5 * np.sin(0.15 * t + phase_sc) + rng.normal(0, 0.8, n_subcarriers)
        elif cycle < 750:
            # Sudden fall (strong LoS common-mode shift + burst)
            amp = 32.0 - 16.0 * np.sin(np.pi * (cycle - 650) / 100.0) + rng.normal(0, 2.5, n_subcarriers)
        else:
            # Post-fall stillness on floor (Long Lie!)
            amp = 38.0 + rng.normal(0, 0.30, n_subcarriers)
        yield t / target_hz, np.clip(amp, 1.0, 200.0), None
        t += 1
        time.sleep(delay)


def render_meter(p_fall: float, bar_width: int = 20) -> str:
    filled = int(round(np.clip(p_fall, 0.0, 1.0) * bar_width))
    bar = "=" * filled + "-" * (bar_width - filled)
    return f"[{bar}] {p_fall * 100:5.1f}%"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Real-time CSI Fall Detection Engine (Production Room-Invariant + Legacy)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=_PROJECT_ROOT / "config.yaml")
    parser.add_argument("--port", type=str, default=None, help="Receiver COM port (Rx1)")
    parser.add_argument("--port2", type=str, default=None, help="Optional 2nd Receiver COM port (Rx2) for Dual-Link 90-deg fusion")
    parser.add_argument("--dual", action="store_true", help="Enable Dual-Link mode using ports from config_dual.yaml")
    parser.add_argument("--baud", type=int, default=None, help="Baud rate")
    parser.add_argument("--protocol", choices=["auto", "ascii", "binary"], default=None)
    parser.add_argument("--bundle", type=Path, default=None, help="Production model bundle (.pkl)")
    parser.add_argument("--model", type=Path, default=_PROJECT_ROOT / "model" / "saved" / "best_model.pth")
    parser.add_argument("--pipeline", type=Path, default=_PROJECT_ROOT / "data" / "processed" / "pipeline_state.pkl")
    parser.add_argument("--legacy", action="store_true", help="Use legacy PCA + 968k BiLSTM pipeline")
    parser.add_argument("--replay", type=Path, default=None, help="Replay an existing CSV file")
    parser.add_argument("--loop", action="store_true", help="Loop CSV replay continuously")
    parser.add_argument("--mock", action="store_true", help="Run synthetic mock CSI stream")
    parser.add_argument("--threshold", type=float, default=None, help="Override fall probability threshold")
    parser.add_argument("--stride", type=int, default=None, help="Inference stride in grid samples")
    parser.add_argument("--cal-seconds", type=float, default=None, help="Startup empty-room calibration seconds")
    parser.add_argument("--skip-cal", action="store_true", help="Skip 10 s startup calibration (use saved/default baseline)")
    parser.add_argument("--no-beep", action="store_true", help="Disable local buzzer")
    parser.add_argument("--no-notify", action="store_true", help="Disable remote notifications (Telegram/Webhook)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    port = args.port or cfg.get("hardware", {}).get("receiver", {}).get("port", "COM3")
    port2 = args.port2
    if args.dual and port2 is None:
        dual_cfg = load_config(_PROJECT_ROOT / "config_dual.yaml")
        dual_ports = dual_cfg.get("dual", {}).get("ports", [])
        if len(dual_ports) >= 2:
            if args.port is None:
                port = dual_ports[0]
            port2 = dual_ports[1]
    baud = args.baud or cfg.get("hardware", {}).get("baud_rate", 921600)
    rt_cfg = cfg.get("realtime", {})
    prod_cfg = cfg.get("production", {})
    stride = args.stride if args.stride is not None else rt_cfg.get("stride", 25)
    protocol = args.protocol or prod_cfg.get("serial_protocol", "auto")
    auto_reconnect = bool(prod_cfg.get("auto_reconnect", True))
    beep_enabled = not args.no_beep and rt_cfg.get("beep_enabled", True)

    bundle_path = args.bundle or (_PROJECT_ROOT / prod_cfg.get("model_bundle", "model/saved/production_fall_model.pkl"))
    use_production = (not args.legacy) and bundle_path.exists()

    if use_production and port2 and not args.replay and not args.mock:
        cal_sec = 0.0 if args.skip_cal else args.cal_seconds
        dual_det = DualLinkProductionDetector(
            bundle_path=bundle_path,
            config=cfg,
            threshold=args.threshold,
            stride=stride,
            calibration_seconds=cal_sec,
            beep_enabled=beep_enabled,
            enable_notifications=not args.no_notify,
        )
        print("=" * 78)
        print("  ESP32-S3 CSI Fall Detection — DUAL-LINK 90° PRODUCTION ENGINE")
        print("=" * 78)
        print(f"  Receivers        : Rx1={port} | Rx2={port2} @ {baud} baud ({protocol})")
        print(f"  Model Bundle     : {bundle_path.name} ({dual_det.bundle.model_type})")
        print(f"  Fall Threshold   : {dual_det.state_machine.fall_threshold * 100:.1f}%")
        print(f"  Post-Fall Verify : {dual_det.state_machine.verify_seconds:.1f}s stillness | {dual_det.state_machine.escalation_seconds:.0f}s escalation")
        print(f"  Telegram Alerts  : {'ACTIVE' if (dual_det.telegram and dual_det.telegram.configured) else 'NOT CONFIGURED'}")
        print("=" * 78)

        w1 = LinkWorker("rx1", port, baud=baud, protocol=protocol, auto_reconnect=auto_reconnect)
        w2 = LinkWorker("rx2", port2, baud=baud, protocol=protocol, auto_reconnect=auto_reconnect)
        w1.start()
        w2.start()
        print("\n[READY] Monitoring Dual-Link CSI streams... (Press Ctrl+C to stop)\n")
        try:
            while True:
                outs = dual_det.drain_step_workers(w1, w2)
                if not outs:
                    time.sleep(0.005)
                    continue
                s1, s2 = w1.stats(), w2.stats()
                out = outs[-1]
                now_str = datetime.now().strftime("%H:%M:%S")
                meter = render_meter(out["p_fall"])
                sys.stdout.write(
                    f"\r[{now_str}] {out['link_mode']:<12s} {out['state']:<16s} | "
                    f"Fall: {meter} | SNR={out['snr']:5.1f}x "
                    f"(R1:{s1['rate_hz']:.0f}Hz R2:{s2['rate_hz']:.0f}Hz)"
                )
                sys.stdout.flush()
        except KeyboardInterrupt:
            print("\n\n[EXIT] Stopped by user.")
        finally:
            w1.stop()
            w2.stop()
            dual_det.close()
        return

    if use_production:
        cal_sec = 0.0 if args.skip_cal else args.cal_seconds
        detector = ProductionRealtimeFallDetector(
            bundle_path=bundle_path,
            config=cfg,
            threshold=args.threshold,
            stride=stride,
            calibration_seconds=cal_sec,
            beep_enabled=beep_enabled,
            enable_notifications=not args.no_notify,
        )
        print("=" * 78)
        print("  ESP32-S3 CSI Fall Detection — PRODUCTION ROOM-INVARIANT ENGINE")
        print("=" * 78)
        print(f"  Model Bundle     : {bundle_path.name} ({detector.bundle.model_type})")
        print(f"  Fall Threshold   : {detector.state_machine.fall_threshold * 100:.1f}%")
        print(f"  Post-Fall Verify : {detector.state_machine.verify_seconds:.1f}s stillness | {detector.state_machine.escalation_seconds:.0f}s escalation")
        print(f"  Serial Protocol  : {protocol} (auto_reconnect={auto_reconnect})")
        print(f"  Telegram Alerts  : {'ACTIVE' if (detector.telegram and detector.telegram.configured) else 'NOT CONFIGURED (set TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID)'}")
        print("=" * 78)
    else:
        threshold = args.threshold if args.threshold is not None else rt_cfg.get("fall_threshold", 0.80)
        detector = RealtimeFallDetector(
            model_path=args.model,
            pipeline_state_path=args.pipeline,
            config=cfg,
            threshold=threshold,
            consecutive_required=rt_cfg.get("consecutive_windows", 2),
            stride=stride,
            cooldown_seconds=rt_cfg.get("cooldown_seconds", 5.0),
            beep_enabled=beep_enabled,
        )

    if args.replay:
        stream = stream_from_csv(args.replay, loop=args.loop, realtime_pacing=args.loop)
    elif args.mock:
        stream = stream_mock()
    else:
        stream = stream_from_serial(
            port=port,
            baud_rate=baud,
            protocol=protocol,
            auto_reconnect=auto_reconnect,
        )

    print("\n[READY] Monitoring CSI stream... (Press Ctrl+C to stop)\n")
    pkt_count = 0
    start_time = time.monotonic()

    try:
        for t, amp, agc in stream:
            pkt_count += 1
            out = detector.process_packet(t, amp, agc_gain=agc)
            if out is None:
                continue
            now_str = datetime.now().strftime("%H:%M:%S")
            rate = pkt_count / max(0.001, time.monotonic() - start_time)
            if isinstance(out, dict):
                meter = render_meter(out["p_fall"])
                sys.stdout.write(
                    f"\r[{now_str}] {out['state']:<16s} | Fall: {meter} | "
                    f"SNR: {out['snr']:5.1f}x (bg={out['baseline_db2']:.2f}) | {rate:4.0f} pkt/s"
                )
            else:
                p_fall, p_daily, status = out
                meter = render_meter(p_fall)
                sys.stdout.write(
                    f"\r[{now_str}] Status: {status:<13s} | Fall: {meter} | Daily: {p_daily * 100:5.1f}% | {rate:4.0f} pkt/s"
                )
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n\n[EXIT] Stopped by user.")
    finally:
        detector.close()


if __name__ == "__main__":
    main()
