#!/usr/bin/env python3
"""
realtime_unified_monitor.py — Production 60 FPS CSI Activity & Fall Dashboard
=============================================================================

All-in-one 60 FPS interactive dashboard upgraded for real-home 24/7 deployment:
  1. **Cross-Room Adaptation**: 10 s empty-room startup calibration + 24/7 slow
     adaptive noise floor + SNR-relative activity/impact gating (computed over
     ALL 114 occupied HT-LTF subcarriers, not just the 10 plotted waveforms).
  2. **Room-Invariant Hybrid AI**: Uses ``ProductionFallModelBundle`` (gain- &
     subcarrier-permutation-invariant Doppler/STFT + Temporal Envelope model)
     with exact train/inference DSP parity (no hardcoded mismatched Hampel,
     uses hardware ``local_timestamp`` in live serial & CSV timestamps in replay).
  3. **3-Stage Long-Lie State Machine**:
     ``CALIBRATING`` → ``IDLE / ACTIVE`` → ``IMPACT_VERIFYING (2.5 s)``
     (suppresses continuous walking FPs!) → ``FALL_CONFIRMED`` (Telegram +
     Buzzer) → ``FALL_ESCALATED (15 s)`` (urgent repeat mobile alert).
  4. **Caregiver Controls**: Live buttons for ``Acknowledge``, ``Cancel False
     Alarm``, ``Re-Calibrate Room (10s)``, and ``Test Telegram`` — synced with
     Telegram inline buttons.
  5. **Binary + ASCII Auto-Detect & 24/7 USB-UART Auto-Reconnect**.

Usage:
    python scripts/realtime_unified_monitor.py --port COM3
    python scripts/realtime_unified_monitor.py --replay data/raw/fall_forward/sample_20260909_200400.csv --skip-cal
    python scripts/realtime_unified_monitor.py --mock --skip-cal
"""

from __future__ import annotations

import argparse
import collections
import logging
import pickle
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

# GUI Framework: PySide6 preferred, fallback to PyQt5
try:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import (
        QApplication,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QProgressBar,
        QPushButton,
        QSplitter,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import (
        QApplication,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QProgressBar,
        QPushButton,
        QSplitter,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )

import pyqtgraph as pg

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
    StreamingHampel,
    StreamingResampler,
    design_bandpass_sos,
    select_subcarriers,
    timestamps_to_seconds,
)
from fall_state_machine import FallStateMachine, RoomCalibrator, StateEvent, SystemState
from notifier import AlertPayload, NotificationManager
from parse_csi import CSIDataReader, extract_amplitude_phase
from room_invariant_features import (
    DEFAULT_BANDPASS_HIGH,
    DEFAULT_BANDPASS_LOW,
    DEFAULT_BANDPASS_ORDER,
    DEFAULT_FS,
    DEFAULT_WINDOW_SAMPLES,
    compute_frame_energies,
    extract_window_features,
    extract_window_spectrogram,
)
from room_invariant_models import ProductionFallModelBundle

logger = logging.getLogger("UNIFIED_MONITOR")

_DEFAULT_PORT = "COM3"
_DEFAULT_BAUD = 921600
_HISTORY_LEN = 200
_NUM_SUBCARRIERS_TO_PLOT = 10

_PALETTE_10 = [
    "#00E5FF", "#E040FB", "#7C4DFF", "#00E676", "#FFEA00",
    "#FF6D00", "#FF1744", "#1DE9B6", "#2979FF", "#F50057",
]


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ═════════════════════════════════════════════════════════════════════════════
# Multi-Threaded Production CSI Processing & Inference Worker
# ═════════════════════════════════════════════════════════════════════════════

class UnifiedWorker(threading.Thread):
    """Streams CSI packets (Binary/ASCII), runs causal DSP with exact training
    parity, updates the 3-stage state machine, and dispatches mobile alerts."""

    def __init__(
        self,
        port: str = _DEFAULT_PORT,
        baud_rate: int = _DEFAULT_BAUD,
        replay_path: Optional[str] = None,
        mock: bool = False,
        config_path: Optional[Path] = None,
        fall_threshold: Optional[float] = None,
        stride: int = 25,
        calibration_seconds: Optional[float] = None,
        beep_enabled: bool = True,
        legacy_mode: bool = False,
        protocol: str = "auto",
    ) -> None:
        super().__init__(daemon=True)
        self.port = port
        self.baud_rate = baud_rate
        self.replay_path = replay_path
        self.mock = mock
        self.stride = int(stride)
        self.protocol = protocol
        self.running = True
        self.lock = threading.RLock()

        self.cfg = _load_config(config_path or (_PROJECT_ROOT / "config.yaml"))
        prod_cfg = self.cfg.get("production", {})
        cal_cfg = prod_cfg.get("calibration", {})
        sm_cfg = prod_cfg.get("state_machine", {})

        bundle_path = _PROJECT_ROOT / prod_cfg.get("model_bundle", "model/saved/production_fall_model.pkl")
        self.use_production = (not legacy_mode) and bundle_path.exists()

        # Shared telemetry state for 60 FPS GUI
        self.history_filtered = np.zeros((_HISTORY_LEN, _NUM_SUBCARRIERS_TO_PLOT), dtype=np.float32)
        self.motion_energy = 0.0
        self.snr = 0.0
        self.baseline_db2 = 0.15
        self.packet_rate = 0.0
        self.fall_probability = 0.0
        self.system_state = SystemState.CALIBRATING
        self.cal_progress = 0.0
        self.verify_progress = 0.0
        self.walking_fp_suppressed = 0
        self.protocol_seen = "AUTO"
        self.has_new_data = False
        self.pending_logs: collections.deque[str] = collections.deque(maxlen=64)

        # ── Load Model & Exact DSP Parameters ───────────────────────────────
        if self.use_production:
            self.bundle = ProductionFallModelBundle.load(bundle_path)
            dsp = self.bundle.dsp_config
            self.fs = float(dsp.get("sample_rate", DEFAULT_FS))
            self.bp_low = float(dsp.get("bandpass_low_hz", DEFAULT_BANDPASS_LOW))
            self.bp_high = float(dsp.get("bandpass_high_hz", DEFAULT_BANDPASS_HIGH))
            self.bp_order = int(dsp.get("bandpass_order", DEFAULT_BANDPASS_ORDER))
            self.hampel_window = int(dsp.get("hampel_window", 5))
            self.hampel_threshold = float(dsp.get("hampel_threshold", 3.0))
            self.window_size = int(dsp.get("window_samples", DEFAULT_WINDOW_SAMPLES))
            self.eff_threshold = float(fall_threshold) if fall_threshold is not None else max(float(self.bundle.threshold), 0.60)
            self.model_label = f"Room-Invariant Hybrid ({self.bundle.model_type})"
            self.legacy_model = None
            self.pca_model = None
            self.scaler = None
            logger.info("Loaded ProductionFallModelBundle (%s, thr=%.2f)", self.bundle.model_type, self.eff_threshold)
        else:
            self.bundle = None
            pipe_path = _PROJECT_ROOT / "data" / "processed" / "pipeline_state.pkl"
            with open(pipe_path, "rb") as f:
                st = pickle.load(f)
            self.pca_model = st["pca_model"]
            self.scaler = st["scaler"]
            self.fs = float(st.get("sample_rate", 100.0))
            bp = st.get("bandpass", (0.5, 40.0, 4))
            self.bp_low, self.bp_high, self.bp_order = float(bp[0]), float(bp[1]), int(bp[2])
            self.hampel_window = int(st.get("hampel_window", 5))
            self.hampel_threshold = float(st.get("hampel_threshold", 3.0))
            self.window_size = int(st.get("window_size", 100))
            self.eff_threshold = float(fall_threshold) if fall_threshold is not None else 0.80

            model_path = _PROJECT_ROOT / "model" / "saved" / "best_model.pth"
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(str(model_path), map_location=self.device, weights_only=False)
            m_cfg = ckpt.get("model_config", {})
            self.legacy_model = CSIFallDetector(
                input_features=m_cfg.get("input_features", self.pca_model.n_components_),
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
            self.legacy_model.load_state_dict(ckpt["model_state_dict"])
            self.legacy_model.eval()
            self.model_label = "Legacy CNN-BiLSTM-Attention (968k)"

        # ── Calibration + 3-Stage Long-Lie State Machine + Notifier ─────────
        eff_cal = (
            float(calibration_seconds)
            if calibration_seconds is not None
            else (0.0 if (replay_path or mock) else float(cal_cfg.get("startup_seconds", 10.0)))
        )
        profile_path = _PROJECT_ROOT / prod_cfg.get("room_profile_path", "logs/room_profile.json")
        audit_path = _PROJECT_ROOT / prod_cfg.get("audit_log_path", "logs/fall_events.jsonl")

        self.calibrator = RoomCalibrator(
            calibration_seconds=eff_cal,
            ema_alpha=float(cal_cfg.get("adaptive_ema_alpha", 0.015)),
            profile_path=profile_path,
        )
        self.notifier, self.telegram = NotificationManager.from_config(
            self.cfg,
            beep_enabled=beep_enabled,
            on_telegram_callback=self._on_remote_telegram_action,
        )
        self.state_machine = FallStateMachine(
            calibrator=self.calibrator,
            fall_threshold=self.eff_threshold,
            impact_snr_min=float(sm_cfg.get("impact_snr_min", 14.0)),
            active_snr_thresh=float(sm_cfg.get("active_snr_thresh", 2.6)),
            verify_seconds=float(sm_cfg.get("verify_seconds", 2.5)),
            settle_margin_seconds=float(sm_cfg.get("settle_margin_seconds", 0.6)),
            stillness_snr_max=float(sm_cfg.get("stillness_snr_max", 4.8)),
            stillness_decay_ratio=float(sm_cfg.get("stillness_decay_ratio", 0.28)),
            escalation_seconds=float(sm_cfg.get("escalation_seconds", 15.0)),
            cooldown_seconds=float(sm_cfg.get("cooldown_seconds", 8.0)),
            audit_log_path=audit_path,
            on_event=self._on_state_event,
        )

        # ── Exact Causal DSP Chain ──────────────────────────────────────────
        self.sos = design_bandpass_sos(self.fs, self.bp_low, self.bp_high, self.bp_order)
        self.filter = CausalSOSFilter(self.sos)
        self.resampler = StreamingResampler(self.fs)
        self.guard = AGCFaultGuard(log_mag_thresh=0.69, uniformity_tol=0.35, hold_limit=3)
        self.hampel = StreamingHampel(half_window=self.hampel_window, threshold=self.hampel_threshold)

        self.subcarrier_cols: Optional[np.ndarray] = None
        self._last_good_sel: Optional[np.ndarray] = None
        self._startup_pkts: list[tuple[float, np.ndarray, Optional[int]]] = []
        self._startup_done = False
        self.plot_indices: Optional[np.ndarray] = None
        self.filt_buf: collections.deque[np.ndarray] = collections.deque(maxlen=self.window_size)
        self.filt_count = 0
        self._stream_time_s = 0.0
        self._pkt_count = 0
        self._last_rate_time = time.monotonic()

    # ── Caregiver Actions (from GUI or Telegram inline buttons) ─────────────

    def _push_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.pending_logs.append(f"[{ts}] {msg}")
            self.has_new_data = True

    def _on_remote_telegram_action(self, action: str) -> None:
        self.acknowledge_or_cancel(is_false_alarm=(action == "false_alarm"), source="telegram")

    def acknowledge_or_cancel(self, is_false_alarm: bool = False, source: str = "gui") -> None:
        with self.lock:
            ev = self.state_machine.acknowledge_or_cancel(
                self._stream_time_s, is_false_alarm=is_false_alarm, source=source
            )
            self.system_state = self.state_machine.state
            self.has_new_data = True
        tag = "❌ False Alarm cancelled" if is_false_alarm else "✅ Alarm acknowledged"
        self._push_log(f"{tag} (via {source})")

    def trigger_recalibration(self) -> None:
        with self.lock:
            self.calibrator.calibration_seconds = max(self.calibrator.calibration_seconds, 10.0)
            self.state_machine.start_recalibration(self._stream_time_s)
            self.system_state = self.state_machine.state
            self.has_new_data = True
        self._push_log("🔄 Room calibration started — please keep room clear for 10s...")

    def send_test_telegram(self) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.notifier.notify(
            AlertPayload(
                level="TEST",
                title="SG_106B07 Test Notification",
                message="WiFi CSI Fall Detector is online and connected to Telegram.",
                wall_time=ts,
                include_buttons=False,
            )
        )
        status = "queued to Telegram + buzzer" if (self.telegram and self.telegram.configured) else "Telegram token not set (buzzer only)"
        self._push_log(f"📨 Test alert sent ({status})")

    def _on_state_event(self, ev: StateEvent) -> None:
        if ev.event_type == "CALIBRATED":
            self._push_log(f"🟢 Room calibrated: E_bg={ev.details.get('energy_bg', 0):.3f} dB²")
        elif ev.event_type == "IMPACT_CANDIDATE":
            self._push_log(
                f"🟡 Impact candidate (p={ev.p_fall*100:.1f}%, SNR={ev.snr:.1f}x) — verifying post-fall stillness ({self.state_machine.verify_seconds:.1f}s)..."
            )
        elif ev.event_type == "WALK_SUPPRESSED":
            self._push_log(
                f"🛡️ Walking false alarm suppressed (subject kept moving, tail SNR={ev.details.get('tail_med_snr', 0):.1f}x)"
            )
        elif ev.event_type == "FALL_CONFIRMED":
            self._push_log(
                f"🚨 *** FALL CONFIRMED! *** Conf={ev.p_fall*100:.1f}%, SNR={ev.snr:.1f}x (Telegram + Buzzer triggered)"
            )
            self.notifier.notify(
                AlertPayload(
                    level="CONFIRMED",
                    title="FALL DETECTED (Confirmed)",
                    message="High-impact fall followed by post-fall immobility detected.",
                    p_fall=ev.p_fall,
                    snr=ev.snr,
                    energy_db2=ev.energy_db2,
                    wall_time=ev.wall_time,
                )
            )
        elif ev.event_type == "FALL_ESCALATED":
            self._push_log(
                f"🆘 *** LONG-LIE ESCALATION! *** Resident still immobile after {ev.details.get('immobile_seconds', 15)}s!"
            )
            self.notifier.notify(
                AlertPayload(
                    level="ESCALATED",
                    title="URGENT: LONG-LIE ESCALATION",
                    message=f"Resident remained immobile for {ev.details.get('immobile_seconds', 15)}s without acknowledgment!",
                    p_fall=ev.p_fall,
                    snr=ev.snr,
                    energy_db2=ev.energy_db2,
                    wall_time=ev.wall_time,
                )
            )

    def run(self) -> None:
        if self.replay_path:
            self._run_replay()
        elif self.mock:
            self._run_mock()
        else:
            self._run_serial()

    def stop(self) -> None:
        self.running = False
        if self.telegram is not None:
            self.telegram.stop_callback_polling()
        self.notifier.stop()

    def _ingest_clean(
        self,
        t_sec: float,
        sel: np.ndarray,
        agc_gain: Optional[int] = None,
    ) -> None:
        # 1. Hardware AGC Fault Guard
        is_ok, _ = self.guard.check(sel, agc_gain=agc_gain)
        if not is_ok and self._last_good_sel is not None:
            sel = self._last_good_sel.copy()
        else:
            self._last_good_sel = sel.copy()

        # 2. Resample onto strict 100 Hz grid using TRUE hardware/CSV timestamp
        for row in self.resampler.push(t_sec, sel):
            row_log = (
                20.0 * np.log10(np.maximum(row, 1e-3))
                if self.use_production
                else 20.0 * np.log10(row + 1.0)
            )
            h = self.hampel.process(row_log)
            if h is None:
                continue
            filtered = self.filter.process(h[None, :])[0]
            self.filt_buf.append(filtered)
            self.filt_count += 1
            self._stream_time_s = self.filt_count / self.fs

            self._pkt_count += 1
            now_wall = time.monotonic()
            if now_wall - self._last_rate_time >= 1.0:
                self.packet_rate = self._pkt_count / (now_wall - self._last_rate_time)
                self._pkt_count = 0
                self._last_rate_time = now_wall

            did_step = False
            if len(self.filt_buf) >= 50 and self.filt_count % self.stride == 0:
                buf_arr = np.asarray(self.filt_buf, dtype=np.float64)
                recent_50 = buf_arr[-50:]  # ALL 114 occupied subcarriers!

                p_fall: Optional[float] = None
                win_pk_snr: Optional[float] = None
                if self.calibrator.is_calibrated and len(buf_arr) >= self.window_size:
                    if self.use_production and self.bundle is not None:
                        feat = extract_window_features(buf_arr, self.calibrator.baseline, fs=self.fs)
                        spec = extract_window_spectrogram(buf_arr, self.calibrator.baseline, fs=self.fs)
                        p_fall = self.bundle.predict_fall_proba(feat, spec)["p_fall"]
                    elif self.legacy_model is not None:
                        reduced = self.pca_model.transform(buf_arr)
                        normed = self.scaler.transform(reduced)
                        tin = torch.tensor(normed, dtype=torch.float32).unsqueeze(0).to(self.device)
                        with torch.no_grad():
                            probs = F.softmax(self.legacy_model(tin), dim=1).squeeze(0).cpu().numpy()
                        p_fall = float(probs[0])

                    sub_e, _, _ = compute_frame_energies(buf_arr, sub_win=50, sub_hop=10)
                    win_pk_snr = float(np.max(sub_e) / self.calibrator.baseline.clamped().energy_bg)

                self.state_machine.step(
                    self._stream_time_s,
                    recent_50,
                    p_fall=p_fall,
                    window_peak_snr=win_pk_snr,
                )
                did_step = True

            with self.lock:
                self.history_filtered = np.roll(self.history_filtered, -1, axis=0)
                self.history_filtered[-1, :] = filtered[self.plot_indices]
                if did_step:
                    self.motion_energy = self.state_machine.last_energy_db2
                    self.snr = self.state_machine.last_snr
                    self.baseline_db2 = self.calibrator.baseline.energy_bg
                    self.fall_probability = self.state_machine.last_p_fall
                    self.system_state = self.state_machine.state
                    self.cal_progress = self.calibrator.progress(self._stream_time_s)
                    self.verify_progress = self.state_machine.verify_progress(self._stream_time_s)
                    self.walking_fp_suppressed = self.state_machine.walking_fp_suppressed
                self.has_new_data = True

    def _process_packet(
        self,
        raw_amp: np.ndarray,
        t_sec: float,
        agc_gain: Optional[int] = None,
    ) -> None:
        arr = np.asarray(raw_amp, dtype=np.float64)
        if arr.size not in (HT40_TOTAL_ENTRIES, HT40_OCCUPIED_ENTRIES):
            return

        if self.subcarrier_cols is None or arr.size != (
            HT40_TOTAL_ENTRIES if self.subcarrier_cols.max() >= HT40_OCCUPIED_ENTRIES else HT40_OCCUPIED_ENTRIES
        ):
            self.subcarrier_cols, _ = select_subcarriers(arr[None, :])
        sel = arr[self.subcarrier_cols]

        if self.plot_indices is None:
            step = max(1, len(sel) // _NUM_SUBCARRIERS_TO_PLOT)
            self.plot_indices = np.arange(0, len(sel), step)[:_NUM_SUBCARRIERS_TO_PLOT]

        # 5-packet startup median anchor prevents a corrupt packet-0 AGC glitch
        # from seeding CausalSOSFilter with a fake initial step.
        if not self._startup_done:
            self._startup_pkts.append((t_sec, sel, agc_gain))
            if len(self._startup_pkts) < 5:
                return
            self._startup_done = True
            med0 = np.median([p[1] for p in self._startup_pkts], axis=0)
            self._last_good_sel = med0.copy()
            self.guard.check(med0, agc_gain=self._startup_pkts[0][2])
            for pt, psel, pagc in self._startup_pkts:
                self._ingest_clean(pt, psel, pagc)
            self._startup_pkts.clear()
            return

        self._ingest_clean(t_sec, sel, agc_gain)

    def _run_serial(self) -> None:
        logger.info("Connecting to receiver on %s @ %d (protocol=%s)...", self.port, self.baud_rate, self.protocol)
        auto_reconnect = bool(self.cfg.get("production", {}).get("auto_reconnect", True))
        try:
            with CSIDataReader(
                port=self.port,
                baud_rate=self.baud_rate,
                protocol=self.protocol,  # type: ignore[arg-type]
                auto_reconnect=auto_reconnect,
            ) as reader:
                target_mac = None
                t_hw = 0.0
                prev_raw_ts: Optional[int] = None
                while self.running:
                    if reader._serial and reader._serial.in_waiting > 65536:
                        reader._serial.reset_input_buffer()
                    pkt = reader.read_one()
                    if pkt is None:
                        continue
                    is_bin = bool(pkt.get("is_binary", False))
                    self.protocol_seen = "BINARY-244B" if is_bin else "ASCII-CSV"
                    mac = pkt.get("mac", "unknown")
                    if target_mac is None:
                        target_mac = mac
                        self._push_log(f"📡 Connected [{self.protocol_seen}] MAC={target_mac}")
                    if mac != target_mac:
                        continue

                    # Reconstruct TRUE hardware microsecond clock (eliminates USB burst jitter!)
                    raw_ts = pkt.get("local_timestamp")
                    if isinstance(raw_ts, int):
                        if prev_raw_ts is None:
                            prev_raw_ts = raw_ts
                        else:
                            d = raw_ts - prev_raw_ts
                            if d < 0:
                                d += 2 ** 32
                            if 0 < d < 2 ** 31:
                                t_hw += d / 1e6
                                prev_raw_ts = raw_ts
                    else:
                        t_hw += 1.0 / self.fs

                    amp, _ = extract_amplitude_phase(pkt["raw_data"], is_binary=is_bin)
                    self._process_packet(amp, t_hw, agc_gain=pkt.get("agc_gain"))
        except Exception as e:
            logger.error("Serial worker error: %s", e)
            self._push_log(f"⚠️ Serial error: {e}")

    def _run_replay(self) -> None:
        logger.info("Replaying dataset with true CSV timestamps: %s", self.replay_path)
        df = pd.read_csv(self.replay_path)
        amp_cols = [c for c in df.columns if c.startswith("amplitude_")]
        data = df[amp_cols].values.astype(np.float64)
        if "timestamp" in df.columns:
            t_sec = timestamps_to_seconds(df["timestamp"].values.astype(np.float64))
        else:
            t_sec = np.arange(len(data)) / self.fs
        self.protocol_seen = "CSV-REPLAY"

        offset = 0.0
        while self.running:
            prev_t = 0.0
            for i in range(len(data)):
                if not self.running:
                    break
                dt = float(t_sec[i] - prev_t) if i > 0 else 0.0
                prev_t = float(t_sec[i])
                self._process_packet(data[i], offset + float(t_sec[i]))
                if dt > 0:
                    time.sleep(min(dt, 0.05))
            time.sleep(1.0)
            offset += float(t_sec[-1]) + 0.02

    def _run_mock(self) -> None:
        logger.info("Running mock home-monitoring stream (quiet -> walking -> fall + long-lie)...")
        self.protocol_seen = "MOCK-100HZ"
        rng = np.random.default_rng(7)
        t = 0
        while self.running:
            cycle = t % 1600
            if cycle < 300:
                amp = 32.0 + rng.normal(0, 0.35, HT40_OCCUPIED_ENTRIES)
            elif cycle < 700:
                phase_sc = np.linspace(0, 6 * np.pi, HT40_OCCUPIED_ENTRIES)
                amp = 32.0 + 4.5 * np.sin(0.15 * t + phase_sc) + rng.normal(0, 0.8, HT40_OCCUPIED_ENTRIES)
            elif cycle < 800:
                amp = 32.0 - 16.0 * np.sin(np.pi * (cycle - 700) / 100.0) + rng.normal(0, 2.5, HT40_OCCUPIED_ENTRIES)
            else:
                amp = 38.0 + rng.normal(0, 0.30, HT40_OCCUPIED_ENTRIES)
            self._process_packet(np.clip(amp, 1.0, 200.0), t / self.fs)
            t += 1
            time.sleep(1.0 / self.fs)


# ═════════════════════════════════════════════════════════════════════════════
# Flagship Production Dashboard Window
# ═════════════════════════════════════════════════════════════════════════════

class UnifiedMonitorWindow(QMainWindow):
    """60 FPS Production Activity & Fall Detection Dashboard with Caregiver Controls."""

    def __init__(
        self,
        port: str = _DEFAULT_PORT,
        baud: int = _DEFAULT_BAUD,
        replay: Optional[str] = None,
        mock: bool = False,
        fall_threshold: Optional[float] = None,
        stride: int = 25,
        calibration_seconds: Optional[float] = None,
        beep_enabled: bool = True,
        legacy_mode: bool = False,
        protocol: str = "auto",
    ) -> None:
        super().__init__()
        mode_title = f"Replay ({Path(replay).name})" if replay else ("Mock Stream" if mock else f"Live ({port})")
        self.setWindowTitle(f"ESP32-S3 WiFi CSI Production Fall Monitor — [{mode_title}]")
        self.resize(1220, 860)
        self.setStyleSheet("""
            QMainWindow { background-color: #0d1117; }
            QWidget { color: #c9d1d9; font-family: 'Segoe UI', Arial, sans-serif; }
            QPushButton {
                background-color: #21262d;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: bold;
                font-size: 12px;
                color: #e6edf3;
            }
            QPushButton:hover { background-color: #30363d; }
            QPushButton#btn_ack { background-color: #1f6feb; border-color: #388bfd; }
            QPushButton#btn_ack:hover { background-color: #388bfd; }
            QPushButton#btn_fp { background-color: #6e3630; border-color: #f85149; }
            QPushButton#btn_fp:hover { background-color: #8b3a32; }
            QTextEdit {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                color: #8b949e;
                font-family: Consolas, monospace;
                font-size: 11px;
            }
        """)

        pg.setConfigOptions(useOpenGL=False, antialias=False)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # ── 1. Top HUD Status Banner ─────────────────────────────────────────
        self.banner = QFrame()
        self.banner.setFrameShape(QFrame.StyledPanel)
        banner_layout = QVBoxLayout(self.banner)
        banner_layout.setContentsMargins(14, 12, 14, 12)
        banner_layout.setSpacing(4)

        self.label_status = QLabel("INITIALIZING SYSTEM...")
        self.label_status.setAlignment(Qt.AlignCenter)
        self.label_status.setFont(QFont("Consolas", 25, QFont.Bold))
        banner_layout.addWidget(self.label_status)

        self.label_sub = QLabel("Synchronizing 114 HT-LTF subcarriers...")
        self.label_sub.setAlignment(Qt.AlignCenter)
        self.label_sub.setStyleSheet("font-size: 13px; color: #8b949e;")
        banner_layout.addWidget(self.label_sub)
        main_layout.addWidget(self.banner)

        # ── 2. Caregiver Action Controls Row ─────────────────────────────────
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)

        self.btn_ack = QPushButton("✅ Acknowledge Alarm")
        self.btn_ack.setObjectName("btn_ack")
        self.btn_fp = QPushButton("❌ Cancel False Alarm")
        self.btn_fp.setObjectName("btn_fp")
        self.btn_cal = QPushButton("🔄 Re-Calibrate Room (10s)")
        self.btn_tg = QPushButton("📨 Test Telegram Alert")

        ctrl_row.addWidget(self.btn_ack)
        ctrl_row.addWidget(self.btn_fp)
        ctrl_row.addWidget(self.btn_cal)
        ctrl_row.addWidget(self.btn_tg)
        ctrl_row.addStretch()
        main_layout.addLayout(ctrl_row)

        # ── 3. Dual Telemetry Gauges ─────────────────────────────────────────
        telemetry_card = QFrame()
        telemetry_card.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 8px;")
        t_layout = QGridLayout(telemetry_card)
        t_layout.setContentsMargins(14, 10, 14, 10)
        t_layout.setHorizontalSpacing(16)
        t_layout.setVerticalSpacing(6)

        lbl_e = QLabel("Room-Relative SNR (114 SC):")
        lbl_e.setStyleSheet("font-weight: bold; font-size: 12px; color: #e6edf3;")
        t_layout.addWidget(lbl_e, 0, 0)

        self.bar_energy = QProgressBar()
        self.bar_energy.setRange(0, 100)
        self.bar_energy.setFixedHeight(22)
        self.bar_energy.setStyleSheet("""
            QProgressBar { border: 1px solid #30363d; border-radius: 4px; background-color: #0d1117; text-align: center; color: #fff; font-weight: bold; }
            QProgressBar::chunk { background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00E676, stop:0.4 #00E5FF, stop:0.8 #FFD600, stop:1.0 #FF1744); border-radius: 3px; }
        """)
        t_layout.addWidget(self.bar_energy, 0, 1)

        self.lbl_energy_val = QLabel("0.0x (0.00 dB² | bg=0.15)")
        self.lbl_energy_val.setStyleSheet("font-family: Consolas; font-size: 12px; color: #58a6ff; font-weight: bold;")
        t_layout.addWidget(self.lbl_energy_val, 0, 2)

        lbl_f = QLabel("AI Fall Probability:")
        lbl_f.setStyleSheet("font-weight: bold; font-size: 12px; color: #e6edf3;")
        t_layout.addWidget(lbl_f, 1, 0)

        self.bar_fall = QProgressBar()
        self.bar_fall.setRange(0, 100)
        self.bar_fall.setFixedHeight(22)
        self.bar_fall.setStyleSheet("""
            QProgressBar { border: 1px solid #30363d; border-radius: 4px; background-color: #0d1117; text-align: center; color: #fff; font-weight: bold; }
            QProgressBar::chunk { background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00E676, stop:0.55 #FF9100, stop:0.8 #FF5252, stop:1.0 #FF1744); border-radius: 3px; }
        """)
        t_layout.addWidget(self.bar_fall, 1, 1)

        self.lbl_fall_val = QLabel("0.0% (Safe)")
        self.lbl_fall_val.setStyleSheet("font-family: Consolas; font-size: 12px; color: #7ee787; font-weight: bold;")
        t_layout.addWidget(self.lbl_fall_val, 1, 2)

        self.lbl_hw_info = QLabel("Initializing...")
        self.lbl_hw_info.setStyleSheet("font-family: Consolas; font-size: 11px; color: #8b949e;")
        t_layout.addWidget(self.lbl_hw_info, 2, 0, 1, 3)

        main_layout.addWidget(telemetry_card)

        # ── 4. Waveforms + Event Audit Log ───────────────────────────────────
        splitter = QSplitter(Qt.Vertical)
        self.plot_widget = pg.PlotWidget(title="Real-Time Causal CSI Subcarrier Perturbations (0.5–35 Hz SOS Bandpass)")
        self.plot_widget.setLabel("bottom", "Sliding Time Frames (@ 100 Hz Uniform Grid)")
        self.plot_widget.setLabel("left", "Amplitude Perturbation (dB)")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.20)
        self.plot_widget.setXRange(0, _HISTORY_LEN, padding=0)
        self.plot_widget.setYRange(-7, 7, padding=0.1)
        self.plot_widget.setMouseEnabled(x=False, y=True)
        splitter.addWidget(self.plot_widget)

        self.curves = [
            self.plot_widget.plot(pen=pg.mkPen(color=_PALETTE_10[i % len(_PALETTE_10)], width=1.6))
            for i in range(_NUM_SUBCARRIERS_TO_PLOT)
        ]

        log_frame = QFrame()
        log_frame.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 6px;")
        log_layout = QVBoxLayout(log_frame)
        log_layout.setContentsMargins(10, 8, 10, 8)
        lbl_log = QLabel("Real-Time Telemetry & Event Audit Log:")
        lbl_log.setStyleSheet("font-weight: bold; font-size: 11px; color: #8b949e;")
        log_layout.addWidget(lbl_log)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFixedHeight(120)
        log_layout.addWidget(self.log_text)
        splitter.addWidget(log_frame)

        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        main_layout.addWidget(splitter, stretch=4)

        # ── Start Worker & Wire Buttons ──────────────────────────────────────
        self.worker = UnifiedWorker(
            port=port,
            baud_rate=baud,
            replay_path=replay,
            mock=mock,
            fall_threshold=fall_threshold,
            stride=stride,
            calibration_seconds=calibration_seconds,
            beep_enabled=beep_enabled,
            legacy_mode=legacy_mode,
            protocol=protocol,
        )
        self.btn_ack.clicked.connect(lambda: self.worker.acknowledge_or_cancel(is_false_alarm=False, source="gui"))
        self.btn_fp.clicked.connect(lambda: self.worker.acknowledge_or_cancel(is_false_alarm=True, source="gui"))
        self.btn_cal.clicked.connect(self.worker.trigger_recalibration)
        self.btn_tg.clicked.connect(self.worker.send_test_telegram)
        self.worker.start()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_ui)
        self.timer.start(16)
        self._pulse_state = False

    def update_ui(self) -> None:
        if not self.worker.has_new_data:
            return

        with self.worker.lock:
            data = self.worker.history_filtered.copy()
            energy = self.worker.motion_energy
            snr = self.worker.snr
            bg = self.worker.baseline_db2
            rate = self.worker.packet_rate
            p_fall = self.worker.fall_probability
            st = self.worker.system_state
            cal_p = self.worker.cal_progress
            ver_p = self.worker.verify_progress
            walk_sup = self.worker.walking_fp_suppressed
            proto = self.worker.protocol_seen
            logs = list(self.worker.pending_logs)
            self.worker.pending_logs.clear()
            self.worker.has_new_data = False

        for line in logs:
            self.log_text.append(line)

        if st == SystemState.CALIBRATING:
            self.banner.setStyleSheet("QFrame { background-color: #1c1e26; border: 2px solid #a371f7; border-radius: 8px; }")
            self.label_status.setText(f"🔄  CALIBRATING EMPTY ROOM ({cal_p*100:.0f}%)")
            self.label_status.setStyleSheet("color: #d2a8ff; font-weight: bold;")
            self.label_sub.setText("Measuring room multipath noise floor across all 114 HT-LTF subcarriers...")
        elif st == SystemState.FALL_ESCALATED:
            self._pulse_state = not self._pulse_state
            bc = "#FF1744" if self._pulse_state else "#FFEA00"
            self.banner.setStyleSheet(f"QFrame {{ background-color: #4a0404; border: 4px solid {bc}; border-radius: 8px; }}")
            self.label_status.setText("🆘  URGENT ESCALATION: LONG-LIE DETECTED!")
            self.label_status.setStyleSheet("color: #FFEA00; font-weight: bold;")
            self.label_sub.setText("Resident immobile >= 15s after fall! Urgent Telegram sent — click Acknowledge once assisted.")
        elif st == SystemState.FALL_CONFIRMED:
            self._pulse_state = not self._pulse_state
            bc = "#FF1744" if self._pulse_state else "#FF5252"
            self.banner.setStyleSheet(f"QFrame {{ background-color: #3d080e; border: 3px solid {bc}; border-radius: 8px; }}")
            self.label_status.setText("🚨  *** FALL CONFIRMED! ***")
            self.label_status.setStyleSheet("color: #FF1744; font-weight: bold;")
            self.label_sub.setText(f"Conf={p_fall*100:.1f}% | SNR={snr:.1f}x | Post-fall stillness verified | Telegram + Buzzer active")
        elif st == SystemState.IMPACT_VERIFYING:
            self.banner.setStyleSheet("QFrame { background-color: #332205; border: 2px solid #FF9100; border-radius: 8px; }")
            self.label_status.setText(f"⚠️  VERIFYING IMPACT ({ver_p*100:.0f}%) — CHECKING STILLNESS")
            self.label_status.setStyleSheet("color: #FFAB40; font-weight: bold;")
            self.label_sub.setText(f"AI={p_fall*100:.1f}% | SNR={snr:.1f}x | Suppresses alarm automatically if walking continues")
        elif st == SystemState.ACTIVE:
            self.banner.setStyleSheet("QFrame { background-color: #052636; border: 2px solid #00E5FF; border-radius: 8px; }")
            self.label_status.setText("🚶  WALKING / ACTIVE MOTION")
            self.label_status.setStyleSheet("color: #00E5FF; font-weight: bold;")
            self.label_sub.setText(f"SNR={snr:.1f}x (E={energy:.2f} dB², bg={bg:.2f}) | Fall Risk={p_fall*100:.1f}% | Walk FPs Blocked={walk_sup}")
        else:
            self.banner.setStyleSheet("QFrame { background-color: #092615; border: 2px solid #00E676; border-radius: 8px; }")
            self.label_status.setText("🧘  IDLE / SITTING STILL")
            self.label_status.setStyleSheet("color: #00E676; font-weight: bold;")
            self.label_sub.setText(f"Adaptive Baseline={bg:.2f} dB² | SNR={snr:.1f}x | Fall Risk={p_fall*100:.1f}% | Walk FPs Blocked={walk_sup}")

        snr_pct = int(np.clip(np.log1p(snr) / np.log1p(60.0) * 100.0, 0, 100))
        self.bar_energy.setValue(snr_pct)
        self.lbl_energy_val.setText(f"{snr:.1f}x ({energy:.2f} dB² | bg={bg:.2f})")

        fall_pct = int(np.clip(p_fall * 100.0, 0, 100))
        self.bar_fall.setValue(fall_pct)
        thr_pct = self.worker.eff_threshold * 100.0
        if fall_pct >= thr_pct:
            self.lbl_fall_val.setText(f"{p_fall*100:.1f}% (ABOVE {thr_pct:.0f}%)")
            self.lbl_fall_val.setStyleSheet("font-family: Consolas; font-size: 12px; color: #FF1744; font-weight: bold;")
        elif fall_pct >= thr_pct * 0.6:
            self.lbl_fall_val.setText(f"{p_fall*100:.1f}% (Elevated)")
            self.lbl_fall_val.setStyleSheet("font-family: Consolas; font-size: 12px; color: #FFD600; font-weight: bold;")
        else:
            self.lbl_fall_val.setText(f"{p_fall*100:.1f}% (Safe)")
            self.lbl_fall_val.setStyleSheet("font-family: Consolas; font-size: 12px; color: #00E676; font-weight: bold;")

        tg_state = "ON" if (self.worker.telegram and self.worker.telegram.configured) else "OFF"
        self.lbl_hw_info.setText(
            f"Link: {proto} @ {rate:.0f} Hz | 114 HT-LTF SC | Model: {self.worker.model_label} | Telegram: {tg_state}"
        )

        for i, curve in enumerate(self.curves):
            curve.setData(data[:, i])

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.worker.stop()
        event.accept()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ESP32-S3 WiFi CSI Production Activity & Fall Detection Dashboard",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--port", type=str, default=_DEFAULT_PORT)
    parser.add_argument("--baud", type=int, default=_DEFAULT_BAUD)
    parser.add_argument("--protocol", choices=["auto", "ascii", "binary"], default="auto")
    parser.add_argument("--replay", type=str, default=None, help="Replay CSV recording file")
    parser.add_argument("--mock", action="store_true", help="Run autonomous mock generator")
    parser.add_argument("--legacy", action="store_true", help="Fallback to legacy PCA + 968k BiLSTM")
    parser.add_argument("--threshold", type=float, default=None, help="Override fall probability threshold")
    parser.add_argument("--stride", type=int, default=25, help="Inference stride in samples (25 = 250 ms)")
    parser.add_argument("--cal-seconds", type=float, default=None, help="Startup calibration duration (s)")
    parser.add_argument("--skip-cal", action="store_true", help="Skip 10s startup calibration")
    parser.add_argument("--no-beep", action="store_true", help="Disable audible buzzer")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    cal_sec = 0.0 if args.skip_cal else args.cal_seconds

    app = QApplication.instance() or QApplication(sys.argv)
    win = UnifiedMonitorWindow(
        port=args.port,
        baud=args.baud,
        replay=args.replay,
        mock=args.mock,
        fall_threshold=args.threshold,
        stride=args.stride,
        calibration_seconds=cal_sec,
        beep_enabled=not args.no_beep,
        legacy_mode=args.legacy,
        protocol=args.protocol,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
