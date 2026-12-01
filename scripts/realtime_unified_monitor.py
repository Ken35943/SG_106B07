#!/usr/bin/env python3
"""
realtime_unified_monitor.py — Precision 60 FPS CSI RF Instrument & Fall Monitor
===============================================================================

Industrial RF-instrument dashboard for 24/7 WiFi CSI monitoring (Single-Link
and Dual-Link V-Topology), preserving exact train/inference DSP parity:
  1. Dual-beam causal CSI oscilloscope (0.5–35 Hz SOS, 114 HT-LTF subcarriers)
     with phosphor carrier wisps + coherent crest + RMS envelope bounds.
  2. Live 114-carrier HT-LTF CSI magnitude waterfall & 15 s Risk/SNR timeline.
  3. Live 2D Bistatic Fresnel RF Topology map, machined 36-segment LED meters,
     4-stage hardware sequencer ribbon, and structured color telemetry tape.
  4. Direct caregiver controls (RE-CAL [R], ACK [A], FALSE ALM [F], TG TEST [T])
     synced with Telegram Bot inline buttons + audible local buzzer.

Usage:
    python scripts/realtime_unified_monitor.py --dual
    python scripts/realtime_unified_monitor.py --port COM3
    python scripts/realtime_unified_monitor.py --replay data/raw/fall_forward/sample_20260909_200400.csv --skip-cal
"""

from __future__ import annotations

import argparse
import collections
import html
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

try:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
    from PySide6.QtWidgets import (
        QApplication,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QSizePolicy,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QColor, QFont, QKeySequence
    from PyQt5.QtWidgets import (
        QApplication,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QPushButton,
        QShortcut,
        QSizePolicy,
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
from dual_link import DualLinkProductionDetector, LinkWorker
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
from ui_instruments import (
    PALETTE,
    BistaticRFMapWidget,
    FSMStageRibbonWidget,
    SegmentedMeterWidget,
    build_rf_waterfall_lut,
)

logger = logging.getLogger("UNIFIED_MONITOR")

_DEFAULT_PORT = "COM3"
_DEFAULT_BAUD = 921600
_HISTORY_LEN = 200
_TIMELINE_LEN = 60  # 60 inference steps @ 4 Hz stride = 15.0 s
_NUM_SUBCARRIERS_TO_PLOT = 10


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _fit_subcarrier_row(row: np.ndarray, width: int = HT40_OCCUPIED_ENTRIES) -> np.ndarray:
    mag = np.abs(np.asarray(row, dtype=np.float32))
    if mag.size == width:
        return mag
    if mag.size > width:
        return mag[:width]
    out = np.zeros(width, dtype=np.float32)
    out[: mag.size] = mag
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Multi-Threaded Production CSI Processing & Inference Worker
# ═════════════════════════════════════════════════════════════════════════════

class UnifiedWorker(threading.Thread):
    """Streams CSI packets (Binary/ASCII), runs causal DSP with exact training
    parity, updates the 3-stage state machine, and dispatches mobile alerts."""

    def __init__(
        self,
        port: str = _DEFAULT_PORT,
        port2: Optional[str] = None,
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
        self.port2 = port2
        self.baud_rate = baud_rate
        self.replay_path = replay_path
        self.mock = mock
        self.stride = int(stride)
        self.protocol = protocol
        self.running = True
        self.lock = threading.RLock()
        self._sm_lock = threading.RLock()

        self.cfg = _load_config(config_path or (_PROJECT_ROOT / "config.yaml"))
        prod_cfg = self.cfg.get("production", {})
        cal_cfg = prod_cfg.get("calibration", {})
        sm_cfg = prod_cfg.get("state_machine", {})

        bundle_path = _PROJECT_ROOT / prod_cfg.get("model_bundle", "model/saved/production_fall_model.pkl")
        self.use_production = (not legacy_mode) and bundle_path.exists()

        # Shared telemetry state for 60 FPS instrument UI
        self.history_filtered = np.zeros((_HISTORY_LEN, _NUM_SUBCARRIERS_TO_PLOT), dtype=np.float32)
        self.history_filtered_rx2 = np.zeros((_HISTORY_LEN, _NUM_SUBCARRIERS_TO_PLOT), dtype=np.float32)
        self.history_waterfall = np.zeros((_HISTORY_LEN, HT40_OCCUPIED_ENTRIES), dtype=np.float32)
        self.history_p_fall = np.zeros(_TIMELINE_LEN, dtype=np.float32)
        self.history_snr = np.zeros(_TIMELINE_LEN, dtype=np.float32)
        self._dual_wf_rows = [
            np.zeros(HT40_OCCUPIED_ENTRIES, dtype=np.float32),
            np.zeros(HT40_OCCUPIED_ENTRIES, dtype=np.float32),
        ]

        self.motion_energy = 0.0
        self.snr = 0.0
        self.rx1_snr = 0.0
        self.rx2_snr = 0.0
        self.baseline_db2 = 0.15
        self.packet_rate = 0.0
        self.rate_rx1 = 0.0
        self.rate_rx2 = 0.0
        self.rssi_rx1 = 0
        self.rssi_rx2 = 0
        self.agc_rx1 = 0
        self.agc_rx2 = 0
        self.fft_rx1 = 0
        self.fft_rx2 = 0
        self.gain_locked_rx1 = False
        self.gain_locked_rx2 = False
        self.glitches_rx1 = 0
        self.glitches_rx2 = 0

        self.link_mode = "DUAL-90°" if port2 else "SINGLE"
        self.fall_probability = 0.0
        self.last_impact_p_fall = 0.0
        self.last_impact_snr = 0.0
        self.system_state = SystemState.CALIBRATING
        self.cal_progress = 0.0
        self.verify_progress = 0.0
        self.walking_fp_suppressed = 0
        self.protocol_seen = "AUTO"
        self.has_new_data = False
        self.pending_logs: collections.deque[tuple[str, str, str]] = collections.deque(maxlen=80)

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
            self.model_label = "HYBRID 58.6K"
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
            self.model_label = "LEGACY 968K"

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
        self.plot_indices_rx2: Optional[np.ndarray] = None
        self.filt_buf: collections.deque[np.ndarray] = collections.deque(maxlen=self.window_size)
        self.filt_count = 0
        self._stream_time_s = 0.0
        self._pkt_count = 0
        self._last_rate_time = time.monotonic()

        self.dual_detector: Optional[DualLinkProductionDetector] = None
        if self.port2 and self.use_production and not replay_path and not mock:
            self.dual_detector = DualLinkProductionDetector(
                bundle_path=bundle_path,
                config=self.cfg,
                threshold=fall_threshold,
                stride=self.stride,
                calibration_seconds=eff_cal,
                beep_enabled=beep_enabled,
                enable_notifications=False,
            )
            self.dual_detector.state_machine = self.state_machine
            self.dual_detector.calibrator = self.calibrator

    # ── Caregiver Actions (GUI or Telegram inline buttons) ───────────────────

    def _push_log(self, tag: str, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self.lock:
            self.pending_logs.append((tag, ts, msg))
            self.has_new_data = True

    def _on_remote_telegram_action(self, action: str) -> None:
        self.acknowledge_or_cancel(is_false_alarm=(action == "false_alarm"), source="telegram")

    def acknowledge_or_cancel(self, is_false_alarm: bool = False, source: str = "gui") -> None:
        with self._sm_lock:
            t_ref = self.dual_detector._stream_time_s if self.dual_detector is not None else self._stream_time_s
            self.state_machine.acknowledge_or_cancel(t_ref, is_false_alarm=is_false_alarm, source=source)
            st_now = self.state_machine.state
        with self.lock:
            self.system_state = st_now
            self.last_impact_p_fall = 0.0
            self.last_impact_snr = 0.0
            self.has_new_data = True
        if is_false_alarm:
            self._push_log("FP", f"False alarm cancelled (via {source})")
        else:
            self._push_log("ACK", f"Alarm acknowledged (via {source})")

    def trigger_recalibration(self) -> None:
        with self._sm_lock:
            if self.dual_detector is not None:
                self.dual_detector.start_recalibration()
            else:
                self.calibrator.calibration_seconds = max(self.calibrator.calibration_seconds, 10.0)
                self.state_machine.start_recalibration(self._stream_time_s)
            st_now = self.state_machine.state
        with self.lock:
            self.system_state = st_now
            self.last_impact_p_fall = 0.0
            self.last_impact_snr = 0.0
            self.has_new_data = True
        self._push_log("CAL", "Room baseline calibration started (keep clear 10.0s)")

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
        status = "queued to Telegram + buzzer" if (self.telegram and self.telegram.configured) else "Telegram unconfigured (local buzzer only)"
        self._push_log("TG", f"Test notification dispatched ({status})")

    def _on_state_event(self, ev: StateEvent) -> None:
        if ev.event_type == "CALIBRATED":
            with self.lock:
                self.last_impact_p_fall = 0.0
                self.last_impact_snr = 0.0
            self._push_log("CAL", f"Room calibrated: baseline E_bg={ev.details.get('energy_bg', 0):.3f} dB^2")
        elif ev.event_type == "IMPACT_CANDIDATE":
            with self.lock:
                self.last_impact_p_fall = float(ev.p_fall)
                self.last_impact_snr = float(ev.snr)
            self._push_log(
                "IMP",
                f"Impact candidate p={ev.p_fall*100:.1f}% SNR={ev.snr:.1f}x -> verifying stillness ({self.state_machine.verify_seconds:.1f}s)",
            )
        elif ev.event_type == "WALK_SUPPRESSED":
            with self.lock:
                self.last_impact_p_fall = 0.0
                self.last_impact_snr = 0.0
            self._push_log(
                "SUPP",
                f"Walking FP blocked (subject kept moving, tail SNR={ev.details.get('tail_med_snr', 0):.1f}x)",
            )
        elif ev.event_type == "FALL_CONFIRMED":
            with self.lock:
                self.last_impact_p_fall = max(self.last_impact_p_fall, float(ev.p_fall))
                self.last_impact_snr = max(self.last_impact_snr, float(ev.snr))
            self._push_log(
                "ALARM",
                f"FALL CONFIRMED conf={ev.p_fall*100:.1f}% SNR={ev.snr:.1f}x (Telegram + Buzzer)",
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
            with self.lock:
                self.last_impact_p_fall = max(self.last_impact_p_fall, float(ev.p_fall))
                self.last_impact_snr = max(self.last_impact_snr, float(ev.snr))
            self._push_log(
                "ESC",
                f"LONG-LIE ESCALATED immobile {ev.details.get('immobile_seconds', 15)}s without acknowledgment",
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
        elif self.dual_detector is not None and self.port2:
            self._run_dual_serial()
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
        is_ok, _ = self.guard.check(sel, agc_gain=agc_gain)
        if not is_ok and self._last_good_sel is not None:
            sel = self._last_good_sel.copy()
        else:
            self._last_good_sel = sel.copy()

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
                rate_val = self._pkt_count / (now_wall - self._last_rate_time)
                with self.lock:
                    self.packet_rate = rate_val
                    self.rate_rx1 = rate_val
                self._pkt_count = 0
                self._last_rate_time = now_wall

            did_step = False
            if len(self.filt_buf) >= 50 and self.filt_count % self.stride == 0:
                buf_arr = np.asarray(self.filt_buf, dtype=np.float64)
                recent_50 = buf_arr[-50:]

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

                with self._sm_lock:
                    self.state_machine.step(
                        self._stream_time_s,
                        recent_50,
                        p_fall=p_fall,
                        window_peak_snr=win_pk_snr,
                    )
                did_step = True

            wf_row = _fit_subcarrier_row(filtered)
            with self.lock:
                self.history_filtered = np.roll(self.history_filtered, -1, axis=0)
                self.history_filtered[-1, :] = filtered[self.plot_indices]
                self.history_waterfall = np.roll(self.history_waterfall, -1, axis=0)
                self.history_waterfall[-1, :] = wf_row
                if did_step:
                    self.motion_energy = self.state_machine.last_energy_db2
                    self.snr = self.state_machine.last_snr
                    self.rx1_snr = self.state_machine.last_snr
                    self.baseline_db2 = self.calibrator.baseline.energy_bg
                    self.fall_probability = self.state_machine.last_p_fall
                    self.system_state = self.state_machine.state
                    self.cal_progress = self.calibrator.progress(self._stream_time_s)
                    self.verify_progress = self.state_machine.verify_progress(self._stream_time_s)
                    self.walking_fp_suppressed = self.state_machine.walking_fp_suppressed
                    self.glitches_rx1 = int(getattr(self.guard, "glitch_count", 0))
                    self.history_p_fall = np.roll(self.history_p_fall, -1)
                    self.history_p_fall[-1] = float(self.fall_probability)
                    self.history_snr = np.roll(self.history_snr, -1)
                    self.history_snr[-1] = float(self.snr)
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
                        self._push_log("LINK", f"Connected {self.port} [{self.protocol_seen}] MAC={target_mac}")
                    if mac != target_mac:
                        continue

                    with self.lock:
                        self.rssi_rx1 = int(pkt.get("rssi", 0))
                        self.agc_rx1 = int(pkt.get("agc_gain", 0) or 0)
                        self.fft_rx1 = int(pkt.get("fft_gain", 0) or 0)
                        self.gain_locked_rx1 = bool(pkt.get("gain_locked", False))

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
            self._push_log("ERR", f"Serial error on {self.port}: {e}")

    def _run_dual_serial(self) -> None:
        assert self.dual_detector is not None and self.port2 is not None
        auto_reconnect = bool(self.cfg.get("production", {}).get("auto_reconnect", True))
        logger.info(
            "Starting Dual-Link 90° monitoring: Rx1=%s | Rx2=%s @ %d baud (protocol=%s)",
            self.port, self.port2, self.baud_rate, self.protocol,
        )
        w1 = LinkWorker("rx1", self.port, baud=self.baud_rate, protocol=self.protocol, auto_reconnect=auto_reconnect)
        w2 = LinkWorker("rx2", self.port2, baud=self.baud_rate, protocol=self.protocol, auto_reconnect=auto_reconnect)
        w1.start()
        w2.start()
        self._push_log("LINK", f"Dual-Link armed: RX1={self.port} | RX2={self.port2} (90-deg diversity)")

        last_filt_counts = [0, 0]
        last_mode = ""
        try:
            while self.running:
                q1 = w1.drain()
                q2 = w2.drain()
                if not q1 and not q2:
                    time.sleep(0.005)
                    continue

                merged = [(0, pkt) for pkt in q1] + [(1, pkt) for pkt in q2]
                merged.sort(key=lambda item: item[1].rx_monotonic)

                for idx, pkt in merged:
                    if not self.running:
                        break
                    with self._sm_lock:
                        out = self.dual_detector.process_link_packet(
                            idx,
                            pkt.t_us / 1e6,
                            pkt.amp,
                            agc_gain=pkt.agc_gain,
                            now_wall=pkt.rx_monotonic or None,
                        )
                    br = self.dual_detector.branches[idx]
                    if br.last_filt_row is not None and br.filt_count > last_filt_counts[idx]:
                        last_filt_counts[idx] = br.filt_count
                        row = br.last_filt_row
                        self._dual_wf_rows[idx] = _fit_subcarrier_row(row)
                        wf_row = np.maximum(self._dual_wf_rows[0], self._dual_wf_rows[1])

                        if idx == 0:
                            if self.plot_indices is None:
                                step = max(1, len(row) // _NUM_SUBCARRIERS_TO_PLOT)
                                self.plot_indices = np.arange(0, len(row), step)[:_NUM_SUBCARRIERS_TO_PLOT]
                            with self.lock:
                                self.history_filtered = np.roll(self.history_filtered, -1, axis=0)
                                self.history_filtered[-1, :] = row[self.plot_indices]
                                self.history_waterfall = np.roll(self.history_waterfall, -1, axis=0)
                                self.history_waterfall[-1, :] = wf_row
                                self.has_new_data = True
                        else:
                            if self.plot_indices_rx2 is None:
                                step = max(1, len(row) // _NUM_SUBCARRIERS_TO_PLOT)
                                self.plot_indices_rx2 = np.arange(0, len(row), step)[:_NUM_SUBCARRIERS_TO_PLOT]
                            with self.lock:
                                self.history_filtered_rx2 = np.roll(self.history_filtered_rx2, -1, axis=0)
                                self.history_filtered_rx2[-1, :] = row[self.plot_indices_rx2]
                                self.history_waterfall = np.roll(self.history_waterfall, -1, axis=0)
                                self.history_waterfall[-1, :] = wf_row
                                self.has_new_data = True

                    if out is not None:
                        s1, s2 = w1.stats(), w2.stats()
                        proto_tag = "BINARY-244B" if (s1["is_binary"] or s2["is_binary"]) else "ASCII-CSV"
                        with self.lock:
                            self.motion_energy = float(out["energy_db2"])
                            self.snr = float(out["snr"])
                            self.rx1_snr = float(out.get("rx1_snr", 0.0))
                            self.rx2_snr = float(out.get("rx2_snr", 0.0))
                            self.baseline_db2 = float(out["baseline_db2"])
                            self.fall_probability = float(out["p_fall"])
                            self.system_state = SystemState(out["state"])
                            self.cal_progress = float(out["cal_progress"])
                            self.verify_progress = float(out["verify_progress"])
                            self.walking_fp_suppressed = self.state_machine.walking_fp_suppressed
                            self.link_mode = str(out["link_mode"])
                            self.protocol_seen = proto_tag
                            self.rate_rx1 = float(s1["rate_hz"])
                            self.rate_rx2 = float(s2["rate_hz"])
                            self.rssi_rx1 = int(s1["rssi"])
                            self.rssi_rx2 = int(s2["rssi"])
                            self.agc_rx1 = int(s1["agc_gain"])
                            self.agc_rx2 = int(s2["agc_gain"])
                            self.fft_rx1 = int(s1["fft_gain"])
                            self.fft_rx2 = int(s2["fft_gain"])
                            self.gain_locked_rx1 = bool(s1["gain_locked"])
                            self.gain_locked_rx2 = bool(s2["gain_locked"])
                            self.glitches_rx1 = int(s1["glitches"])
                            self.glitches_rx2 = int(s2["glitches"])
                            self.packet_rate = max(self.rate_rx1, self.rate_rx2)
                            self.history_p_fall = np.roll(self.history_p_fall, -1)
                            self.history_p_fall[-1] = float(self.fall_probability)
                            self.history_snr = np.roll(self.history_snr, -1)
                            self.history_snr[-1] = float(self.snr)
                            self.has_new_data = True
                        if out["link_mode"] != last_mode:
                            last_mode = out["link_mode"]
                            self._push_log("LINK", f"Topology mode -> {last_mode}")
        except Exception as e:
            logger.error("Dual serial worker error: %s", e)
            self._push_log("ERR", f"Dual serial error: {e}")
        finally:
            w1.stop()
            w2.stop()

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
        self._push_log("LINK", f"Replay loaded: {Path(str(self.replay_path)).name} ({len(data)} frames)")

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
        self._push_log("LINK", "Mock generator started (100 Hz simulated home stream)")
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
# Industrial RF Instrument Dashboard Window
# ═════════════════════════════════════════════════════════════════════════════

_TAG_COLORS = {
    "SYS": "#8C9199",
    "LINK": "#5EEAD4",
    "CAL": "#D4A74A",
    "IMP": "#F59E0B",
    "SUPP": "#4ADE80",
    "ALARM": "#E53935",
    "ESC": "#FF5252",
    "ACK": "#4ADE80",
    "FP": "#5EEAD4",
    "TG": "#5EEAD4",
    "ERR": "#E53935",
}


class UnifiedMonitorWindow(QMainWindow):
    """60 FPS Precision RF Instrument & Fall Monitoring Workstation."""

    def __init__(
        self,
        port: str = _DEFAULT_PORT,
        port2: Optional[str] = None,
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
        self.port = port
        self.port2 = port2
        self._is_dual = bool(port2 and not replay and not mock and not legacy_mode)
        mode_title = (
            f"REPLAY // {Path(replay).name}"
            if replay
            else ("MOCK 100HZ" if mock else (f"DUAL-90° // {port} + {port2}" if port2 else f"LIVE // {port}"))
        )
        self.setWindowTitle(f"SG-106B07 // RF CSI INSTRUMENT MONITOR [{mode_title}]")
        self.resize(1440, 880)
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {PALETTE['bg_chassis']};
            }}
            QWidget {{
                color: {PALETTE['ink_primary']};
                font-family: 'Segoe UI', Arial, sans-serif;
            }}
            QFrame#HeaderBar, QFrame#ToolbarCard, QFrame#KpiCell, QFrame#TapeCard {{
                background-color: {PALETTE['bg_panel']};
                border: 1px solid {PALETTE['border']};
                border-radius: 3px;
            }}
            QPushButton {{
                background-color: {PALETTE['bg_elev']};
                border: 1px solid {PALETTE['border_hi']};
                border-radius: 3px;
                padding: 5px 11px;
                font-family: 'Consolas', monospace;
                font-weight: bold;
                font-size: 11px;
                color: {PALETTE['ink_primary']};
            }}
            QPushButton:hover {{
                background-color: #292F36;
                border-color: {PALETTE['ink_secondary']};
            }}
            QPushButton:pressed {{
                background-color: {PALETTE['bg_well']};
            }}
            QPushButton#btn_ack {{
                background-color: #162B24;
                border-color: #2F7A5D;
                color: {PALETTE['nominal_sage']};
            }}
            QPushButton#btn_ack:hover {{
                background-color: #1E3B31;
            }}
            QPushButton#btn_fp {{
                background-color: #2E1919;
                border-color: #823634;
                color: #F48F8D;
            }}
            QPushButton#btn_fp:hover {{
                background-color: #422222;
            }}
            QTextEdit {{
                background-color: {PALETTE['bg_well']};
                border: 1px solid {PALETTE['border']};
                border-radius: 2px;
                color: {PALETTE['ink_secondary']};
                font-family: 'Consolas', monospace;
                font-size: 10.5px;
            }}
        """)

        pg.setConfigOptions(useOpenGL=False, antialias=False)

        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        # ── 1. Top Instrument Header Bar (54px) ──────────────────────────────
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(54)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(12, 6, 12, 6)
        h_layout.setSpacing(12)

        # Left identity cluster
        self.lbl_led = QLabel("●")
        self.lbl_led.setFixedWidth(16)
        self.lbl_led.setStyleSheet(f"color: {PALETTE['cal_gold']}; font-size: 14px;")
        h_layout.addWidget(self.lbl_led)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        lbl_brand = QLabel("SG-106B07 // WIFI CSI INSTRUMENT")
        lbl_brand.setStyleSheet(f"font-family: Consolas, monospace; font-size: 12px; font-weight: bold; color: {PALETTE['ink_primary']};")
        self.lbl_meta = QLabel("HT40 CH6 · 114 SC · INITIALIZING...")
        self.lbl_meta.setStyleSheet(f"font-family: Consolas, monospace; font-size: 10px; color: {PALETTE['ink_secondary']};")
        title_col.addWidget(lbl_brand)
        title_col.addWidget(self.lbl_meta)
        h_layout.addLayout(title_col)

        h_layout.addStretch(1)

        # Center machined state annunciator badge
        self.annunciator = QFrame()
        self.annunciator.setObjectName("Annunciator")
        self.annunciator.setFixedHeight(36)
        self.annunciator.setMinimumWidth(330)
        ann_layout = QHBoxLayout(self.annunciator)
        ann_layout.setContentsMargins(14, 0, 14, 0)
        self.lbl_state = QLabel("CALIBRATING · 0%")
        self.lbl_state.setAlignment(Qt.AlignCenter)
        self.lbl_state.setStyleSheet(f"border: none; background: transparent; font-family: Consolas, monospace; font-size: 13px; font-weight: bold; color: {PALETTE['cal_gold']};")
        ann_layout.addWidget(self.lbl_state)
        self.annunciator.setStyleSheet(f"QFrame#Annunciator {{ background-color: {PALETTE['bg_well']}; border: 1px solid {PALETTE['cal_gold']}; border-radius: 3px; }}")
        h_layout.addWidget(self.annunciator)

        h_layout.addStretch(1)

        # Right operator pushbuttons (zero emojis + hotkeys)
        self.btn_cal = QPushButton("RE-CAL [R]")
        self.btn_ack = QPushButton("ACK [A]")
        self.btn_ack.setObjectName("btn_ack")
        self.btn_fp = QPushButton("FALSE ALM [F]")
        self.btn_fp.setObjectName("btn_fp")
        self.btn_tg = QPushButton("TG TEST [T]")

        for b in (self.btn_cal, self.btn_ack, self.btn_fp, self.btn_tg):
            h_layout.addWidget(b)

        root_layout.addWidget(header)

        # ── 2. Asymmetric Main Workspace (Left Signal Scopes | Right Telemetry) ─
        body = QHBoxLayout()
        body.setSpacing(8)
        root_layout.addLayout(body, stretch=1)

        # LEFT WORKBENCH (Oscilloscope + 114-SC Waterfall + 15s Risk Timeline)
        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        body.addLayout(left_col, stretch=1)

        self.plot_rx1 = self._create_scope_plot(
            f"CH1 · RX1 ({port}) CAUSAL CSI WAVEFORM (0.5-35 HZ SOS)"
            if self._is_dual
            else "CH1 · CAUSAL CSI WAVEFORM (0.5-35 HZ SOS · 114 HT-LTF)"
        )
        left_col.addWidget(self.plot_rx1, stretch=3)
        self.curves_rx1, self.crest_rx1, self.env_hi_rx1, self.env_lo_rx1 = self._attach_phosphor_traces(
            self.plot_rx1, PALETTE["ch1_phosphor"]
        )

        self.plot_rx2: Optional[pg.PlotWidget] = None
        self.curves_rx2: list[Any] = []
        self.crest_rx2 = None
        self.env_hi_rx2 = None
        self.env_lo_rx2 = None
        if self._is_dual:
            self.plot_rx2 = self._create_scope_plot(
                f"CH2 · RX2 ({port2}) ORTHOGONAL CSI WAVEFORM (0.5-35 HZ SOS)"
            )
            left_col.addWidget(self.plot_rx2, stretch=3)
            self.curves_rx2, self.crest_rx2, self.env_hi_rx2, self.env_lo_rx2 = self._attach_phosphor_traces(
                self.plot_rx2, PALETTE["ch2_amber"]
            )

        # 114-Subcarrier HT-LTF Waterfall Spectrogram
        wf_title = (
            "HT-LTF 114-CARRIER WATERFALL · MAX(|RX1|, |RX2|) PERTURBATION [dB]"
            if self._is_dual
            else "HT-LTF 114-CARRIER WATERFALL · |CSI| PERTURBATION [dB]"
        )
        self.waterfall_plot = self._create_well_plot(wf_title)
        self.waterfall_plot.setLabel("left", "Subcarrier", units="k")
        self.waterfall_plot.setXRange(0, _HISTORY_LEN, padding=0)
        self.waterfall_plot.setYRange(0, HT40_OCCUPIED_ENTRIES, padding=0)
        self.waterfall_img = pg.ImageItem()
        self.waterfall_img.setLookupTable(build_rf_waterfall_lut())
        self.waterfall_img.setLevels([0.0, 5.5])
        self.waterfall_plot.addItem(self.waterfall_img)
        left_col.addWidget(self.waterfall_plot, stretch=2)

        # 15-Second Risk & SNR Timeline
        self.timeline_plot = self._create_well_plot("15S RISK & SNR TIMELINE · FALL PROB [%] vs SNR")
        self.timeline_plot.setFixedHeight(128)
        self.timeline_plot.setLabel("left", "Risk", units="%")
        self.timeline_plot.setLabel("bottom", "History Window (-15.0s -> Now)")
        self.timeline_plot.setXRange(-15.0, 0.0, padding=0.01)
        self.timeline_plot.setYRange(0.0, 105.0, padding=0)
        self.tl_snr_curve = self.timeline_plot.plot(
            pen=pg.mkPen(QColor(94, 234, 212, 130), width=1.1),
            fillLevel=0.0,
            brush=pg.mkBrush(94, 234, 212, 26),
        )
        self.tl_prob_curve = self.timeline_plot.plot(
            pen=pg.mkPen(PALETTE["alarm_vermilion"], width=1.8),
        )
        self.tl_thr_line = pg.InfiniteLine(
            pos=60.0,
            angle=0,
            pen=pg.mkPen(PALETTE["warn_amber"], width=1.0, style=Qt.DashLine),
        )
        self.timeline_plot.addItem(self.tl_thr_line)
        left_col.addWidget(self.timeline_plot)

        # RIGHT TACTICAL TELEMETRY RAIL (Fixed 422px)
        right_col = QVBoxLayout()
        right_col.setSpacing(8)
        right_wrap = QWidget()
        right_wrap.setFixedWidth(422)
        right_wrap.setLayout(right_col)
        body.addWidget(right_wrap)

        # 1. Bistatic RF Geometry Map
        self.rf_map = BistaticRFMapWidget()
        right_col.addWidget(self.rf_map)

        # 2. Compact 2x2 KPI Readout Grid
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(6)
        self.kpi_snr_val, self.kpi_snr_sub = self._make_kpi_cell(kpi_grid, 0, 0, "ROOM-REL SNR")
        self.kpi_risk_val, self.kpi_risk_sub = self._make_kpi_cell(kpi_grid, 0, 1, "FALL PROBABILITY")
        self.kpi_bg_val, self.kpi_bg_sub = self._make_kpi_cell(kpi_grid, 1, 0, "ADAPTIVE BASELINE")
        self.kpi_blk_val, self.kpi_blk_sub = self._make_kpi_cell(kpi_grid, 1, 1, "WALK FPs BLOCKED")
        right_col.addLayout(kpi_grid)

        # 3. Machined Segmented LED Meters
        self.meter_snr = SegmentedMeterWidget(
            title="SNR METER (114 HT-LTF)",
            max_val=60.0,
            threshold_val=14.0,
            log_scale=True,
            scale_ticks=[(0.0, "0x"), (4.0, "4x"), (14.0, "14x"), (30.0, "30x"), (60.0, "60x")],
        )
        right_col.addWidget(self.meter_snr)

        # ── Start Worker & Wire Controls ─────────────────────────────────────
        self.worker = UnifiedWorker(
            port=port,
            port2=port2,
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

        thr_pct = self.worker.eff_threshold * 100.0
        self.tl_thr_line.setPos(thr_pct)
        self.meter_prob = SegmentedMeterWidget(
            title="HYBRID INFERENCE RISK",
            max_val=100.0,
            threshold_val=thr_pct,
            log_scale=False,
            scale_ticks=[(0.0, "0%"), (30.0, "30%"), (thr_pct, f"{thr_pct:.0f}%"), (100.0, "100%")],
        )
        right_col.addWidget(self.meter_prob)

        # 4. 4-Stage FSM Hardware Sequencer
        self.fsm_ribbon = FSMStageRibbonWidget()
        right_col.addWidget(self.fsm_ribbon)

        # 5. Structured Event Telemetry Tape
        tape_card = QFrame()
        tape_card.setObjectName("TapeCard")
        tape_layout = QVBoxLayout(tape_card)
        tape_layout.setContentsMargins(8, 6, 8, 8)
        tape_layout.setSpacing(4)
        lbl_tape = QLabel("EVENT & TELEMETRY TAPE")
        lbl_tape.setStyleSheet(f"font-family: Consolas, monospace; font-size: 8.5pt; font-weight: bold; color: {PALETTE['ink_secondary']};")
        tape_layout.addWidget(lbl_tape)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        tape_layout.addWidget(self.log_text)
        right_col.addWidget(tape_card, stretch=1)

        # Buttons & Shortcuts
        self.btn_ack.clicked.connect(lambda: self.worker.acknowledge_or_cancel(is_false_alarm=False, source="gui"))
        self.btn_fp.clicked.connect(lambda: self.worker.acknowledge_or_cancel(is_false_alarm=True, source="gui"))
        self.btn_cal.clicked.connect(self.worker.trigger_recalibration)
        self.btn_tg.clicked.connect(self.worker.send_test_telegram)

        QShortcut(QKeySequence("R"), self, self.worker.trigger_recalibration)
        QShortcut(QKeySequence("A"), self, lambda: self.worker.acknowledge_or_cancel(is_false_alarm=False, source="hotkey"))
        QShortcut(QKeySequence("F"), self, lambda: self.worker.acknowledge_or_cancel(is_false_alarm=True, source="hotkey"))
        QShortcut(QKeySequence("T"), self, self.worker.send_test_telegram)

        self.worker.start()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_ui)
        self.timer.start(16)
        self._tl_x = np.linspace(-15.0, 0.0, _TIMELINE_LEN)
        self._wf_levels_max = 5.5

    def _create_well_plot(self, title: str) -> pg.PlotWidget:
        pw = pg.PlotWidget()
        pw.setBackground(PALETTE["bg_well"])
        pw.setTitle(title, color=PALETTE["ink_secondary"], size="8.5pt")
        pw.showGrid(x=True, y=True, alpha=0.14)
        pw.setMouseEnabled(x=False, y=False)
        pw.hideButtons()
        axis_pen = pg.mkPen(PALETTE["border"], width=1)
        tick_font = QFont("Consolas", 8)
        for ax_name in ("bottom", "left"):
            ax = pw.getAxis(ax_name)
            ax.setPen(axis_pen)
            ax.setTextPen(PALETTE["ink_dim"])
            ax.setStyle(tickFont=tick_font)
        return pw

    def _create_scope_plot(self, title: str) -> pg.PlotWidget:
        pw = self._create_well_plot(title)
        pw.setLabel("left", "Amp", units="dB")
        pw.setXRange(0, _HISTORY_LEN, padding=0)
        pw.setYRange(-6.5, 6.5, padding=0.05)
        pw.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#1F242B", width=1.0)))
        return pw

    def _attach_phosphor_traces(self, pw: pg.PlotWidget, color_hex: str) -> tuple[list[Any], Any, Any, Any]:
        c = QColor(color_hex)
        wisp_pen = pg.mkPen(QColor(c.red(), c.green(), c.blue(), 68), width=1.0)
        wisps = [pw.plot(pen=wisp_pen) for _ in range(7)]
        env_pen = pg.mkPen(QColor(c.red(), c.green(), c.blue(), 125), width=1.0, style=Qt.DashLine)
        env_hi = pw.plot(pen=env_pen)
        env_lo = pw.plot(pen=env_pen)
        crest = pw.plot(pen=pg.mkPen(color_hex, width=2.0))
        return wisps, crest, env_hi, env_lo

    def _make_kpi_cell(self, grid: QGridLayout, row: int, col: int, label: str) -> tuple[QLabel, QLabel]:
        cell = QFrame()
        cell.setObjectName("KpiCell")
        v = QVBoxLayout(cell)
        v.setContentsMargins(10, 6, 10, 6)
        v.setSpacing(1)
        lbl_t = QLabel(label)
        lbl_t.setStyleSheet(f"font-family: Consolas, monospace; font-size: 9px; font-weight: bold; color: {PALETTE['ink_secondary']};")
        lbl_v = QLabel("--")
        lbl_v.setStyleSheet(f"font-family: Consolas, monospace; font-size: 16px; font-weight: bold; color: {PALETTE['ink_primary']};")
        lbl_s = QLabel("waiting stream")
        lbl_s.setStyleSheet(f"font-family: Consolas, monospace; font-size: 9.5px; color: {PALETTE['ink_dim']};")
        v.addWidget(lbl_t)
        v.addWidget(lbl_v)
        v.addWidget(lbl_s)
        grid.addWidget(cell, row, col)
        return lbl_v, lbl_s

    def _format_log_html(self, tag: str, ts: str, msg: str) -> str:
        tcol = _TAG_COLORS.get(tag, PALETTE["ink_secondary"])
        return (
            f'<span style="color:{PALETTE["ink_dim"]};">[{html.escape(ts)}]</span> '
            f'<span style="color:{tcol}; font-weight:bold;">[{html.escape(tag)}]</span> '
            f'<span style="color:{PALETTE["ink_primary"]};">{html.escape(msg)}</span>'
        )

    def _paint_scope(self, data: np.ndarray, wisps: list[Any], crest: Any, env_hi: Any, env_lo: Any) -> None:
        n_w = min(len(wisps), data.shape[1])
        step = max(1, data.shape[1] // n_w)
        for i in range(n_w):
            wisps[i].setData(data[:, (i * step) % data.shape[1]])
        mean_trace = np.mean(data, axis=1) * 1.35
        rms_env = np.sqrt(np.mean(data ** 2, axis=1))
        crest.setData(mean_trace)
        env_hi.setData(rms_env)
        env_lo.setData(-rms_env)

    def update_ui(self) -> None:
        if not self.worker.has_new_data:
            return

        with self.worker.lock:
            data = self.worker.history_filtered.copy()
            data_rx2 = self.worker.history_filtered_rx2.copy() if self.curves_rx2 else None
            wf = self.worker.history_waterfall.copy()
            hist_p = self.worker.history_p_fall.copy()
            hist_snr = self.worker.history_snr.copy()
            energy = self.worker.motion_energy
            snr = self.worker.snr
            rx1_snr = self.worker.rx1_snr
            rx2_snr = self.worker.rx2_snr
            bg = self.worker.baseline_db2
            rate1 = self.worker.rate_rx1
            rate2 = self.worker.rate_rx2
            rssi1 = self.worker.rssi_rx1
            rssi2 = self.worker.rssi_rx2
            agc1 = self.worker.agc_rx1
            agc2 = self.worker.agc_rx2
            fft1 = self.worker.fft_rx1
            fft2 = self.worker.fft_rx2
            lock1 = self.worker.gain_locked_rx1
            lock2 = self.worker.gain_locked_rx2
            lmode = self.worker.link_mode
            p_fall = self.worker.fall_probability
            peak_p = self.worker.last_impact_p_fall
            peak_snr = self.worker.last_impact_snr
            st = self.worker.system_state
            cal_p = self.worker.cal_progress
            ver_p = self.worker.verify_progress
            walk_sup = self.worker.walking_fp_suppressed
            proto = self.worker.protocol_seen
            logs = list(self.worker.pending_logs)
            self.worker.pending_logs.clear()
            self.worker.has_new_data = False

        for tag, ts, msg in logs:
            self.log_text.append(self._format_log_html(tag, ts, msg))

        tg_state = "TG:ON" if (self.worker.telegram and self.worker.telegram.configured) else "TG:OFF"
        self.lbl_meta.setText(
            f"HT40 CH6 · 114 SC · {lmode} · {proto} · {self.worker.model_label} · {tg_state}"
        )

        # Header annunciator styling
        st_name = st.value
        if st == SystemState.CALIBRATING:
            col = PALETTE["cal_gold"]
            ann_bg = PALETTE["bg_well"]
            ann_txt = f"CALIBRATING ROOM · {cal_p * 100:.0f}%"
        elif st in (SystemState.FALL_CONFIRMED, SystemState.FALL_ESCALATED):
            col = PALETTE["alarm_vermilion"]
            ann_bg = "#2B1212"
            pk_disp = max(p_fall, peak_p) * 100.0
            prefix = "LONG-LIE ESCALATED" if st == SystemState.FALL_ESCALATED else "FALL CONFIRMED"
            ann_txt = f"{prefix} · PEAK {pk_disp:.1f}%"
        elif st == SystemState.IMPACT_VERIFYING:
            col = PALETTE["warn_amber"]
            ann_bg = "#261B0D"
            pk_disp = max(p_fall, peak_p) * 100.0
            ann_txt = f"VERIFYING IMMOBILITY · {ver_p * 100:.0f}% (PEAK {pk_disp:.0f}%)"
        elif st == SystemState.ACTIVE:
            col = PALETTE["ch1_phosphor"]
            ann_bg = "#0E1F1E"
            ann_txt = f"ACTIVE MOTION · SNR {snr:.1f}x"
        elif st == SystemState.ACKNOWLEDGED:
            col = PALETTE["nominal_sage"]
            ann_bg = "#122118"
            ann_txt = "ACKNOWLEDGED · COOLDOWN"
        else:
            col = PALETTE["nominal_sage"]
            ann_bg = "#101C16"
            ann_txt = f"NOMINAL · IDLE ({snr:.1f}x)"

        self.lbl_led.setStyleSheet(f"color: {col}; font-size: 14px;")
        self.lbl_state.setText(ann_txt)
        self.lbl_state.setStyleSheet(f"border: none; background: transparent; font-family: Consolas, monospace; font-size: 13px; font-weight: bold; color: {col};")
        self.annunciator.setStyleSheet(f"QFrame#Annunciator {{ background-color: {ann_bg}; border: 1px solid {col}; border-radius: 3px; }}")

        # KPI Cells
        snr_col = PALETTE["alarm_vermilion"] if snr >= 14.0 else (PALETTE["ch1_phosphor"] if snr >= 2.6 else PALETTE["nominal_sage"])
        self.kpi_snr_val.setText(f"{snr:.1f}x")
        self.kpi_snr_val.setStyleSheet(f"font-family: Consolas, monospace; font-size: 16px; font-weight: bold; color: {snr_col};")
        self.kpi_snr_sub.setText(f"{energy:.2f} dB^2 instant")

        latched = st in (SystemState.IMPACT_VERIFYING, SystemState.FALL_CONFIRMED, SystemState.FALL_ESCALATED)
        risk_val = max(p_fall, peak_p) if latched else p_fall
        risk_col = PALETTE["alarm_vermilion"] if risk_val >= self.worker.eff_threshold else (
            PALETTE["warn_amber"] if risk_val >= self.worker.eff_threshold * 0.6 else PALETTE["nominal_sage"]
        )
        self.kpi_risk_val.setText(f"{risk_val * 100:.1f}%")
        self.kpi_risk_val.setStyleSheet(f"font-family: Consolas, monospace; font-size: 16px; font-weight: bold; color: {risk_col};")
        self.kpi_risk_sub.setText(f"tail {p_fall * 100:.1f}% | thr {self.worker.eff_threshold * 100:.0f}%" if latched else f"threshold {self.worker.eff_threshold * 100:.0f}%")

        self.kpi_bg_val.setText(f"{bg:.3f}")
        self.kpi_bg_sub.setText("dB^2 noise floor")

        self.kpi_blk_val.setText(f"{walk_sup}")
        self.kpi_blk_val.setStyleSheet(
            f"font-family: Consolas, monospace; font-size: 16px; font-weight: bold; "
            f"color: {PALETTE['ch1_phosphor'] if walk_sup > 0 else PALETTE['ink_primary']};"
        )
        self.kpi_blk_sub.setText("long-lie rejected")

        # Meters, RF Map & Stage Sequencer
        self.meter_snr.set_value(snr, f"{snr:.1f}x ({energy:.2f} dB^2)", accent_hex=snr_col)
        prob_readout = (
            f"PEAK {risk_val * 100:.1f}% (tail {p_fall * 100:.1f}%)"
            if (latched and peak_p > p_fall + 0.05)
            else f"{risk_val * 100:.1f}%"
        )
        self.meter_prob.set_value(risk_val * 100.0, prob_readout, accent_hex=risk_col)

        self.fsm_ribbon.set_state(st_name, cal_p, ver_p)
        self.rf_map.update_telemetry(
            dual_mode=self._is_dual,
            link_mode=lmode,
            protocol=proto,
            port1=self.port,
            port2=self.port2,
            rx1_snr=rx1_snr,
            rx2_snr=rx2_snr,
            rate1=rate1,
            rate2=rate2,
            rssi1=rssi1,
            rssi2=rssi2,
            agc1=agc1,
            agc2=agc2,
            fft1=fft1,
            fft2=fft2,
            lock1=lock1,
            lock2=lock2,
            state_name=st_name,
        )

        # Oscilloscope Traces, Waterfall & Timeline
        self._paint_scope(data, self.curves_rx1, self.crest_rx1, self.env_hi_rx1, self.env_lo_rx1)
        if data_rx2 is not None and self.crest_rx2 is not None:
            self._paint_scope(data_rx2, self.curves_rx2, self.crest_rx2, self.env_hi_rx2, self.env_lo_rx2)

        self.waterfall_img.setImage(wf, autoLevels=False)
        self.tl_prob_curve.setData(self._tl_x, np.clip(hist_p * 100.0, 0.0, 100.0))
        self.tl_snr_curve.setData(self._tl_x, np.clip(hist_snr * 1.5, 0.0, 100.0))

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
    parser.add_argument("--port2", type=str, default=None, help="Optional 2nd Receiver COM port for Dual-Link 90-deg mode")
    parser.add_argument("--dual", action="store_true", help="Enable Dual-Link mode from config_dual.yaml")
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
    port = args.port
    port2 = args.port2
    if args.dual and port2 is None:
        dual_cfg = _load_config(_PROJECT_ROOT / "config_dual.yaml")
        dual_ports = dual_cfg.get("dual", {}).get("ports", [])
        if len(dual_ports) >= 2:
            if port == _DEFAULT_PORT:
                port = dual_ports[0]
            port2 = dual_ports[1]

    app = QApplication.instance() or QApplication(sys.argv)
    win = UnifiedMonitorWindow(
        port=port,
        port2=port2,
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
