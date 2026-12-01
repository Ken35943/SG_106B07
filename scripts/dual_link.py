#!/usr/bin/env python3
"""
dual_link.py — Dual-Port CSI Ingestion with Tx-ID Aligned Synchronization
==========================================================================
Connects concurrently to two ESP32-S3 receiver nodes (e.g. COM3 & COM11).
Synchronizes packets using the Tx-generated sequence ID (`pkt_id`) across links.
Supports offline fusion, gap interpolation, and independent clock reconstruction.

PERFORMANCE ARCHITECTURE (v2 — zero-lag rewrite):
- Each link ingests on its own thread into a bounded deque (never blocks).
- Serial backlog is purged aggressively so latency can never accumulate.
- Visualization reads each link INDEPENDENTLY via lock-free-ish latest
  snapshots + preallocated ring buffers: Link 1 NEVER freezes because
  Link 2 dropped a packet in the air.
- Tx-ID fusion (`DualCSIReader.read_fused` / `read_available`) is used ONLY
  where frame alignment is actually required (offline fusion, future
  dual-link inference) — never on the visualization hot path.
"""

from __future__ import annotations
import collections
import itertools
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPTS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_SCRIPTS_DIR))
sys.path.insert(0, str(_PROJECT_ROOT / "model"))

from parse_csi import CSIDataReader, extract_amplitude_phase
from csi_dsp import (
    AGCFaultGuard,  # canonical implementation (re-exported for compatibility)
    CausalSOSFilter,
    HT40_OCCUPIED_ENTRIES,
    HT40_TOTAL_ENTRIES,
    StreamingHampel,
    StreamingResampler,
    design_bandpass_sos,
    select_subcarriers,
)
from fall_state_machine import FallStateMachine, RoomCalibrator, StateEvent, SystemState
from notifier import AlertPayload, NotificationManager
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

logger = logging.getLogger(__name__)

_SERIAL_TIMEOUT_S = 1.0
# Purge the OS serial buffer once it holds more than this many bytes.
# One full HT40 CSI line is ~1.5–1.9 kB, so 32 kB ≈ 18 stale frames
# (≈0.3 s of staleness at 60 Hz). Purging keeps displayed data fresh
# instead of replaying ancient backlog.
#
# NOTE — chronic oversubscription: at 921600 baud the link carries
# ≈92 kB/s, i.e. ~50–63 full CSI lines/s, while the Tx broadcasts at
# 100 Hz (≈150–185 kB/s). Backlog is therefore STRUCTURAL, not a bug:
# the purge policy only decides between live-with-drops (small thresh)
# and delayed-but-complete (large thresh). The real fix is to switch to
# the binary UART firmware (firmware/esp32s3_csi_rx_binary) which shrinks
# each frame to 244 bytes (>350 Hz capacity at 921,600 baud).
_DEFAULT_PURGE_THRESH_BYTES = 32768


@dataclass
class LinkPacket:
    pkt_id: int          # Monotonic unwrapped Tx frame sequence ID across receivers
    t_us: float          # THIS link's local microsecond clock (wrap-corrected)
    amp: np.ndarray      # (190,) or (114,) raw amplitude vector
    gain_ok: bool = True  # False = AGC gain-glitch frame (see AGCFaultGuard)
    rssi: int = 0
    agc_gain: Optional[int] = None
    fft_gain: Optional[int] = None
    gain_locked: bool = False
    is_binary: bool = False
    raw_pkt_id: int = -1
    rx_monotonic: float = 0.0


class LinkWorker(threading.Thread):
    """Worker thread that owns a single serial port and pushes packets into a bounded deque.

    Never blocks the consumer: the deque is keep-latest (oldest dropped first,
    counted in ``dropped``), and serial backlog is purged so a slow consumer
    sees fresh data instead of an ever-growing delay.
    """

    def __init__(
        self,
        name: str,
        port: str,
        baud: int = 921600,
        max_q: int = 2048,
        purge_backlog: bool = True,
        purge_thresh_bytes: int = _DEFAULT_PURGE_THRESH_BYTES,
        protocol: str = "auto",
        auto_reconnect: bool = True,
    ):
        super().__init__(daemon=True, name=f"LinkWorker-{name}")
        self.name = name
        self.port = port
        self.baud = baud
        self.max_q = max_q
        self.purge_backlog = purge_backlog
        self.purge_thresh_bytes = purge_thresh_bytes
        self.protocol = protocol
        self.auto_reconnect = auto_reconnect
        self.q: collections.deque[LinkPacket] = collections.deque(maxlen=max_q)
        self.lock = threading.Lock()
        self.running = True
        self.dropped = 0
        self.purges = 0
        self.t_us = 0.0
        self._prev_raw = None
        self._prev_raw_id: Optional[int] = None
        self._unwrapped_id: int = 0
        self._last_good_amp: Optional[np.ndarray] = None
        self.total_packets = 0
        self.glitches = 0
        self._guard = AGCFaultGuard()
        # Live stats (updated under lock, cheap 1 s window accounting)
        self.rate_hz = 0.0
        self.last_id = -1
        self.last_raw_id = -1
        self.last_rssi = 0
        self.last_agc_gain: Optional[int] = None
        self.last_fft_gain: Optional[int] = None
        self.last_gain_locked = False
        self.last_is_binary = False
        self.last_rx_monotonic = 0.0
        self._latest_amp: Optional[np.ndarray] = None
        self._win_count = 0
        self._win_t0 = time.monotonic()

    def _unwrap_pkt_id(self, raw_id: int, is_binary: bool) -> int:
        """Unwrap 16-bit Tx beacon sequence numbers cleanly across 65535 -> 0."""
        if not is_binary or raw_id < 0 or raw_id > 65535:
            return raw_id
        if self._prev_raw_id is None:
            self._unwrapped_id = raw_id
        else:
            delta = raw_id - self._prev_raw_id
            if delta < -32768:
                delta += 65536
            elif delta > 32768:
                delta -= 65536
            if delta < -1024:
                self._unwrapped_id += 1
            else:
                self._unwrapped_id += delta
        self._prev_raw_id = raw_id
        return int(self._unwrapped_id)

    def run(self) -> None:
        logger.info("[%s] Opening serial port %s @ %d baud (protocol=%s)...",
                    self.name, self.port, self.baud, self.protocol)
        try:
            with CSIDataReader(
                port=self.port,
                baud_rate=self.baud,
                protocol=self.protocol,  # type: ignore[arg-type]
                auto_reconnect=self.auto_reconnect,
            ) as reader:
                if reader._serial:
                    reader._serial.reset_input_buffer()

                while self.running:
                    # ── Aggressive backlog purge: stale bytes are latency. ──
                    ser = reader._serial
                    if self.purge_backlog and ser is not None:
                        try:
                            if ser.in_waiting > self.purge_thresh_bytes:
                                ser.reset_input_buffer()
                                reader._rx_buf.clear()
                                self.purges += 1
                        except Exception:
                            pass  # port disappearing mid-read is handled below

                    pkt = reader.read_one()  # blocks ≤ serial timeout (1 s)
                    if pkt is None:
                        continue

                    is_bin = bool(pkt.get("is_binary", False))
                    amp, _ = extract_amplitude_phase(pkt.get("raw_data", []), is_binary=is_bin)
                    if amp.size == 0:
                        continue

                    # Local timestamp wrap handling (32-bit uint)
                    raw_ts = pkt.get("local_timestamp")
                    if isinstance(raw_ts, int):
                        if self._prev_raw is None:
                            self._prev_raw = raw_ts
                        else:
                            d = raw_ts - self._prev_raw
                            if d < 0:
                                d += 2 ** 32
                            if 0 < d < 2 ** 31:
                                self.t_us += d
                                self._prev_raw = raw_ts
                    else:
                        self.t_us += 10_000.0

                    raw_id = int(pkt.get("id", -1))
                    pkt_id = self._unwrap_pkt_id(raw_id, is_bin)
                    agc_gain = pkt.get("agc_gain")
                    fft_gain = pkt.get("fft_gain")
                    rssi = int(pkt.get("rssi", 0))
                    gain_locked = bool(pkt.get("gain_locked", False))

                    # AGC gain-glitch tag: common-mode multiplicative spike
                    # from firmware gain compensation (see AGCFaultGuard).
                    gain_ok, _ratio = self._guard.check(amp, agc_gain=agc_gain)
                    if not gain_ok:
                        self.glitches += 1
                        if self._last_good_amp is not None and self._last_good_amp.shape == amp.shape:
                            amp = self._last_good_amp.copy()
                    else:
                        self._last_good_amp = amp.copy()

                    now_m = time.monotonic()
                    with self.lock:
                        if len(self.q) == self.q.maxlen:
                            self.dropped += 1
                            self.q.popleft()
                        self.q.append(LinkPacket(
                            pkt_id=pkt_id,
                            t_us=self.t_us,
                            amp=amp,
                            gain_ok=gain_ok,
                            rssi=rssi,
                            agc_gain=agc_gain,
                            fft_gain=fft_gain,
                            gain_locked=gain_locked,
                            is_binary=is_bin,
                            raw_pkt_id=raw_id,
                            rx_monotonic=now_m,
                        ))
                        self.total_packets += 1
                        self.last_id = pkt_id
                        self.last_raw_id = raw_id
                        self.last_rssi = rssi
                        self.last_agc_gain = agc_gain
                        self.last_fft_gain = fft_gain
                        self.last_gain_locked = gain_locked
                        self.last_is_binary = is_bin
                        self.last_rx_monotonic = now_m
                        self._latest_amp = amp
                        self._win_count += 1
                        if now_m - self._win_t0 >= 1.0:
                            self.rate_hz = self._win_count / (now_m - self._win_t0)
                            self._win_count = 0
                            self._win_t0 = now_m

        except Exception as e:
            logger.error("[%s] Serial reader error on %s: %s", self.name, self.port, e)
        finally:
            self.running = False
            logger.info("[%s] Stopped. Total packets read: %d (dropped: %d, purges: %d, gain-glitches: %d)",
                        self.name, self.total_packets, self.dropped, self.purges, self.glitches)

    def drain(self) -> list[LinkPacket]:
        """Take all queued packets (single lock acquisition)."""
        with self.lock:
            if not self.q:
                return []
            out = list(self.q)
            self.q.clear()
        return out

    def read_latest(self) -> Optional[tuple[int, float, np.ndarray]]:
        """Newest packet snapshot without fusion gating: (id, t_us, amp copy)."""
        with self.lock:
            if self._latest_amp is None:
                return None
            return self.last_id, self.t_us, self._latest_amp.copy()

    def stats(self) -> dict:
        now_m = time.monotonic()
        with self.lock:
            stale = self.last_rx_monotonic > 0.0 and (now_m - self.last_rx_monotonic) > 2.0
            return {
                "name": self.name,
                "port": self.port,
                "rate_hz": 0.0 if stale else self.rate_hz,
                "total": self.total_packets,
                "dropped": self.dropped,
                "purges": self.purges,
                "glitches": self.glitches,
                "last_id": self.last_id,
                "raw_id": self.last_raw_id,
                "rssi": self.last_rssi,
                "agc_gain": self.last_agc_gain,
                "fft_gain": self.last_fft_gain,
                "gain_locked": self.last_gain_locked,
                "is_binary": self.last_is_binary,
                "last_rx_age_s": (now_m - self.last_rx_monotonic) if self.last_rx_monotonic > 0.0 else None,
                "alive": self.running,
            }

    def stop(self) -> None:
        self.running = False
        # readline() can block up to the serial timeout; allow margin.
        self.join(timeout=_SERIAL_TIMEOUT_S + 1.5)


class RingBuffer:
    """Preallocated single-producer/single-consumer ring buffer (NumPy).

    ``push`` writes one row in place — zero allocations on the hot path.
    ``snapshot`` returns a chronological copy (one allocation per GUI frame,
    ~6 kB for 200×8 float32 — negligible).
    """

    def __init__(self, capacity: int, n_channels: int, dtype=np.float32):
        self.capacity = int(capacity)
        self.n_channels = int(n_channels)
        self.buf = np.zeros((self.capacity, self.n_channels), dtype=dtype)
        self.lock = threading.Lock()
        self.head = 0          # next write position
        self.count = 0         # rows ever written (saturates at capacity for fullness check)

    def push(self, row: np.ndarray) -> None:
        with self.lock:
            self.buf[self.head] = row  # in-place, casts to dtype
            self.head = (self.head + 1) % self.capacity
            self.count += 1

    def snapshot(self) -> np.ndarray:
        """Chronological (oldest → newest) copy of the full window."""
        with self.lock:
            if self.count < self.capacity:
                out = self.buf.copy()
            else:
                out = np.empty_like(self.buf)
                h = self.head
                out[: self.capacity - h] = self.buf[h:]
                out[self.capacity - h :] = self.buf[:h]
        return out

    @property
    def filled(self) -> int:
        with self.lock:
            return min(self.count, self.capacity)


class DualCSIReader:
    """Fuses two links into synchronized (t_seconds, [amp_A, amp_B]) frames aligned by Tx ID.

    Fusion is STRICTLY opt-in: use ``read_fused``/``read_available`` only where
    frame alignment is required (offline fusion, dual-link inference). For
    visualization, read each link independently via ``read_latest`` so one
    link's air drops can never stall the other.
    """

    def __init__(
        self,
        ports: tuple[str, str],
        baud: int = 921600,
        max_lag_ids: int = 40,
        max_gap: int = 20,
        protocol: str = "auto",
        auto_reconnect: bool = True,
    ):
        self.ports = ports
        self.baud = baud
        self.max_lag_ids = max_lag_ids
        self.max_gap = max_gap
        self.protocol = protocol
        self.auto_reconnect = auto_reconnect
        self.workers = [
            LinkWorker(
                f"rx{i+1}",
                p,
                baud=baud,
                protocol=protocol,
                auto_reconnect=auto_reconnect,
            )
            for i, p in enumerate(ports)
        ]
        self._buf: dict[int, dict] = {}
        self._next_emit_id: Optional[int] = None
        self._last_t_us: Optional[float] = None

    def open(self) -> None:
        for w in self.workers:
            w.start()

    def close(self) -> None:
        for w in self.workers:
            w.stop()

    def __enter__(self) -> DualCSIReader:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ── Decoupled per-link access (visualization hot path) ──────────────
    def read_latest(self, link: int) -> Optional[tuple[int, float, np.ndarray]]:
        """Newest packet of link 0/1 with NO fusion gating."""
        return self.workers[link].read_latest()

    def link_stats(self) -> list[dict]:
        return [w.stats() for w in self.workers]

    # ── Tx-ID fusion (offline / inference path) ──────────────────────────
    def _interp(self, link: str, k: int, k1: int, k2: int) -> tuple[np.ndarray, bool]:
        x1, x2 = self._buf[k1][link][1], self._buf[k2][link][1]
        w1, w2 = (k2 - k) / (k2 - k1), (k - k1) / (k2 - k1)
        return w1 * x1 + w2 * x2, True

    def _ingest(self) -> None:
        """Drain both workers into the fusion buffer (single pass, bounded)."""
        for w in self.workers:
            link_key = "A" if w.name == "rx1" else "B"
            for p in w.drain():
                self._buf.setdefault(p.pkt_id, {})[link_key] = (p.t_us, p.amp.astype(np.float64))
        # Hard bound: a dead link must never grow this dict without limit.
        over = len(self._buf) - self.max_lag_ids * 4
        if over > 0:
            for old in sorted(self._buf)[:over]:
                del self._buf[old]
            if self._next_emit_id is not None and self._buf:
                self._next_emit_id = max(self._next_emit_id, min(self._buf))

    def _emit_one(self) -> Optional[tuple[float, np.ndarray]]:
        """Pop the smallest common ID and purge everything older. No sleeping."""
        if not self._buf:
            return None
        # Smallest ID present on BOTH links.
        eid = None
        for i in sorted(self._buf):
            e = self._buf[i]
            if "A" in e and "B" in e:
                eid = i
                break
        if eid is None:
            return None
        entry = self._buf.pop(eid)
        # Purge stale single-link entries older than the emitted ID. IDs from
        # one Tx are monotonic per link, so these can never match in future.
        for si in [i for i in self._buf if i < eid]:
            del self._buf[si]
        if self._last_t_us is not None and entry["A"][0] < self._last_t_us:
            return None  # out-of-order stamp guard (strictly less: equal stamps
        # legitimately occur with coarse/broken clocks and must still emit —
        # id-keyed dict entries are unique per emission by construction)
        amp_a, amp_b = entry["A"][1], entry["B"][1]
        if amp_a.shape != amp_b.shape:
            # Handle mixed ASCII (190) / Binary (114) receivers cleanly
            cols_a, _ = select_subcarriers(amp_a[None, :])
            cols_b, _ = select_subcarriers(amp_b[None, :])
            amp_a, amp_b = amp_a[cols_a], amp_b[cols_b]
        self._last_t_us = entry["A"][0]
        return entry["A"][0] / 1e6, np.stack([amp_a, amp_b])

    def read_available(self, max_frames: int = 256) -> list[tuple[float, np.ndarray]]:
        """Emit ALL currently-fused frames (no waiting, no sleeping)."""
        self._ingest()
        out: list[tuple[float, np.ndarray]] = []
        while len(out) < max_frames:
            f = self._emit_one()
            if f is None:
                break
            out.append(f)
        return out

    def read_fused(self, timeout: float = 0.0) -> Optional[tuple[float, np.ndarray]]:
        """Return ONE fused frame (t_seconds_linkA, fused_amp (2, 190)).

        Non-blocking by default (``timeout=0``): ingests once and returns
        immediately. Only waits up to ``timeout`` seconds when the caller
        explicitly needs a blocking read (e.g. offline drains).
        """
        self._ingest()
        f = self._emit_one()
        if f is not None or timeout <= 0:
            return f
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(0.002)
            self._ingest()
            f = self._emit_one()
            if f is not None:
                return f
        return None


# ═════════════════════════════════════════════════════════════════════════════
# Option 3A: Decision-Level + Physics-Gated Dual-Link Fall Detection Engine
# ═════════════════════════════════════════════════════════════════════════════


class _DualLinkBranch:
    """Independent causal DSP + RoomCalibrator branch for one receiver link."""

    def __init__(
        self,
        name: str,
        fs: float,
        bp_low: float,
        bp_high: float,
        bp_order: int,
        hampel_window: int,
        hampel_threshold: float,
        window_samples: int,
        stride: int,
        calibration_seconds: float,
        ema_alpha: float,
        profile_path: Optional[Path],
        initial_baseline: Optional[RoomBaseline],
    ) -> None:
        self.name = name
        self.fs = fs
        self.window_samples = window_samples
        self.stride = stride

        self.guard = AGCFaultGuard(log_mag_thresh=0.69, uniformity_tol=0.35, hold_limit=3)
        self.resampler = StreamingResampler(fs)
        self.hampel = StreamingHampel(hampel_window, hampel_threshold)
        self.sos_filter = CausalSOSFilter(design_bandpass_sos(fs, bp_low, bp_high, bp_order))
        self.calibrator = RoomCalibrator(
            calibration_seconds=calibration_seconds,
            frame_dt=stride / fs,
            ema_alpha=ema_alpha,
            profile_path=profile_path,
            initial_baseline=initial_baseline,
        )

        self._subcarrier_cols: Optional[np.ndarray] = None
        self._last_good_sel: Optional[np.ndarray] = None
        self._startup_pkts: list[tuple[float, np.ndarray, Optional[int]]] = []
        self._startup_done = False

        self.filt_buf: collections.deque[np.ndarray] = collections.deque(maxlen=window_samples)
        self.filt_count: int = 0
        self.stream_time_s: float = 0.0
        self.last_filt_row: Optional[np.ndarray] = None
        self.recent_50: Optional[np.ndarray] = None

        self.packets_seen: int = 0
        self.last_wall_t: float = -1e9
        self.last_eval_slot: int = 0
        self.last_p_fall: float = 0.0
        self.last_snr: float = 0.0
        self.last_win_pk_snr: float = 0.0
        self.last_energy_db2: float = 0.0

    def _ingest_clean(
        self,
        t_sec: float,
        sel: np.ndarray,
        agc_gain: Optional[int],
        bundle: ProductionFallModelBundle,
        allow_adapt: bool,
    ) -> bool:
        """Push one subcarrier-selected frame through causal DSP; return True on stride eval."""
        is_ok, _ = self.guard.check(sel, agc_gain=agc_gain)
        if not is_ok and self._last_good_sel is not None:
            sel = self._last_good_sel.copy()
        else:
            self._last_good_sel = sel.copy()

        stepped = False
        for row in self.resampler.push(t_sec, sel):
            row_log = 20.0 * np.log10(np.maximum(row, 1e-3))
            h = self.hampel.process(row_log)
            if h is None:
                continue
            filt = self.sos_filter.process(h[None, :])[0]
            self.last_filt_row = filt
            self.filt_buf.append(filt)
            self.filt_count += 1
            self.stream_time_s = self.filt_count / self.fs

            if len(self.filt_buf) >= 50 and self.filt_count % self.stride == 0:
                buf_arr = np.asarray(self.filt_buf, dtype=np.float64)
                self.recent_50 = buf_arr[-50:]
                e_tot, _, _, _ = self.calibrator.update(
                    self.stream_time_s,
                    self.recent_50,
                    allow_adaptive_track=allow_adapt and (self.last_p_fall < 0.30),
                )
                base = self.calibrator.baseline.clamped()
                self.last_energy_db2 = float(e_tot)
                self.last_snr = float(e_tot / base.energy_bg)

                if self.calibrator.is_calibrated and len(buf_arr) >= self.window_samples:
                    feat = extract_window_features(buf_arr, base, fs=self.fs)
                    spec = extract_window_spectrogram(buf_arr, base, fs=self.fs)
                    self.last_p_fall = float(bundle.predict_fall_proba(feat, spec)["p_fall"])
                    sub_e, _, _ = compute_frame_energies(buf_arr, sub_win=50, sub_hop=10)
                    self.last_win_pk_snr = float(np.max(sub_e) / base.energy_bg)
                else:
                    self.last_win_pk_snr = self.last_snr

                self.last_eval_slot = self.filt_count // self.stride
                stepped = True
        return stepped

    def process_packet(
        self,
        t_sec: float,
        raw_amp: np.ndarray,
        agc_gain: Optional[int],
        now_wall: float,
        bundle: ProductionFallModelBundle,
        allow_adapt: bool,
    ) -> bool:
        self.packets_seen += 1
        self.last_wall_t = now_wall
        arr = np.asarray(raw_amp, dtype=np.float64)
        if arr.size not in (HT40_TOTAL_ENTRIES, HT40_OCCUPIED_ENTRIES):
            if self._subcarrier_cols is None:
                self._subcarrier_cols, _ = select_subcarriers(arr[None, :])
            elif arr.size <= int(self._subcarrier_cols.max()):
                return False
        elif self._subcarrier_cols is None or arr.size != (
            HT40_TOTAL_ENTRIES
            if len(self._subcarrier_cols) == 114 and self._subcarrier_cols.max() >= 114
            else HT40_OCCUPIED_ENTRIES
        ):
            self._subcarrier_cols, _ = select_subcarriers(arr[None, :])

        sel = arr[self._subcarrier_cols]

        if not self._startup_done:
            self._startup_pkts.append((t_sec, sel, agc_gain))
            if len(self._startup_pkts) < 5:
                return False
            self._startup_done = True
            med0 = np.median([p[1] for p in self._startup_pkts], axis=0)
            self._last_good_sel = med0.copy()
            self.guard.check(med0, agc_gain=self._startup_pkts[0][2])
            stepped = False
            for pt, psel, pagc in self._startup_pkts:
                if self._ingest_clean(pt, psel, pagc, bundle=bundle, allow_adapt=allow_adapt):
                    stepped = True
            self._startup_pkts.clear()
            return stepped

        return self._ingest_clean(t_sec, sel, agc_gain, bundle=bundle, allow_adapt=allow_adapt)


class DualLinkProductionDetector:
    """Room-invariant Dual-Link (1 Tx -> 2 Rx @ 90 deg) production fall detector.

    Implements Option 3A Decision-Level + Physics-Gated Fusion:
      - Runs the exact Phase 3 causal DSP + RoomCalibrator on Rx1 & Rx2 independently.
      - Triggers ``IMPACT_CANDIDATE`` when EITHER link sees an impact meeting both
        AI confidence (``>= fall_threshold``) and SNR (``>= impact_snr_min``),
        eliminating parallel-LoS Doppler blind spots without false cross-link borrowing.
      - Measures activity, post-impact stillness (2.5s), and Long-Lie (15s) via
        ``max(snr_rx1, snr_rx2)``, rejecting continuous walking that leaves one zone.
      - Automatically fails over to whichever link remains healthy if one Rx drops.
    """

    def __init__(
        self,
        bundle_path: Path,
        config: dict[str, Any],
        threshold: Optional[float] = None,
        stride: int = 25,
        calibration_seconds: Optional[float] = None,
        beep_enabled: bool = True,
        enable_notifications: bool = True,
        initial_baselines: Optional[tuple[Optional[RoomBaseline], Optional[RoomBaseline]]] = None,
        failover_timeout_s: float = 2.0,
    ) -> None:
        self.config = config
        self.stride = int(stride)
        self.failover_timeout_s = float(failover_timeout_s)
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
        ema_alpha = float(cal_cfg.get("adaptive_ema_alpha", 0.015))
        base_profile = _PROJECT_ROOT / prod_cfg.get("room_profile_path", "logs/room_profile.json")
        audit_path = _PROJECT_ROOT / prod_cfg.get("audit_log_path", "logs/fall_events.jsonl")

        b1_init = initial_baselines[0] if initial_baselines is not None else None
        b2_init = initial_baselines[1] if initial_baselines is not None else None
        self.branches = [
            _DualLinkBranch(
                name="rx1",
                fs=self.fs,
                bp_low=self.bp_low,
                bp_high=self.bp_high,
                bp_order=self.bp_order,
                hampel_window=self.hampel_window,
                hampel_threshold=self.hampel_threshold,
                window_samples=self.window_samples,
                stride=self.stride,
                calibration_seconds=eff_cal_sec,
                ema_alpha=ema_alpha,
                profile_path=base_profile.with_name(f"{base_profile.stem}_rx1{base_profile.suffix}"),
                initial_baseline=b1_init,
            ),
            _DualLinkBranch(
                name="rx2",
                fs=self.fs,
                bp_low=self.bp_low,
                bp_high=self.bp_high,
                bp_order=self.bp_order,
                hampel_window=self.hampel_window,
                hampel_threshold=self.hampel_threshold,
                window_samples=self.window_samples,
                stride=self.stride,
                calibration_seconds=eff_cal_sec,
                ema_alpha=ema_alpha,
                profile_path=base_profile.with_name(f"{base_profile.stem}_rx2{base_profile.suffix}"),
                initial_baseline=b2_init,
            ),
        ]

        self.calibrator = RoomCalibrator(
            calibration_seconds=eff_cal_sec,
            frame_dt=self.stride / self.fs,
            ema_alpha=ema_alpha,
            profile_path=None,
            initial_baseline=b1_init or b2_init,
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

        self._last_fused_slot: int = 0
        self._stream_time_s: float = 0.0
        self.link_mode: str = "INITIALIZING"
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
                f"  [ALARM - {ev.wall_time}] *** FALL CONFIRMED ({self.link_mode})! *** "
                f"Impact Conf={ev.p_fall * 100:.1f}% | Impact SNR={ev.snr:.1f}x | "
                f"Post-fall SNR={ev.details.get('tail_med_snr', 0):.1f}x"
            )
            print("!" * 78 + "\n")
            if self.notifier is not None:
                self.notifier.notify(
                    AlertPayload(
                        level="CONFIRMED",
                        title=f"FALL DETECTED ({self.link_mode})",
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
                        title=f"URGENT: LONG-LIE ESCALATION ({self.link_mode})",
                        message=f"No movement or acknowledgment for {ev.details.get('immobile_seconds', 15)}s after confirmed fall!",
                        p_fall=ev.p_fall,
                        snr=ev.snr,
                        energy_db2=ev.energy_db2,
                        wall_time=ev.wall_time,
                    )
                )

    def start_recalibration(self) -> None:
        for br in self.branches:
            br.calibrator.calibration_seconds = max(br.calibrator.calibration_seconds, 10.0)
            br.calibrator.start_recalibration(br.stream_time_s)
            br.last_p_fall = 0.0
        self.calibrator.calibration_seconds = max(self.calibrator.calibration_seconds, 10.0)
        self.state_machine.start_recalibration(self._stream_time_s)

    def _active_branches(self, wall_t: float, fallback_branch: _DualLinkBranch) -> list[_DualLinkBranch]:
        ref_t = max([wall_t] + [br.last_wall_t for br in self.branches if br.packets_seen > 0])
        active = [
            br for br in self.branches
            if br.packets_seen > 0 and (ref_t - br.last_wall_t) <= self.failover_timeout_s
        ]
        return active if active else [fallback_branch]

    def drain_step_workers(self, w1: LinkWorker, w2: LinkWorker) -> list[dict[str, Any]]:
        """Interleave packets from two LinkWorkers chronologically by rx_monotonic."""
        q1 = w1.drain()
        q2 = w2.drain()
        outs: list[dict[str, Any]] = []
        for p1, p2 in itertools.zip_longest(q1, q2):
            if p1 is not None:
                o = self.process_link_packet(
                    0,
                    p1.t_us / 1e6,
                    p1.amp,
                    agc_gain=p1.agc_gain,
                    now_wall=p1.rx_monotonic or None,
                )
                if o is not None:
                    outs.append(o)
            if p2 is not None:
                o = self.process_link_packet(
                    1,
                    p2.t_us / 1e6,
                    p2.amp,
                    agc_gain=p2.agc_gain,
                    now_wall=p2.rx_monotonic or None,
                )
                if o is not None:
                    outs.append(o)
        return outs

    def process_link_packet(
        self,
        link_idx: int,
        t_sec: float,
        raw_amp: np.ndarray,
        agc_gain: Optional[int] = None,
        now_wall: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Process one packet from Rx1 (link_idx=0) or Rx2 (link_idx=1)."""
        if link_idx not in (0, 1):
            raise ValueError(f"link_idx must be 0 or 1, got {link_idx}")

        wall_t = time.monotonic() if now_wall is None else float(now_wall)
        br = self.branches[link_idx]
        allow_adapt = self.state_machine.state == SystemState.IDLE
        stepped = br.process_packet(
            t_sec=t_sec,
            raw_amp=raw_amp,
            agc_gain=agc_gain,
            now_wall=wall_t,
            bundle=self.bundle,
            allow_adapt=allow_adapt,
        )
        if not stepped:
            return None

        active = self._active_branches(wall_t, fallback_branch=br)
        if len(active) == 2:
            self.link_mode = "DUAL-90°"
            # Sync slot across both active receivers; do not stall if one link lags >=2 slots
            min_slot = min(a.last_eval_slot for a in active)
            max_slot = max(a.last_eval_slot for a in active)
            if min_slot > self._last_fused_slot:
                target_slot = min_slot
            elif max_slot - self._last_fused_slot >= 2:
                target_slot = max_slot - 1
            else:
                return None
        else:
            only = active[0]
            if self.branches[0].packets_seen > 0 and self.branches[1].packets_seen > 0:
                self.link_mode = f"FAILOVER_{only.name.upper()}"
            else:
                self.link_mode = f"SINGLE_{only.name.upper()}"
            if only.last_eval_slot <= self._last_fused_slot:
                return None
            target_slot = only.last_eval_slot

        self._last_fused_slot = target_slot
        self._stream_time_s = target_slot * (self.stride / self.fs)

        ready = [a for a in active if a.calibrator.is_calibrated]
        # Calibration phase: wait until active links finish baseline capture (unless already armed)
        if self.state_machine.state == SystemState.CALIBRATING and len(ready) < len(active):
            cal_p = float(min(a.calibrator.progress(a.stream_time_s) for a in active))
            snr_now = float(max(a.last_snr for a in active))
            e_now = float(max(a.last_energy_db2 for a in active))
            return {
                "t_s": self._stream_time_s,
                "p_fall": 0.0,
                "snr": snr_now,
                "energy_db2": e_now,
                "baseline_db2": float(np.mean([a.calibrator.baseline.clamped().energy_bg for a in active])),
                "state": SystemState.CALIBRATING.value,
                "cal_progress": cal_p,
                "verify_progress": 0.0,
                "events": [],
                "link_mode": self.link_mode,
                "rx1_snr": self.branches[0].last_snr,
                "rx2_snr": self.branches[1].last_snr,
                "rx1_p_fall": self.branches[0].last_p_fall,
                "rx2_p_fall": self.branches[1].last_p_fall,
            }
        if not ready:
            return None

        # Sync unified baseline from calibrated active links
        dom_branch = max(ready, key=lambda a: a.last_snr)
        self.calibrator.baseline = dom_branch.calibrator.baseline.clamped()
        self.calibrator.is_calibrated = True

        # Option 3A Fusion:
        # 1) Impact eligibility requires BOTH p_fall & SNR threshold on the SAME link
        # 2) Activity / post-impact stillness / Long-Lie uses max(SNR) across active links
        elig = [
            a for a in ready
            if a.last_p_fall >= self.state_machine.fall_threshold
            and max(a.last_snr, a.last_win_pk_snr) >= self.state_machine.impact_snr_min
        ]
        if elig:
            best = max(elig, key=lambda a: a.last_p_fall)
            p_fused = best.last_p_fall
            win_pk_fused = max(a.last_win_pk_snr for a in elig)
            impact_eligible = True
        else:
            p_fused = float(max(a.last_p_fall for a in ready))
            win_pk_fused = float(max(a.last_win_pk_snr for a in ready))
            impact_eligible = False

        fused_snr = float(max(a.last_snr for a in ready))
        fused_energy = float(dom_branch.last_energy_db2)
        ref_bp = dom_branch.recent_50 if dom_branch.recent_50 is not None else np.zeros((50, 114))

        evs = self.state_machine.step(
            self._stream_time_s,
            ref_bp,
            p_fall=p_fused,
            window_peak_snr=win_pk_fused,
            external_snr=fused_snr,
            external_energy_db2=fused_energy,
            impact_eligible=impact_eligible,
        )
        self.last_events = evs

        return {
            "t_s": self._stream_time_s,
            "p_fall": self.state_machine.last_p_fall,
            "snr": self.state_machine.last_snr,
            "energy_db2": self.state_machine.last_energy_db2,
            "baseline_db2": self.calibrator.baseline.energy_bg,
            "state": self.state_machine.state.value,
            "cal_progress": 1.0,
            "verify_progress": self.state_machine.verify_progress(self._stream_time_s),
            "events": evs,
            "link_mode": self.link_mode,
            "rx1_snr": self.branches[0].last_snr,
            "rx2_snr": self.branches[1].last_snr,
            "rx1_p_fall": self.branches[0].last_p_fall,
            "rx2_p_fall": self.branches[1].last_p_fall,
        }

    def close(self) -> None:
        if self.telegram is not None:
            self.telegram.stop_callback_polling()
        if self.notifier is not None:
            self.notifier.stop()
