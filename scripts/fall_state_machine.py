#!/usr/bin/env python3
"""
fall_state_machine.py — 24/7 Adaptive Room Calibration & 3-Stage Fall State Machine
===================================================================================

Solves two core production requirements for real-home WiFi CSI fall detection:
  1. **Cross-Room Adaptation (``RoomCalibrator``)**:
     - Performs a 10-second empty-room startup calibration to lock the room's
       quiet noise floor (``RoomBaseline``: total, common-mode, freq-selective).
     - Continuously tracks a slow 24/7 rolling adaptive noise floor during quiet
       ``IDLE`` periods so temperature/furniture drift never breaks thresholds.
     - Persists room calibration profiles to JSON for instant restarts.
  2. **Zero-Walking-FP Verification (``FallStateMachine``)**:
     - ``CALIBRATING`` → ``IDLE`` / ``ACTIVE`` → ``IMPACT_VERIFYING`` (2.5 s
       post-fall stillness check) → ``FALL_CONFIRMED`` (immediate Buzzer +
       Telegram alert) → ``FALL_ESCALATED`` (urgent repeat alert after 15 s
       of continued immobility).
     - Supports manual caregiver acknowledgment / false-alarm cancellation from
       both the desktop dashboard and Telegram inline buttons, writing a
       structured JSONL audit log for continuous improvement.
"""

from __future__ import annotations

import collections
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from room_invariant_features import RoomBaseline, decompose_cm_fs

logger = logging.getLogger("FALL_STATE_MACHINE")


class SystemState(str, Enum):
    CALIBRATING = "CALIBRATING"
    IDLE = "IDLE"
    ACTIVE = "ACTIVE"
    IMPACT_VERIFYING = "IMPACT_VERIFYING"
    FALL_CONFIRMED = "FALL_CONFIRMED"
    FALL_ESCALATED = "FALL_ESCALATED"


@dataclass
class StateEvent:
    """Emitted whenever the state machine performs a notable transition or alert."""

    event_type: str  # "CALIBRATED" | "IMPACT_CANDIDATE" | "WALK_SUPPRESSED" | "FALL_CONFIRMED" | "FALL_ESCALATED" | "ACKNOWLEDGED" | "FALSE_ALARM_CANCELLED"
    timestamp_s: float
    wall_time: str
    state: SystemState
    p_fall: float = 0.0
    snr: float = 0.0
    energy_db2: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


class RoomCalibrator:
    """10-second startup empty-room calibrator + 24/7 slow adaptive noise floor."""

    def __init__(
        self,
        calibration_seconds: float = 10.0,
        frame_dt: float = 0.25,
        ema_alpha: float = 0.015,
        profile_path: Optional[Path] = None,
        initial_baseline: Optional[RoomBaseline] = None,
    ) -> None:
        self.calibration_seconds = max(0.0, float(calibration_seconds))
        self.frame_dt = float(frame_dt)
        self.ema_alpha = float(ema_alpha)
        self.profile_path = profile_path

        self._cal_e: list[float] = []
        self._cal_cm: list[float] = []
        self._cal_fs: list[float] = []
        self._cal_start_t: Optional[float] = None
        self._anchor_baseline: Optional[RoomBaseline] = None
        self._quiet_ring: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=240)

        if initial_baseline is not None and initial_baseline.calibrated:
            self.baseline = initial_baseline.clamped()
            self._anchor_baseline = self.baseline
            self.is_calibrated = True
        elif profile_path is not None and profile_path.exists() and self.calibration_seconds <= 0.0:
            self.baseline = RoomBaseline.load(profile_path).clamped()
            self._anchor_baseline = self.baseline
            self.is_calibrated = True
        else:
            self.baseline = RoomBaseline(calibrated=False).clamped()
            self.is_calibrated = self.calibration_seconds <= 0.0
            if self.is_calibrated:
                self.baseline.calibrated = True
                self._anchor_baseline = self.baseline

    def start_recalibration(self, now_s: Optional[float] = None) -> None:
        """Reset calibration state to begin a fresh 10 s empty-room capture."""
        self._cal_e.clear()
        self._cal_cm.clear()
        self._cal_fs.clear()
        self._quiet_ring.clear()
        self._cal_start_t = now_s
        self.is_calibrated = False
        self.baseline = RoomBaseline(calibrated=False).clamped()
        logger.info("Room calibration started (%.1f s empty room)...", self.calibration_seconds)

    def progress(self, now_s: float) -> float:
        if self.is_calibrated or self.calibration_seconds <= 0.0:
            return 1.0
        if self._cal_start_t is None:
            return 0.0
        return float(np.clip((now_s - self._cal_start_t) / self.calibration_seconds, 0.0, 1.0))

    @staticmethod
    def measure_block(bp_block: np.ndarray) -> tuple[float, float, float]:
        """Measure ``(e_total, e_cm, e_fs)`` in dB^2 over all 114 occupied subcarriers."""
        cm, fs_mat = decompose_cm_fs(bp_block)
        e_cm = float(np.var(cm))
        e_fs = float(np.mean(np.var(fs_mat, axis=0)))
        return e_cm + e_fs, e_cm, e_fs

    def update(
        self,
        now_s: float,
        bp_recent: np.ndarray,
        allow_adaptive_track: bool = True,
    ) -> tuple[float, float, float, bool]:
        """Feed recent bandpassed block (e.g. last 0.5 s = 50 rows x 114 carriers).

        Returns ``(e_tot, e_cm, e_fs, just_finished_calibration)``.
        """
        e_tot, e_cm, e_fs = self.measure_block(bp_recent)
        just_calibrated = False

        if not self.is_calibrated:
            if self._cal_start_t is None:
                self._cal_start_t = now_s
            self._cal_e.append(e_tot)
            self._cal_cm.append(e_cm)
            self._cal_fs.append(e_fs)

            elapsed = now_s - self._cal_start_t
            if elapsed >= self.calibration_seconds and len(self._cal_e) >= 4:
                # Use 35th percentile to reject any accidental door/footstep transient during calibration
                self.baseline = RoomBaseline(
                    energy_bg=float(np.percentile(self._cal_e, 35)),
                    cm_bg=float(np.percentile(self._cal_cm, 35)),
                    fs_bg=float(np.percentile(self._cal_fs, 35)),
                    calibrated=True,
                    n_samples=len(self._cal_e),
                ).clamped()
                self._anchor_baseline = self.baseline
                self.is_calibrated = True
                just_calibrated = True
                if self.profile_path is not None:
                    try:
                        self.baseline.save(self.profile_path)
                    except Exception as exc:
                        logger.warning("Failed to save room profile %s: %s", self.profile_path, exc)
                logger.info(
                    "Room calibration complete: E_bg=%.3f dB² (CM=%.3f, FS=%.3f, n=%d)",
                    self.baseline.energy_bg,
                    self.baseline.cm_bg,
                    self.baseline.fs_bg,
                    self.baseline.n_samples,
                )
            return e_tot, e_cm, e_fs, just_calibrated

        # 24/7 slow rolling noise-floor tracking when room is genuinely quiescent
        if allow_adaptive_track and e_tot < 2.2 * self.baseline.energy_bg:
            self._quiet_ring.append((e_tot, e_cm, e_fs))
            if len(self._quiet_ring) >= 12:
                arr = np.asarray(self._quiet_ring, dtype=np.float64)
                p20 = np.percentile(arr, 20, axis=0)
                a = self.ema_alpha
                anchor = self._anchor_baseline or self.baseline
                new_e = np.clip(
                    (1 - a) * self.baseline.energy_bg + a * p20[0],
                    0.5 * anchor.energy_bg,
                    2.5 * anchor.energy_bg,
                )
                new_cm = np.clip(
                    (1 - a) * self.baseline.cm_bg + a * p20[1],
                    0.5 * anchor.cm_bg,
                    2.5 * anchor.cm_bg,
                )
                new_fs = np.clip(
                    (1 - a) * self.baseline.fs_bg + a * p20[2],
                    0.5 * anchor.fs_bg,
                    2.5 * anchor.fs_bg,
                )
                self.baseline = RoomBaseline(
                    energy_bg=float(new_e),
                    cm_bg=float(new_cm),
                    fs_bg=float(new_fs),
                    calibrated=True,
                    n_samples=self.baseline.n_samples + 1,
                    room_name=self.baseline.room_name,
                ).clamped()

        return e_tot, e_cm, e_fs, False


class FallStateMachine:
    """3-Stage Production Fall Verification State Machine with Long-Lie Escalation.

    Lifecycle:
      1. ``CALIBRATING`` (10 s empty-room baseline capture)
      2. ``IDLE`` / ``ACTIVE`` (SNR-relative activity discrimination)
      3. ``IMPACT_VERIFYING`` (triggered on AI ``p_fall >= fall_threshold`` AND
         kinetic impact ``snr >= impact_snr_min``; waits ``verify_seconds`` [2.5 s]
         to verify post-impact stillness — suppresses continuous walking FPs!)
      4. ``FALL_CONFIRMED`` (fires immediate Buzzer + Telegram alert)
      5. ``FALL_ESCALATED`` (fires urgent follow-up Telegram alert if subject
         remains immobile for ``escalation_seconds`` [15.0 s] without acknowledgment)
    """

    def __init__(
        self,
        calibrator: RoomCalibrator,
        fall_threshold: float = 0.65,
        impact_snr_min: float = 14.0,
        active_snr_thresh: float = 2.6,
        verify_seconds: float = 2.5,
        settle_margin_seconds: float = 0.6,
        stillness_snr_max: float = 4.8,
        stillness_decay_ratio: float = 0.28,
        escalation_seconds: float = 15.0,
        cooldown_seconds: float = 8.0,
        max_reanchors: int = 2,
        audit_log_path: Optional[Path] = None,
        on_event: Optional[Callable[[StateEvent], None]] = None,
    ) -> None:
        self.calibrator = calibrator
        self.fall_threshold = float(fall_threshold)
        self.impact_snr_min = float(impact_snr_min)
        self.active_snr_thresh = float(active_snr_thresh)
        self.verify_seconds = float(verify_seconds)
        self.settle_margin_seconds = float(settle_margin_seconds)
        self.stillness_snr_max = float(stillness_snr_max)
        self.stillness_decay_ratio = float(stillness_decay_ratio)
        self.escalation_seconds = float(escalation_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.max_reanchors = int(max_reanchors)
        self.audit_log_path = audit_log_path
        self.on_event = on_event

        self.state: SystemState = (
            SystemState.IDLE if calibrator.is_calibrated else SystemState.CALIBRATING
        )
        self._impact_t: float = 0.0
        self._impact_peak_snr: float = 0.0
        self._impact_peak_energy: float = 0.0
        self._impact_peak_pfall: float = 0.0
        self._reanchor_count: int = 0
        self._post_snrs: list[float] = []
        self._post_energies: list[float] = []
        self._confirmed_t: float = 0.0
        self._last_reset_t: float = -1e9
        self._escalation_sent: bool = False
        self._immobile_since_t: Optional[float] = None

        # Telemetry counters
        self.total_impacts_seen: int = 0
        self.walking_fp_suppressed: int = 0
        self.confirmed_falls: int = 0
        self.escalated_falls: int = 0
        self.false_alarms_cancelled: int = 0
        self.last_p_fall: float = 0.0
        self.last_snr: float = 0.0
        self.last_energy_db2: float = 0.0

    def _emit(
        self,
        event_type: str,
        now_s: float,
        details: Optional[dict] = None,
        p_fall_override: Optional[float] = None,
        snr_override: Optional[float] = None,
        energy_override: Optional[float] = None,
    ) -> StateEvent:
        ev = StateEvent(
            event_type=event_type,
            timestamp_s=float(now_s),
            wall_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            state=self.state,
            p_fall=float(self.last_p_fall if p_fall_override is None else p_fall_override),
            snr=float(self.last_snr if snr_override is None else snr_override),
            energy_db2=float(self.last_energy_db2 if energy_override is None else energy_override),
            details=details or {},
        )
        if self.audit_log_path is not None:
            try:
                self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.audit_log_path, "a", encoding="utf-8") as fh:
                    rec = {
                        "event_type": ev.event_type,
                        "timestamp_s": round(ev.timestamp_s, 3),
                        "wall_time": ev.wall_time,
                        "state": ev.state.value,
                        "p_fall": round(ev.p_fall, 4),
                        "snr": round(ev.snr, 2),
                        "energy_db2": round(ev.energy_db2, 4),
                        "details": ev.details,
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception as exc:
                logger.warning("Failed writing audit log: %s", exc)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception as exc:
                logger.warning("on_event callback error: %s", exc)
        return ev

    def start_recalibration(self, now_s: Optional[float] = None) -> None:
        self.calibrator.start_recalibration(now_s)
        self.state = SystemState.CALIBRATING
        self._post_snrs.clear()
        self._post_energies.clear()

    def acknowledge_or_cancel(
        self,
        now_s: float,
        is_false_alarm: bool = False,
        source: str = "gui",
    ) -> StateEvent:
        """Caregiver acknowledges an active alarm or cancels a false alarm."""
        prev = self.state
        if is_false_alarm:
            self.false_alarms_cancelled += 1
        self.state = SystemState.IDLE
        self._last_reset_t = now_s
        self._escalation_sent = False
        self._immobile_since_t = None
        self._post_snrs.clear()
        self._post_energies.clear()
        etype = "FALSE_ALARM_CANCELLED" if is_false_alarm else "ACKNOWLEDGED"
        return self._emit(etype, now_s, {"previous_state": prev.value, "source": source})

    def verify_progress(self, now_s: float) -> float:
        if self.state != SystemState.IMPACT_VERIFYING or self.verify_seconds <= 0:
            return 0.0
        return float(np.clip((now_s - self._impact_t) / self.verify_seconds, 0.0, 1.0))

    def step(
        self,
        now_s: float,
        bp_recent: np.ndarray,
        p_fall: Optional[float] = None,
        window_peak_snr: Optional[float] = None,
        external_snr: Optional[float] = None,
        external_energy_db2: Optional[float] = None,
        impact_eligible: Optional[bool] = None,
    ) -> list[StateEvent]:
        """Advance state machine by one inference/energy tick (typically every 0.25 s)."""
        events: list[StateEvent] = []
        if external_snr is None:
            allow_adapt = self.state in (SystemState.IDLE,) and (p_fall is None or p_fall < 0.30)
            e_tot, _, _, just_cal = self.calibrator.update(
                now_s, bp_recent, allow_adaptive_track=allow_adapt
            )
            base = self.calibrator.baseline.clamped()
            snr = float(e_tot / base.energy_bg)
            if not self.calibrator.is_calibrated:
                self.last_energy_db2 = e_tot
                self.last_snr = snr
                if p_fall is not None:
                    self.last_p_fall = float(p_fall)
                self.state = SystemState.CALIBRATING
                return events
            if just_cal:
                self.last_energy_db2 = e_tot
                self.last_snr = snr
                self.state = SystemState.IDLE
                events.append(self._emit("CALIBRATED", now_s, base.to_dict()))
                return events
        else:
            base = self.calibrator.baseline.clamped()
            snr = float(external_snr)
            e_tot = float(external_energy_db2 if external_energy_db2 is not None else snr * base.energy_bg)
            if self.state == SystemState.CALIBRATING:
                self.state = SystemState.IDLE
                events.append(self._emit("CALIBRATED", now_s, base.to_dict()))

        self.last_energy_db2 = e_tot
        self.last_snr = snr
        if p_fall is not None:
            self.last_p_fall = float(p_fall)

        # ── State: IDLE / ACTIVE ───────────────────────────────────────────
        if self.state in (SystemState.IDLE, SystemState.ACTIVE):
            in_cooldown = (now_s - self._last_reset_t) < self.cooldown_seconds
            eff_snr = max(snr, float(window_peak_snr or 0.0))
            trig_ok = (
                bool(impact_eligible)
                if impact_eligible is not None
                else (p_fall is not None and p_fall >= self.fall_threshold and eff_snr >= self.impact_snr_min)
            )

            if not in_cooldown and trig_ok:
                self.state = SystemState.IMPACT_VERIFYING
                self._impact_t = now_s
                self._impact_peak_snr = eff_snr
                self._impact_peak_energy = max(e_tot, eff_snr * base.energy_bg)
                self._impact_peak_pfall = float(p_fall)
                self._reanchor_count = 0
                self._post_snrs = []
                self._post_energies = []
                self.total_impacts_seen += 1
                events.append(
                    self._emit(
                        "IMPACT_CANDIDATE",
                        now_s,
                        {
                            "peak_snr": round(self._impact_peak_snr, 2),
                            "verify_seconds": self.verify_seconds,
                        },
                        p_fall_override=self._impact_peak_pfall,
                        snr_override=self._impact_peak_snr,
                        energy_override=self._impact_peak_energy,
                    )
                )
            else:
                self.state = SystemState.ACTIVE if snr >= self.active_snr_thresh else SystemState.IDLE
            return events

        # ── State: IMPACT_VERIFYING (Post-Fall Stillness / Long-Lie Check) ─
        if self.state == SystemState.IMPACT_VERIFYING:
            elapsed = now_s - self._impact_t
            if p_fall is not None:
                self._impact_peak_pfall = max(self._impact_peak_pfall, float(p_fall))

            if elapsed <= self.settle_margin_seconds:
                self._impact_peak_snr = max(self._impact_peak_snr, snr)
                self._impact_peak_energy = max(self._impact_peak_energy, e_tot)
                return events

            # Stumble-then-Fall Peak Re-Anchoring: if a fresh high-confidence impact
            # arrives during verification (e.g., stumble -> actual fall), re-anchor
            # the stillness window to the true peak impact.
            reanchor_ok = (
                bool(impact_eligible)
                if impact_eligible is not None
                else (p_fall is not None and p_fall >= self.fall_threshold)
            )
            if (
                self._reanchor_count < self.max_reanchors
                and reanchor_ok
                and snr >= max(self.impact_snr_min, 1.15 * self._impact_peak_snr)
            ):
                self._impact_t = now_s
                self._impact_peak_snr = snr
                self._impact_peak_energy = max(self._impact_peak_energy, e_tot)
                self._reanchor_count += 1
                self._post_snrs.clear()
                self._post_energies.clear()
                return events

            self._post_snrs.append(snr)
            self._post_energies.append(e_tot)

            if elapsed >= self.verify_seconds:
                post_med_snr = float(np.median(self._post_snrs)) if self._post_snrs else snr
                tail_n = max(1, int(round(len(self._post_snrs) * 0.6)))
                tail_med_snr = float(np.median(self._post_snrs[-tail_n:]))
                tail_med_e = float(np.median(self._post_energies[-tail_n:]))
                decay_ratio = tail_med_e / (self._impact_peak_energy + 1e-9)

                # Strict post-fall stillness check: subject must settle close to room baseline
                is_still = (
                    tail_med_snr <= self.stillness_snr_max
                    or (decay_ratio <= self.stillness_decay_ratio and tail_med_snr <= self.stillness_snr_max * 1.35)
                )

                if is_still:
                    self.state = SystemState.FALL_CONFIRMED
                    self._confirmed_t = now_s
                    self._immobile_since_t = now_s
                    self._escalation_sent = False
                    self.confirmed_falls += 1
                    events.append(
                        self._emit(
                            "FALL_CONFIRMED",
                            now_s,
                            {
                                "peak_p_fall": round(self._impact_peak_pfall, 4),
                                "peak_snr": round(self._impact_peak_snr, 2),
                                "post_med_snr": round(post_med_snr, 2),
                                "tail_med_snr": round(tail_med_snr, 2),
                                "decay_ratio": round(decay_ratio, 3),
                            },
                            p_fall_override=self._impact_peak_pfall,
                            snr_override=self._impact_peak_snr,
                            energy_override=self._impact_peak_energy,
                        )
                    )
                else:
                    self.walking_fp_suppressed += 1
                    self.state = SystemState.ACTIVE
                    # Do NOT apply a multi-second blind cooldown after suppressing
                    # walking — a resident can stumble while walking and fall 0.5 s later!
                    events.append(
                        self._emit(
                            "WALK_SUPPRESSED",
                            now_s,
                            {
                                "peak_p_fall": round(self._impact_peak_pfall, 4),
                                "tail_med_snr": round(tail_med_snr, 2),
                                "decay_ratio": round(decay_ratio, 3),
                            },
                        )
                    )
            return events

        # ── State: FALL_CONFIRMED (Monitor 15 s Long-Lie Escalation) ───────
        if self.state == SystemState.FALL_CONFIRMED:
            if snr <= self.stillness_snr_max * 1.2:
                if self._immobile_since_t is None:
                    self._immobile_since_t = now_s
                immobile_dur = now_s - self._immobile_since_t
                if not self._escalation_sent and immobile_dur >= self.escalation_seconds:
                    self.state = SystemState.FALL_ESCALATED
                    self._escalation_sent = True
                    self.escalated_falls += 1
                    events.append(
                        self._emit(
                            "FALL_ESCALATED",
                            now_s,
                            {
                                "immobile_seconds": round(immobile_dur, 1),
                                "peak_p_fall": round(self._impact_peak_pfall, 4),
                            },
                            p_fall_override=self._impact_peak_pfall,
                            snr_override=self._impact_peak_snr,
                            energy_override=self._impact_peak_energy,
                        )
                    )
            else:
                self._immobile_since_t = now_s
            return events

        # ── State: FALL_ESCALATED ──────────────────────────────────────────
        # Remains escalated until caregiver acknowledges via GUI or Telegram.
        return events
