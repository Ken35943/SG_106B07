#!/usr/bin/env python3
"""
ui_instruments.py — Precision RF Instrument Widgets for SG_106B07
=================================================================

Hardware-inspired PySide6/PyQt5 custom instruments for WiFi CSI fall monitoring:
  - SegmentedMeterWidget : 36-segment machined LED bar meter with threshold tick & peak-hold
  - BistaticRFMapWidget  : Live 2D Fresnel RF topology map with per-link SNR & failover overlay
  - FSMStageRibbonWidget : 4-stage sequential state-machine indicator with progress track
  - build_rf_waterfall_lut() : Custom carbon -> seafoam -> amber -> optical-chalk RGBA LUT
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

try:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
    from PySide6.QtWidgets import QWidget
except ImportError:
    from PyQt5.QtCore import QPointF, QRectF, Qt
    from PyQt5.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
    from PyQt5.QtWidgets import QWidget


# ── Matte Anodized Carbon Instrument Palette ─────────────────────────────────
PALETTE = {
    "bg_well": "#0A0B0C",
    "bg_chassis": "#111315",
    "bg_panel": "#171A1D",
    "bg_elev": "#1E2227",
    "border": "#262B31",
    "border_hi": "#38404A",
    "ink_primary": "#EDEAE2",
    "ink_secondary": "#8C9199",
    "ink_dim": "#525861",
    "ch1_phosphor": "#5EEAD4",
    "ch2_amber": "#F5B041",
    "nominal_sage": "#4ADE80",
    "cal_gold": "#D4A74A",
    "warn_amber": "#F59E0B",
    "alarm_vermilion": "#E53935",
}


def build_rf_waterfall_lut() -> np.ndarray:
    """256x4 RGBA uint8 lookup table: matte carbon -> seafoam -> amber -> chalk."""
    stops = np.array([0.0, 0.25, 0.55, 0.82, 1.0], dtype=np.float64)
    colors = np.array(
        [
            [10, 11, 12, 255],      # #0A0B0C well
            [14, 42, 42, 255],      # #0E2A2A deep seafoam shadow
            [42, 138, 128, 255],    # #2A8A80 calibrated seafoam mid
            [232, 158, 48, 255],    # #E89E30 warm amber burst
            [246, 239, 226, 255],   # #F6EFE2 high-energy optical chalk
        ],
        dtype=np.float64,
    )
    xi = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 4), dtype=np.uint8)
    for c in range(4):
        lut[:, c] = np.clip(np.interp(xi, stops, colors[:, c]), 0, 255).astype(np.uint8)
    return lut


class SegmentedMeterWidget(QWidget):
    """36-segment machined LED bar meter with threshold hairline and decaying peak-hold."""

    _N_SEGMENTS = 36

    def __init__(
        self,
        title: str,
        max_val: float,
        threshold_val: float,
        log_scale: bool = False,
        scale_ticks: Optional[list[tuple[float, str]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.max_val = max(float(max_val), 1e-6)
        self.threshold_val = float(threshold_val)
        self.log_scale = bool(log_scale)
        self.scale_ticks = scale_ticks or []

        self._value = 0.0
        self._norm = 0.0
        self._peak_norm = 0.0
        self._peak_ts = time.monotonic()
        self._last_draw_ts = time.monotonic()
        self._readout = "--"
        self._accent = PALETTE["ch1_phosphor"]

        self.setFixedHeight(54)

    def _to_norm(self, val: float) -> float:
        v = max(0.0, float(val))
        if self.log_scale:
            return float(min(1.0, math.log1p(v) / math.log1p(self.max_val)))
        return float(min(1.0, v / self.max_val))

    def set_value(
        self,
        value: float,
        readout_text: str,
        threshold_val: Optional[float] = None,
        accent_hex: Optional[str] = None,
    ) -> None:
        now = time.monotonic()
        dt = min(max(now - self._last_draw_ts, 0.0), 0.25)
        self._last_draw_ts = now

        if threshold_val is not None:
            self.threshold_val = float(threshold_val)
        if accent_hex is not None:
            self._accent = accent_hex

        self._value = float(value)
        self._norm = self._to_norm(self._value)
        self._readout = readout_text

        if self._norm >= self._peak_norm:
            self._peak_norm = self._norm
            self._peak_ts = now
        elif (now - self._peak_ts) > 1.4:
            self._peak_norm = max(self._norm, self._peak_norm - 0.38 * dt)

        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w = float(self.width())
        h = float(self.height())

        # Panel frame
        p.fillRect(QRectF(0, 0, w, h), QColor(PALETTE["bg_panel"]))
        p.setPen(QPen(QColor(PALETTE["border"]), 1))
        p.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))

        # Top row: label + numeric tabular readout
        pad_x = 10.0
        p.setFont(QFont("Consolas", 8, QFont.Bold))
        p.setPen(QColor(PALETTE["ink_secondary"]))
        p.drawText(QRectF(pad_x, 4.0, w * 0.52, 16.0), Qt.AlignLeft | Qt.AlignVCenter, self.title)

        p.setFont(QFont("Consolas", 9, QFont.Bold))
        p.setPen(QColor(self._accent))
        p.drawText(
            QRectF(pad_x + w * 0.42, 4.0, w - 2.0 * pad_x - w * 0.42, 16.0),
            Qt.AlignRight | Qt.AlignVCenter,
            self._readout,
        )

        # Bar cavity + 36 segments
        bar_x = pad_x
        bar_w = w - 2.0 * pad_x
        bar_y = 24.0
        bar_h = 12.0
        gap = 2.0
        seg_w = (bar_w - gap * (self._N_SEGMENTS - 1)) / self._N_SEGMENTS

        thr_norm = self._to_norm(self.threshold_val)
        lit_count = int(round(self._norm * self._N_SEGMENTS))
        peak_idx = int(min(self._N_SEGMENTS - 1, round(self._peak_norm * self._N_SEGMENTS) - 1))

        dim_seg = QColor(PALETTE["bg_elev"])
        for i in range(self._N_SEGMENTS):
            sx = bar_x + i * (seg_w + gap)
            frac = (i + 0.5) / self._N_SEGMENTS
            if i < lit_count:
                if frac >= thr_norm:
                    col = QColor(PALETTE["alarm_vermilion"])
                elif frac >= thr_norm * 0.65:
                    col = QColor(PALETTE["warn_amber"])
                else:
                    col = QColor(PALETTE["ch1_phosphor"])
            elif i == peak_idx and self._peak_norm > 0.03:
                col = QColor(PALETTE["ink_primary"])
            else:
                col = dim_seg
            p.fillRect(QRectF(sx, bar_y, max(1.0, seg_w), bar_h), col)

        # Threshold hairline caret
        tx = bar_x + thr_norm * bar_w
        p.setPen(QPen(QColor(PALETTE["ink_primary"]), 1.2))
        p.drawLine(QPointF(tx, bar_y - 2.0), QPointF(tx, bar_y + bar_h + 2.0))

        # Bottom micro scale ticks
        p.setFont(QFont("Consolas", 7))
        p.setPen(QColor(PALETTE["ink_dim"]))
        for t_val, t_lbl in self.scale_ticks:
            fn = self._to_norm(t_val)
            lx = bar_x + fn * bar_w
            if fn <= 0.05:
                rect = QRectF(bar_x, 38.0, 48.0, 12.0)
                align = Qt.AlignLeft | Qt.AlignVCenter
            elif fn >= 0.95:
                rect = QRectF(bar_x + bar_w - 48.0, 38.0, 48.0, 12.0)
                align = Qt.AlignRight | Qt.AlignVCenter
            else:
                rect = QRectF(lx - 22.0, 38.0, 44.0, 12.0)
                align = Qt.AlignCenter
            p.drawText(rect, align, t_lbl)

        p.end()


class BistaticRFMapWidget(QWidget):
    """Live 2D Fresnel RF Topology & Per-Link Telemetry Instrument."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dual_mode = False
        self.link_mode = "SINGLE"
        self.protocol = "AUTO"
        self.port1 = "COM3"
        self.port2: Optional[str] = None
        self.rx1_snr = 0.0
        self.rx2_snr = 0.0
        self.rate1 = 0.0
        self.rate2 = 0.0
        self.rssi1 = 0
        self.rssi2 = 0
        self.agc1 = 0
        self.agc2 = 0
        self.fft1 = 0
        self.fft2 = 0
        self.lock1 = False
        self.lock2 = False
        self.state_name = "CALIBRATING"
        self._phase = 0.0

        self.setMinimumHeight(216)
        self.setMaximumHeight(240)

    def update_telemetry(
        self,
        *,
        dual_mode: bool,
        link_mode: str,
        protocol: str,
        port1: str,
        port2: Optional[str],
        rx1_snr: float,
        rx2_snr: float,
        rate1: float,
        rate2: float,
        rssi1: int,
        rssi2: int,
        agc1: int,
        agc2: int,
        fft1: int,
        fft2: int,
        lock1: bool,
        lock2: bool,
        state_name: str,
    ) -> None:
        self.dual_mode = dual_mode
        self.link_mode = link_mode
        self.protocol = protocol
        self.port1 = port1
        self.port2 = port2
        self.rx1_snr = float(rx1_snr)
        self.rx2_snr = float(rx2_snr)
        self.rate1 = float(rate1)
        self.rate2 = float(rate2)
        self.rssi1 = int(rssi1)
        self.rssi2 = int(rssi2)
        self.agc1 = int(agc1)
        self.agc2 = int(agc2)
        self.fft1 = int(fft1)
        self.fft2 = int(fft2)
        self.lock1 = bool(lock1)
        self.lock2 = bool(lock2)
        self.state_name = state_name
        if self.rate1 > 1.0 or self.rate2 > 1.0:
            self._phase = (self._phase + 0.09) % (2.0 * math.pi)
        self.update()

    def _draw_fresnel_link(
        self,
        p: QPainter,
        tx: QPointF,
        rx: QPointF,
        snr: float,
        color_hex: str,
        offline: bool,
        label: str,
    ) -> None:
        dx = rx.x() - tx.x()
        dy = rx.y() - tx.y()
        dist = math.hypot(dx, dy)
        angle_deg = math.degrees(math.atan2(dy, dx))
        mid = QPointF((tx.x() + rx.x()) / 2.0, (tx.y() + rx.y()) / 2.0)

        intensity = min(1.0, math.log1p(max(0.0, snr)) / math.log1p(25.0))
        base_col = QColor(color_hex)

        # Translucent 1st Fresnel zone ellipse
        if not offline:
            p.save()
            p.translate(mid)
            p.rotate(angle_deg)
            semi_minor = 16.0 + 10.0 * intensity
            fill_col = QColor(base_col)
            fill_col.setAlpha(int(18 + 65 * intensity))
            stroke_col = QColor(base_col)
            stroke_col.setAlpha(int(70 + 110 * intensity))
            p.setBrush(QBrush(fill_col))
            p.setPen(QPen(stroke_col, 1.0))
            p.drawEllipse(QPointF(0.0, 0.0), dist * 0.45, semi_minor)
            p.restore()

        # LoS ray
        ray_col = QColor(PALETTE["ink_dim"] if offline else base_col)
        ray_col.setAlpha(130 if offline else int(155 + 100 * intensity))
        pen = QPen(ray_col, 1.2 if offline else (1.5 + 0.9 * intensity), Qt.DashLine if offline else Qt.SolidLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawLine(tx, rx)

        # Link tag near midpoint
        lbl_col = QColor(PALETTE["ink_dim"] if offline else color_hex)
        p.setFont(QFont("Consolas", 7, QFont.Bold))
        p.setPen(lbl_col)
        text = f"{label} OFFLINE" if offline else f"{label} {snr:.1f}x"
        offset_y = -13.0 if dy <= 0 else 15.0
        if abs(dy) < 1.0:
            offset_y = -14.0
        p.drawText(QRectF(mid.x() - 48.0, mid.y() + offset_y - 7.0, 96.0, 14.0), Qt.AlignCenter, text)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())

        # Outer card + recessed radar well
        p.fillRect(QRectF(0, 0, w, h), QColor(PALETTE["bg_panel"]))
        p.setPen(QPen(QColor(PALETTE["border"]), 1))
        p.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))

        # Top header bar inside map
        p.setFont(QFont("Consolas", 8, QFont.Bold))
        p.setPen(QColor(PALETTE["ink_secondary"]))
        p.drawText(QRectF(10.0, 4.0, 170.0, 18.0), Qt.AlignLeft | Qt.AlignVCenter, "RF BISTATIC TOPOLOGY")

        mode_col = PALETTE["warn_amber"] if "FAILOVER" in self.link_mode else PALETTE["ch1_phosphor"]
        p.setPen(QColor(mode_col))
        p.drawText(
            QRectF(170.0, 4.0, w - 180.0, 18.0),
            Qt.AlignRight | Qt.AlignVCenter,
            f"{self.link_mode} // {self.protocol}",
        )

        well_x, well_y = 8.0, 24.0
        well_w, well_h = w - 16.0, h - 66.0
        p.fillRect(QRectF(well_x, well_y, well_w, well_h), QColor(PALETTE["bg_well"]))
        p.setPen(QPen(QColor(PALETTE["border"]), 1))
        p.drawRect(QRectF(well_x, well_y, well_w, well_h))
        p.save()
        p.setClipRect(QRectF(well_x + 1.0, well_y + 1.0, well_w - 2.0, well_h - 2.0))

        # Subtle reticle & concentric range rings
        cx = well_x + well_w * 0.50
        cy = well_y + well_h * 0.50
        p.setPen(QPen(QColor("#1A1E23"), 1.0, Qt.DotLine))
        for r in (26.0, 52.0, 78.0):
            p.drawEllipse(QPointF(cx, cy), r, r)
        p.drawLine(QPointF(well_x + 8.0, cy), QPointF(well_x + well_w - 8.0, cy))
        p.drawLine(QPointF(cx, well_y + 8.0), QPointF(cx, well_y + well_h - 8.0))

        tx = QPointF(well_x + 42.0, cy)

        # Subtle expanding RF wavefront arcs from TX
        for k in range(3):
            prog = ((self._phase / (2.0 * math.pi)) + k / 3.0) % 1.0
            rad = 14.0 + prog * 48.0
            alpha = int(max(0.0, 1.0 - prog) * 90.0)
            arc_col = QColor(PALETTE["ch1_phosphor"])
            arc_col.setAlpha(alpha)
            p.setPen(QPen(arc_col, 1.0))
            p.drawArc(QRectF(tx.x() - rad, tx.y() - rad, 2 * rad, 2 * rad), -45 * 16, 90 * 16)

        if self.dual_mode and self.port2:
            rx1 = QPointF(well_x + well_w - 44.0, cy - 36.0)
            rx2 = QPointF(well_x + well_w - 44.0, cy + 36.0)
            off1 = self.link_mode == "FAILOVER-RX2"
            off2 = self.link_mode == "FAILOVER-RX1"
            self._draw_fresnel_link(p, tx, rx1, self.rx1_snr, PALETTE["ch1_phosphor"], off1, f"RX1 ({self.port1})")
            self._draw_fresnel_link(p, tx, rx2, self.rx2_snr, PALETTE["ch2_amber"], off2, f"RX2 ({self.port2})")
            nodes = [
                (tx, "TX", PALETTE["ink_primary"], False),
                (rx1, "RX1", PALETTE["ch1_phosphor"], off1),
                (rx2, "RX2", PALETTE["ch2_amber"], off2),
            ]
        else:
            rx = QPointF(well_x + well_w - 44.0, cy)
            rx_lbl = "REPLAY" if self.protocol == "CSV-REPLAY" else ("MOCK" if self.protocol == "MOCK-100HZ" else f"RX ({self.port1})")
            self._draw_fresnel_link(p, tx, rx, self.rx1_snr, PALETTE["ch1_phosphor"], False, rx_lbl)
            nodes = [
                (tx, "TX", PALETTE["ink_primary"], False),
                (rx, "RX", PALETTE["ch1_phosphor"], False),
            ]

        # Alarm reticle indicator in center sensing zone
        if self.state_name in ("FALL_CONFIRMED", "FALL_ESCALATED"):
            p.setPen(QPen(QColor(PALETTE["alarm_vermilion"]), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(cx, cy), 14.0, 14.0)
            p.drawEllipse(QPointF(cx, cy), 20.0, 20.0)
            p.setFont(QFont("Consolas", 7, QFont.Bold))
            p.fillRect(QRectF(cx - 46.0, well_y + 4.0, 92.0, 14.0), QColor("#2B1212"))
            p.drawRect(QRectF(cx - 46.0, well_y + 4.0, 92.0, 14.0))
            p.drawText(QRectF(cx - 46.0, well_y + 4.0, 92.0, 14.0), Qt.AlignCenter, "EVENT TARGET")

        # Draw Tx / Rx hardware node markers
        for pt, name, col_hex, off in nodes:
            col = QColor(PALETTE["ink_dim"] if off else col_hex)
            p.setPen(QPen(col, 1.5))
            p.setBrush(QBrush(QColor(PALETTE["bg_panel"])))
            p.drawEllipse(pt, 10.0, 10.0)
            p.setBrush(QBrush(col))
            p.drawEllipse(pt, 3.0, 3.0)
            p.setFont(QFont("Consolas", 7, QFont.Bold))
            p.setPen(QColor(PALETTE["ink_primary"] if not off else PALETTE["ink_dim"]))
            p.drawText(QRectF(pt.x() - 18.0, pt.y() + 11.0, 36.0, 11.0), Qt.AlignCenter, name)

        p.restore()

        # Footer RF Gain & Rate Telemetry
        fy = well_y + well_h + 4.0
        p.setFont(QFont("Consolas", 8))
        if self.dual_mode and self.port2:
            lk1 = "LCK" if self.lock1 else "FREE"
            lk2 = "LCK" if self.lock2 else "FREE"
            rssi1_s = f"{self.rssi1:d}dBm" if self.rssi1 != 0 else "--dBm"
            rssi2_s = f"{self.rssi2:d}dBm" if self.rssi2 != 0 else "--dBm"
            p.setPen(QColor(PALETTE["ch1_phosphor"]))
            p.drawText(
                QRectF(10.0, fy, w - 20.0, 16.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"RX1 {self.port1:<4s} {self.rate1:5.1f}Hz {rssi1_s:>7s}  AGC:{self.agc1:02d} FFT:{self.fft1:+3d} [{lk1}]",
            )
            p.setPen(QColor(PALETTE["ch2_amber"]))
            p.drawText(
                QRectF(10.0, fy + 16.0, w - 20.0, 16.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"RX2 {self.port2:<4s} {self.rate2:5.1f}Hz {rssi2_s:>7s}  AGC:{self.agc2:02d} FFT:{self.fft2:+3d} [{lk2}]",
            )
        else:
            lk1 = "LCK" if self.lock1 else "FREE"
            rssi1_s = f"{self.rssi1:d}dBm" if self.rssi1 != 0 else "N/A"
            p.setPen(QColor(PALETTE["ch1_phosphor"]))
            p.drawText(
                QRectF(10.0, fy + 7.0, w - 20.0, 18.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                f"SRC {self.protocol:<10s} {self.rate1:5.1f}Hz  RSSI:{rssi1_s}  AGC:{self.agc1:02d} [{lk1}]",
            )

        p.end()


class FSMStageRibbonWidget(QWidget):
    """4-Stage Hardware Sequencer Indicator: 01 CAL -> 02 MONITOR -> 03 VERIFY -> 04 ALARM."""

    _STAGES = ("01 CAL", "02 MONITOR", "03 VERIFY", "04 ALARM")

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.state_name = "CALIBRATING"
        self.cal_progress = 0.0
        self.verify_progress = 0.0
        self.setFixedHeight(50)

    def set_state(self, state_name: str, cal_progress: float, verify_progress: float) -> None:
        self.state_name = state_name
        self.cal_progress = float(max(0.0, min(1.0, cal_progress)))
        self.verify_progress = float(max(0.0, min(1.0, verify_progress)))
        self.update()

    def _active_stage(self) -> tuple[int, str, float]:
        if self.state_name == "CALIBRATING":
            return 0, PALETTE["cal_gold"], self.cal_progress
        if self.state_name in ("IDLE", "ACTIVE", "ACKNOWLEDGED", "COOLDOWN"):
            col = PALETTE["ch1_phosphor"] if self.state_name == "ACTIVE" else PALETTE["nominal_sage"]
            return 1, col, 1.0
        if self.state_name == "IMPACT_VERIFYING":
            return 2, PALETTE["warn_amber"], self.verify_progress
        return 3, PALETTE["alarm_vermilion"], 1.0

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w = float(self.width())
        h = float(self.height())

        p.fillRect(QRectF(0, 0, w, h), QColor(PALETTE["bg_panel"]))
        p.setPen(QPen(QColor(PALETTE["border"]), 1))
        p.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))

        p.setFont(QFont("Consolas", 7, QFont.Bold))
        p.setPen(QColor(PALETTE["ink_secondary"]))
        p.drawText(QRectF(10.0, 3.0, w - 20.0, 12.0), Qt.AlignLeft | Qt.AlignVCenter, "STATE SEQUENCER")

        active_idx, accent_hex, fill_frac = self._active_stage()
        gap = 5.0
        pad = 8.0
        cell_w = (w - 2.0 * pad - gap * 3.0) / 4.0
        cell_y = 18.0
        cell_h = 25.0

        for i, label in enumerate(self._STAGES):
            cx = pad + i * (cell_w + gap)
            is_act = i == active_idx
            is_past = i < active_idx

            bg = QColor("#1D2228" if is_act else "#121518")
            p.fillRect(QRectF(cx, cell_y, cell_w, cell_h), bg)

            border_col = QColor(accent_hex) if is_act else QColor("#2D353C" if is_past else PALETTE["border"])
            p.setPen(QPen(border_col, 1.2 if is_act else 1.0))
            p.drawRect(QRectF(cx, cell_y, cell_w, cell_h))

            if is_act and fill_frac > 0.0:
                p.fillRect(QRectF(cx + 1.0, cell_y + cell_h - 3.5, max(2.0, (cell_w - 2.0) * fill_frac), 2.5), QColor(accent_hex))

            txt_col = accent_hex if is_act else (PALETTE["ink_secondary"] if is_past else PALETTE["ink_dim"])
            p.setFont(QFont("Consolas", 8, QFont.Bold if is_act else QFont.Normal))
            p.setPen(QColor(txt_col))
            p.drawText(QRectF(cx, cell_y, cell_w, cell_h - 2.0), Qt.AlignCenter, label)

        p.end()
