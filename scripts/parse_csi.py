#!/usr/bin/env python3
"""
parse_csi.py — ESP32-S3 CSI Data Parser (Legacy ASCII + Compact Binary)
========================================================================

Parses raw CSI serial output from the ESP32-S3 receiver, supporting BOTH:
  1. **Legacy ASCII CSV** (stock ``esp-csi/csi_recv``):
     ``CSI_DATA,<id>,<mac>,<rssi>,...,<local_timestamp>,...,[Q0,I0,...]``
     (~1,800 bytes/packet, max ~60–75 Hz at 921,600 baud).
  2. **Compact Binary Frame** (``firmware/esp32s3_csi_rx_binary``):
     244-byte little-endian frame starting with ``0xAA 0x55``, containing
     114 pre-selected HT-LTF IQ pairs, hardware ``timestamp_us``, ``rssi``,
     ``agc_gain``, ``fft_gain``, and CRC-16/CCITT-FALSE (>350 Hz at 921,600 baud).

``CSIDataReader`` auto-detects both protocols transparently and optionally
auto-reconnects if the USB-UART link resets during 24/7 operation.
"""

from __future__ import annotations

import logging
import re
import struct
import time
from dataclasses import dataclass, field
from typing import Generator, Literal, Optional

import numpy as np
import serial

logger = logging.getLogger(__name__)

# ── ASCII Protocol Constants ─────────────────────────────────────────────────
_CSI_PREFIX = "CSI_DATA"
_FIRST_WORD_SKIP = 4  # Skip first 4 raw values (2 IQ pairs) in legacy 384-byte CSI
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")

_FIELD_NAMES = [
    "type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth",
    "smoothing", "not_sounding", "aggregation", "stbc", "fec_coding", "sgi",
    "noise_floor", "ampdu_cnt", "channel", "secondary_channel",
    "local_timestamp", "ant", "sig_len", "rx_state", "len", "first_word",
    "data",
]

# ── Binary Protocol Constants (matches firmware/esp32s3_csi_rx_binary) ───────
BIN_MAGIC = b"\xaa\x55"
BIN_HEADER_FMT = "<2sBHIbBBbB"   # magic(2), flags(1), pkt_id(2), ts_us(4), rssi(1), ch(1), agc(1), fft(1, signed), n_sub(1)
BIN_HEADER_SIZE = struct.calcsize(BIN_HEADER_FMT)  # 14 bytes
BIN_CRC_SIZE = 2
BIN_FLAG_HT40_HTLTF = 1 << 0
BIN_FLAG_GAIN_LOCKED = 1 << 1
BIN_FLAG_GAIN_VALID = 1 << 2
BIN_HT40_SUBCARRIERS = 114
BIN_HT40_IQ_LEN = 2 * BIN_HT40_SUBCARRIERS  # 228 int8 values


def crc16_ccitt(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF), matching ESP32-S3 firmware."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def encode_csi_binary_frame(
    iq_int8: np.ndarray | list[int],
    pkt_id: int = 0,
    timestamp_us: int = 0,
    rssi: int = -50,
    channel: int = 6,
    agc_gain: int = 24,
    fft_gain: int = 0,
    flags: int = BIN_FLAG_HT40_HTLTF | BIN_FLAG_GAIN_VALID,
) -> bytes:
    """Pack a CSI frame into the exact 244-byte ESP32-S3 binary wire format."""
    iq_arr = np.asarray(iq_int8, dtype=np.int8).ravel()
    if iq_arr.size % 2 != 0:
        raise ValueError("iq_int8 must have an even number of elements [Q0,I0,...]")
    n_sub = iq_arr.size // 2
    header = struct.pack(
        BIN_HEADER_FMT,
        BIN_MAGIC,
        flags & 0xFF,
        pkt_id & 0xFFFF,
        timestamp_us & 0xFFFFFFFF,
        int(np.clip(rssi, -128, 127)),
        channel & 0xFF,
        agc_gain & 0xFF,
        int(np.clip(fft_gain, -128, 127)),
        n_sub & 0xFF,
    )
    payload = iq_arr.tobytes()
    crc = crc16_ccitt(header[2:] + payload)
    return header + payload + struct.pack("<H", crc)


def parse_csi_binary_frame(frame: bytes) -> dict:
    """Decode and CRC-verify a single binary CSI frame into the unified packet dict."""
    if len(frame) < BIN_HEADER_SIZE + BIN_CRC_SIZE:
        raise ValueError(f"Binary frame too short ({len(frame)} bytes)")
    magic, flags, pkt_id, ts_us, rssi, ch, agc_gain, fft_gain, n_sub = struct.unpack_from(
        BIN_HEADER_FMT, frame, 0
    )
    if magic != BIN_MAGIC:
        raise ValueError(f"Invalid binary magic: {magic!r}")
    expected_len = BIN_HEADER_SIZE + 2 * n_sub + BIN_CRC_SIZE
    if len(frame) < expected_len:
        raise ValueError(f"Incomplete binary frame: {len(frame)} < {expected_len}")

    (rx_crc,) = struct.unpack_from("<H", frame, expected_len - BIN_CRC_SIZE)
    calc_crc = crc16_ccitt(frame[2 : expected_len - BIN_CRC_SIZE])
    if rx_crc != calc_crc:
        raise ValueError(f"CRC mismatch: got 0x{rx_crc:04x}, expected 0x{calc_crc:04x}")

    iq_bytes = frame[BIN_HEADER_SIZE : expected_len - BIN_CRC_SIZE]
    raw_data = np.frombuffer(iq_bytes, dtype=np.int8).astype(np.int32).tolist()
    return {
        "type": "CSI_BIN",
        "is_binary": True,
        "flags": flags,
        "id": int(pkt_id),
        "mac": "BIN_TX",
        "rssi": int(rssi),
        "channel": int(ch),
        "local_timestamp": int(ts_us),
        "agc_gain": int(agc_gain) if (flags & BIN_FLAG_GAIN_VALID) else None,
        "fft_gain": int(fft_gain) if (flags & BIN_FLAG_GAIN_VALID) else None,
        "gain_locked": bool(flags & BIN_FLAG_GAIN_LOCKED),
        "len": 2 * n_sub,
        "n_subcarriers": int(n_sub),
        "raw_data": raw_data,
    }


# ── Legacy ASCII parser ──────────────────────────────────────────────────────

def parse_csi_line(line: str) -> dict:
    """Parse a single legacy ASCII CSI serial output line into a structured dict."""
    line = line.strip()
    if not line.startswith(_CSI_PREFIX):
        raise ValueError(f"Line does not start with {_CSI_PREFIX!r}")

    bracket_match = _BRACKET_RE.search(line)
    if bracket_match is None:
        raise ValueError("No bracketed data payload found in line")

    raw_ints_str = bracket_match.group(1)
    raw_data = [int(v) for v in raw_ints_str.split(",")]

    header = line[: bracket_match.start()].rstrip(",")
    parts = [p.strip() for p in header.split(",")]

    result: dict = {"is_binary": False}
    for idx, name in enumerate(_FIELD_NAMES[:-1]):
        if idx < len(parts):
            result[name] = parts[idx]
    result["raw_data"] = raw_data

    for int_field in (
        "id", "rssi", "rate", "sig_mode", "mcs", "bandwidth", "smoothing",
        "not_sounding", "aggregation", "stbc", "fec_coding", "sgi",
        "noise_floor", "ampdu_cnt", "channel", "secondary_channel",
        "local_timestamp", "ant", "sig_len", "rx_state", "len", "first_word",
    ):
        if int_field in result:
            try:
                result[int_field] = int(result[int_field])
            except (ValueError, TypeError):
                pass

    return result


def extract_amplitude_phase(
    raw_data: list[int] | np.ndarray,
    is_binary: Optional[bool] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert interleaved IQ values ``[Q0, I0, Q1, I1, ...]`` to amplitude and phase.

    * Legacy 384-value ASCII frames skip the first 4 values (``first_word_invalid``),
      producing 190 subcarriers.
    * Compact binary frames already contain the 114 pre-selected HT-LTF pairs
      (228 values) with no invalid first word, producing 114 subcarriers directly.
    """
    arr = np.asarray(raw_data, dtype=np.float64)
    if is_binary is None:
        is_binary = (arr.size == BIN_HT40_IQ_LEN)
    trimmed = arr if is_binary else arr[_FIRST_WORD_SKIP:]
    if trimmed.size % 2 != 0:
        logger.debug(
            "Odd number of IQ values after trimming (%d); dropping last value",
            trimmed.size,
        )
        trimmed = trimmed[:-1]

    iq = trimmed.reshape(-1, 2)
    q_vals = iq[:, 0]
    i_vals = iq[:, 1]

    amplitude = np.sqrt(i_vals ** 2 + q_vals ** 2)
    phase = np.arctan2(q_vals, i_vals)
    return amplitude, phase


# ── CSIDataReader (Auto-detect Binary + ASCII + Auto-Reconnect) ──────────────

@dataclass
class CSIDataReader:
    """Streaming serial reader supporting legacy ASCII and compact binary CSI.

    Set ``auto_reconnect=True`` for 24/7 home monitoring so transient USB-UART
    disconnects recover cleanly without crashing the detector.
    """

    port: str
    baud_rate: int = 921_600
    timeout: float = 1.0
    protocol: Literal["auto", "ascii", "binary"] = "auto"
    auto_reconnect: bool = False
    reconnect_delay: float = 2.0
    _serial: Optional[serial.Serial] = field(default=None, init=False, repr=False)
    _rx_buf: bytearray = field(default_factory=bytearray, init=False, repr=False)

    def open(self) -> None:
        """Open the serial connection."""
        if self._serial is not None and self._serial.is_open:
            logger.debug("Serial port %s already open", self.port)
            return
        logger.info("Opening serial port %s @ %d baud (protocol=%s)", self.port, self.baud_rate, self.protocol)
        self._serial = serial.Serial(
            port=self.port,
            baudrate=self.baud_rate,
            timeout=self.timeout,
        )
        self._serial.reset_input_buffer()
        self._rx_buf.clear()

    def close(self) -> None:
        """Close the serial connection."""
        if self._serial is not None and self._serial.is_open:
            self._serial.close()
            logger.info("Closed serial port %s", self.port)
        self._serial = None
        self._rx_buf.clear()

    def _try_reconnect(self) -> bool:
        if not self.auto_reconnect:
            return False
        logger.warning("Serial link lost on %s — attempting reconnect in %.1fs...", self.port, self.reconnect_delay)
        self.close()
        time.sleep(self.reconnect_delay)
        try:
            self.open()
            logger.info("Reconnected to %s successfully", self.port)
            return True
        except Exception as exc:
            logger.warning("Reconnect to %s failed: %s", self.port, exc)
            return False

    def __enter__(self) -> "CSIDataReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        self.close()

    def _pop_from_buffer(self) -> Optional[dict]:
        """Extract the next valid binary or ASCII CSI packet from ``_rx_buf``."""
        buf = self._rx_buf
        while buf:
            bin_idx = buf.find(BIN_MAGIC) if self.protocol in ("auto", "binary") else -1
            asc_idx = buf.find(b"CSI_DATA,") if self.protocol in ("auto", "ascii") else -1

            if bin_idx == -1 and asc_idx == -1:
                # Keep tail bytes in case a magic/prefix straddles chunk boundary
                if len(buf) > 16:
                    del buf[:-16]
                return None

            # Pick whichever framing marker appears earliest in the byte stream
            use_binary = bin_idx != -1 and (asc_idx == -1 or bin_idx < asc_idx)
            if use_binary:
                if bin_idx > 0:
                    del buf[:bin_idx]
                if len(buf) < BIN_HEADER_SIZE:
                    return None
                n_sub = buf[13]
                if n_sub == 0 or n_sub > 192:
                    del buf[:2]
                    continue
                frame_len = BIN_HEADER_SIZE + 2 * n_sub + BIN_CRC_SIZE
                if len(buf) < frame_len:
                    return None
                raw_frame = bytes(buf[:frame_len])
                try:
                    pkt = parse_csi_binary_frame(raw_frame)
                    del buf[:frame_len]
                    return pkt
                except ValueError as exc:
                    logger.debug("Invalid binary CSI frame (resyncing): %s", exc)
                    del buf[:2]
                    continue
            else:
                if asc_idx > 0:
                    del buf[:asc_idx]
                nl_idx = buf.find(b"\n")
                if nl_idx == -1:
                    if len(buf) > 8192:
                        buf.clear()
                    return None
                raw_line = bytes(buf[: nl_idx + 1])
                del buf[: nl_idx + 1]
                try:
                    line = raw_line.decode("utf-8", errors="replace")
                    return parse_csi_line(line)
                except ValueError as exc:
                    logger.debug("Skipping unparseable ASCII CSI line: %s", exc)
                    continue
        return None

    def read_one(self) -> Optional[dict]:
        """Read and parse a single CSI packet (binary or ASCII, blocking up to timeout)."""
        if self._serial is None or not self._serial.is_open:
            if not self._try_reconnect():
                raise RuntimeError("Serial port is not open — call open() first")

        # Fast path: legacy pure ASCII mode uses readline directly
        if self.protocol == "ascii":
            try:
                raw_line = self._serial.readline()  # type: ignore[union-attr]
            except serial.SerialException:
                if self._try_reconnect():
                    return None
                raise
            if not raw_line:
                return None
            line = raw_line.decode("utf-8", errors="replace")
            if not line.startswith(_CSI_PREFIX):
                return None
            try:
                return parse_csi_line(line)
            except ValueError as exc:
                logger.debug("Skipping unparseable CSI line: %s", exc)
                return None

        # Auto or binary mode: chunked read into framing buffer
        pkt = self._pop_from_buffer()
        if pkt is not None:
            return pkt

        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                n_wait = self._serial.in_waiting  # type: ignore[union-attr]
                chunk = self._serial.read(max(1, min(n_wait, 4096)))  # type: ignore[union-attr]
            except serial.SerialException:
                if self._try_reconnect():
                    return None
                raise
            if chunk:
                self._rx_buf.extend(chunk)
                pkt = self._pop_from_buffer()
                if pkt is not None:
                    return pkt
            else:
                return None
        return None

    def read_stream(
        self,
        duration: float = 10.0,
        max_packets: Optional[int] = None,
    ) -> Generator[dict, None, None]:
        """Yield parsed CSI packets for *duration* seconds or *max_packets*."""
        start = time.monotonic()
        count = 0
        while time.monotonic() - start < duration:
            pkt = self.read_one()
            if pkt is not None:
                yield pkt
                count += 1
                if max_packets is not None and count >= max_packets:
                    logger.info("Reached max_packets=%d — stopping", max_packets)
                    return


# ── CLI entry point ──────────────────────────────────────────────────────────

def _main() -> None:
    """Quick smoke test: read packets (binary or ASCII) from receiver."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    parser = argparse.ArgumentParser(description="Parse ESP32-S3 CSI serial data (Binary/ASCII auto-detect)")
    parser.add_argument("--port", type=str, default="COM3", help="Serial port")
    parser.add_argument("--baud", type=int, default=921_600, help="Baud rate")
    parser.add_argument("--protocol", choices=["auto", "ascii", "binary"], default="auto")
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds to read")
    parser.add_argument("--max-packets", type=int, default=20, help="Max packets")
    args = parser.parse_args()

    with CSIDataReader(port=args.port, baud_rate=args.baud, protocol=args.protocol) as reader:
        for pkt in reader.read_stream(duration=args.duration, max_packets=args.max_packets):
            amp, _ = extract_amplitude_phase(pkt["raw_data"], is_binary=pkt.get("is_binary"))
            mode = "BIN" if pkt.get("is_binary") else "ASC"
            print(
                f"[{mode}] ID={pkt.get('id', -1):>5}  RSSI={pkt['rssi']:>4}  "
                f"ch={pkt.get('channel', -1):>2}  agc={pkt.get('agc_gain')}  "
                f"fft={pkt.get('fft_gain')}  lock={pkt.get('gain_locked')}  "
                f"subcarriers={len(amp)}  amp_mean={amp.mean():.1f}"
            )


if __name__ == "__main__":
    _main()
