"""Comprehensive unit & integration tests for the upgraded SG_106B07 production pipeline."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "model"))

from csi_dsp import (
    AGCFaultGuard,
    CausalSOSFilter,
    HT40_OCCUPIED_ENTRIES,
    StreamingHampel,
    apply_agc_guard_offline,
    causal_bandpass,
    design_bandpass_sos,
    hampel_filter,
    select_subcarriers,
    timestamps_to_seconds,
)
from fall_state_machine import FallStateMachine, RoomCalibrator, SystemState
from notifier import AlertPayload, LocalBuzzerNotifier, NotificationManager, TelegramNotifier
from parse_csi import (
    BIN_FLAG_GAIN_LOCKED,
    BIN_FLAG_GAIN_VALID,
    BIN_FLAG_HT40_HTLTF,
    CSIDataReader,
    crc16_ccitt,
    encode_csi_binary_frame,
    extract_amplitude_phase,
    parse_csi_binary_frame,
)
from room_invariant_features import (
    DEFAULT_FS,
    DEFAULT_WINDOW_SAMPLES,
    FEATURE_NAMES,
    RoomBaseline,
    estimate_recording_baseline,
    extract_window_features,
    extract_window_spectrogram,
    preprocess_raw_recording_room_invariant,
)
from room_invariant_models import (
    LightweightSpectrogramCNN,
    ProductionFallModelBundle,
    PrunedDopplerBiLSTM,
    count_parameters,
)


# ── 1. Binary & ASCII Parser Tests ───────────────────────────────────────────

def test_binary_frame_roundtrip_and_crc() -> None:
    rng = np.random.default_rng(1)
    iq = rng.integers(-60, 60, size=2 * HT40_OCCUPIED_ENTRIES, dtype=np.int8)
    frame = encode_csi_binary_frame(
        iq_int8=iq,
        pkt_id=1234,
        timestamp_us=987_654_321,
        rssi=-47,
        channel=6,
        agc_gain=26,
        fft_gain=4,
        flags=BIN_FLAG_HT40_HTLTF | BIN_FLAG_GAIN_VALID | BIN_FLAG_GAIN_LOCKED,
    )
    assert len(frame) == 244

    pkt = parse_csi_binary_frame(frame)
    assert pkt["is_binary"] is True
    assert pkt["id"] == 1234
    assert pkt["local_timestamp"] == 987_654_321
    assert pkt["rssi"] == -47
    assert pkt["agc_gain"] == 26
    assert pkt["fft_gain"] == 4
    assert pkt["gain_locked"] is True
    assert pkt["n_subcarriers"] == 114

    amp, phase = extract_amplitude_phase(pkt["raw_data"], is_binary=True)
    assert amp.shape == (114,)
    assert phase.shape == (114,)
    q = iq[0::2].astype(np.float64)
    i = iq[1::2].astype(np.float64)
    np.testing.assert_allclose(amp, np.sqrt(i * i + q * q), atol=1e-9)

    # Corrupt one byte → CRC must fail
    bad = bytearray(frame)
    bad[50] ^= 0xFF
    with pytest.raises(ValueError, match="CRC mismatch"):
        parse_csi_binary_frame(bytes(bad))


def test_auto_detect_mixed_binary_and_ascii_stream() -> None:
    iq = np.full(228, 10, dtype=np.int8)
    bin_frame = encode_csi_binary_frame(iq, pkt_id=7, timestamp_us=10000, rssi=-42)
    ascii_line = (
        b"CSI_DATA,8,1A:00:00:00:00:01,-51,11,1,0,1,1,1,0,0,0,0,-95,0,6,0,20000,0,100,0,384,0,"
        b"[" + b",".join([b"10"] * 384) + b"]\n"
    )
    reader = CSIDataReader(port="DUMMY", protocol="auto")
    reader._rx_buf.extend(b"GARBAGE_NOISE" + bin_frame + b"MORE_NOISE" + ascii_line)

    p1 = reader._pop_from_buffer()
    p2 = reader._pop_from_buffer()
    p3 = reader._pop_from_buffer()
    assert p1 is not None and p1["is_binary"] is True and p1["id"] == 7
    assert p2 is not None and p2["is_binary"] is False and p2["id"] == 8
    assert p3 is None


# ── 2. DSP Bit-Identity & AGC Guard Tests ────────────────────────────────────

def test_streaming_hampel_matches_offline_bit_for_bit() -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(25.0, 0.5, size=(120, 16))
    x[30, 4] += 18.0
    x[75, :] -= 22.0

    off = hampel_filter(x, half_window=5, n_sigmas=3.0)
    sh = StreamingHampel(half_window=5, threshold=3.0)
    emitted = []
    for row in x:
        out = sh.process(row)
        if out is not None:
            emitted.append(out)
    # Streaming emits samples [0 .. N - k - 1]
    stream_arr = np.stack(emitted)
    np.testing.assert_allclose(stream_arr, off[: len(emitted)], atol=1e-12)


def test_causal_sos_streaming_matches_offline_bit_for_bit() -> None:
    rng = np.random.default_rng(99)
    x = 30.0 + rng.normal(0.0, 2.0, size=(200, 12))
    off = causal_bandpass(x, fs=100.0, low_hz=0.5, high_hz=35.0, order=4)

    f = CausalSOSFilter(design_bandpass_sos(100.0, 0.5, 35.0, 4))
    stream_rows = [f.process(x[i : i + 1])[0] for i in range(len(x))]
    np.testing.assert_allclose(np.stack(stream_rows), off, atol=1e-12)


def test_agc_guard_suppresses_common_mode_spike_and_recovers_startup_glitch() -> None:
    rng = np.random.default_rng(5)
    base = np.full((30, 114), 30.0) + rng.normal(0, 0.4, size=(30, 114))
    base[0] *= 0.35   # Packet-0 startup glitch (like real recording 200445!)
    base[15] *= 4.0   # Mid-stream +12 dB common-mode AGC spike

    clean, n_gl = apply_agc_guard_offline(base)
    assert n_gl >= 1
    assert abs(clean[0].mean() - 30.0) < 2.0
    assert abs(clean[15].mean() - 30.0) < 2.0


# ── 3. Exact Room-Invariance Guarantees ──────────────────────────────────────

def test_exact_gain_and_subcarrier_permutation_invariance() -> None:
    csv_path = _ROOT / "data" / "raw" / "fall_forward" / "sample_20260909_200400.csv"
    df = pd.read_csv(csv_path)
    amp = df[[c for c in df.columns if c.startswith("amplitude_")]].values.astype(np.float64)
    t = timestamps_to_seconds(df["timestamp"].values.astype(np.float64))

    _, bp_orig, _ = preprocess_raw_recording_room_invariant(t, amp)
    _, bp_4x, _ = preprocess_raw_recording_room_invariant(t, amp * 4.0)
    _, bp_025x, _ = preprocess_raw_recording_room_invariant(t, amp * 0.25)

    b_orig = estimate_recording_baseline(bp_orig)
    b_4x = estimate_recording_baseline(bp_4x)
    b_025x = estimate_recording_baseline(bp_025x)

    w_orig = bp_orig[100:300]
    w_4x = bp_4x[100:300]
    w_025x = bp_025x[100:300]
    perm = np.random.default_rng(2026).permutation(w_orig.shape[1])
    w_perm = w_orig[:, perm]

    f_orig = extract_window_features(w_orig, b_orig)
    f_4x = extract_window_features(w_4x, b_4x)
    f_025x = extract_window_features(w_025x, b_025x)
    f_perm = extract_window_features(w_perm, b_orig)

    s_orig = extract_window_spectrogram(w_orig, b_orig)
    s_4x = extract_window_spectrogram(w_4x, b_4x)
    s_perm = extract_window_spectrogram(w_perm, b_orig)

    assert f_orig.shape == (len(FEATURE_NAMES),)
    assert s_orig.shape == (3, 23, 16)
    np.testing.assert_allclose(f_orig, f_4x, atol=1e-5)
    np.testing.assert_allclose(f_orig, f_025x, atol=1e-5)
    np.testing.assert_allclose(f_orig, f_perm, atol=1e-5)
    np.testing.assert_allclose(s_orig, s_4x, atol=1e-5)
    np.testing.assert_allclose(s_orig, s_perm, atol=1e-5)


# ── 4. 3-Stage Fall State Machine & Calibration Tests ────────────────────────

def _synth_block(std: float, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, std, size=(50, 114))


def test_state_machine_suppresses_walking_and_confirms_and_escalates_fall(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    audit = tmp_path / "events.jsonl"
    profile = tmp_path / "room.json"
    cal = RoomCalibrator(calibration_seconds=2.0, profile_path=profile)
    sm = FallStateMachine(
        calibrator=cal,
        fall_threshold=0.60,
        impact_snr_min=10.0,
        verify_seconds=2.5,
        settle_margin_seconds=0.5,
        stillness_snr_max=5.5,
        escalation_seconds=15.0,
        audit_log_path=audit,
    )

    # Phase 1: 2.0 s startup empty-room calibration (std ~ 0.35 -> var ~ 0.12)
    t = 0.0
    for _ in range(10):
        t += 0.25
        sm.step(t, _synth_block(0.35, rng))
    assert cal.is_calibrated is True
    assert sm.state == SystemState.IDLE
    assert profile.exists()

    # Phase 2: Vigorous continuous walking (SNR > 15x, p_fall=0.90) -> must be SUPPRESSED!
    all_ev_types = []
    for _ in range(14):  # 3.5 s of continuous walking
        t += 0.25
        evs = sm.step(t, _synth_block(1.6, rng), p_fall=0.90, window_peak_snr=20.0)
        all_ev_types.extend(e.event_type for e in evs)
    assert "IMPACT_CANDIDATE" in all_ev_types
    assert "WALK_SUPPRESSED" in all_ev_types
    assert "FALL_CONFIRMED" not in all_ev_types
    assert sm.walking_fp_suppressed >= 1

    # Phase 3: Genuine fall impact IMMEDIATELY after WALK_SUPPRESSED (no blind cooldown!)
    # followed by 2.5 s stillness -> FALL_CONFIRMED reporting peak impact confidence & SNR
    t += 0.50
    sm.step(t, _synth_block(2.2, rng), p_fall=0.92, window_peak_snr=35.0)
    assert sm.state == SystemState.IMPACT_VERIFYING

    confirmed_ev = None
    for _ in range(12):  # 3.0 s stillness on floor
        t += 0.25
        evs = sm.step(t, _synth_block(0.35, rng), p_fall=0.10, window_peak_snr=1.1)
        for e in evs:
            if e.event_type == "FALL_CONFIRMED":
                confirmed_ev = e
    assert confirmed_ev is not None
    assert confirmed_ev.p_fall >= 0.90
    assert confirmed_ev.snr >= 30.0
    assert sm.state == SystemState.FALL_CONFIRMED

    # Phase 4: Continued immobility for 15.5 s -> FALL_ESCALATED (retains peak impact stats)
    escalated_ev = None
    for _ in range(64):  # 16 s
        t += 0.25
        evs = sm.step(t, _synth_block(0.35, rng), p_fall=0.05, window_peak_snr=1.0)
        for e in evs:
            if e.event_type == "FALL_ESCALATED":
                escalated_ev = e
    assert escalated_ev is not None
    assert escalated_ev.p_fall >= 0.90
    assert escalated_ev.snr >= 30.0
    assert sm.state == SystemState.FALL_ESCALATED

    # Phase 5: Remote Telegram caregiver false-alarm cancellation
    ev_ack = sm.acknowledge_or_cancel(t, is_false_alarm=True, source="telegram")
    assert ev_ack.event_type == "FALSE_ALARM_CANCELLED"
    assert sm.state == SystemState.IDLE
    lines = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert any(r["event_type"] == "FALL_CONFIRMED" for r in lines)
    assert any(r["event_type"] == "FALL_ESCALATED" for r in lines)


# ── 5. Telegram Notifier & Offline Fallback Tests ────────────────────────────

def test_telegram_notifier_payload_and_async_manager() -> None:
    tg = TelegramNotifier(bot_token="12345:FAKE_TOKEN", chat_id="99999")
    assert tg.configured is True

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"ok": True}

    with patch("notifier.requests.post", return_value=mock_resp) as mock_post:
        mgr = NotificationManager(backends=[LocalBuzzerNotifier(enabled=False), tg], max_retries=2, retry_backoff_s=0.01)
        mgr.notify(
            AlertPayload(
                level="CONFIRMED",
                title="FALL DETECTED",
                message="Test fall alert",
                p_fall=0.91,
                snr=42.5,
                energy_db2=6.1,
                wall_time="2026-11-29 18:00:00",
            )
        )
        time.sleep(0.25)
        mgr.stop()
        assert mock_post.called
        _, kwargs = mock_post.call_args
        body = kwargs["json"]
        assert body["chat_id"] == "99999"
        assert "FALL DETECTED" in body["text"]
        assert "inline_keyboard" in body["reply_markup"]


# ── 6. Model Parameter Budget & End-to-End Streaming Replay ──────────────────

def test_lightweight_model_budgets() -> None:
    cnn_params = count_parameters(LightweightSpectrogramCNN())
    bilstm_params = count_parameters(PrunedDopplerBiLSTM())
    assert cnn_params < 50_000, f"2D-CNN too large: {cnn_params}"
    assert bilstm_params < 80_000, f"Pruned BiLSTM too large: {bilstm_params}"


def test_production_detector_resampler_no_drop_and_replay() -> None:
    bundle_path = _ROOT / "model" / "saved" / "production_fall_model.pkl"
    if not bundle_path.exists():
        pytest.skip("production_fall_model.pkl not built yet")

    from realtime_detect import ProductionRealtimeFallDetector

    det = ProductionRealtimeFallDetector(
        bundle_path=bundle_path,
        config={},
        calibration_seconds=0.0,
        beep_enabled=False,
        enable_notifications=False,
        initial_baseline=RoomBaseline(energy_bg=0.12, cm_bg=0.04, fs_bg=0.08, calibrated=True),
    )
    # Feed a 120 ms packet gap after warmup -> verify ALL interpolated rows survive
    rng = np.random.default_rng(3)
    for i in range(60):
        det.process_packet(i * 0.01, np.full(114, 30.0) + rng.normal(0, 0.2, 114))
    before = det.filt_count
    det.process_packet(0.60 + 0.12, np.full(114, 30.0) + rng.normal(0, 0.2, 114))
    assert det.filt_count - before >= 11
    det.close()
