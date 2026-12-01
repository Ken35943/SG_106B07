<p align="center">
  <img src="assets/readme_hero_banner.svg" width="100%" alt="ESP32-S3 WiFi CSI Fall Detection Banner" />
</p>

<p align="center">
  <a href="https://github.com/espressif/esp-idf"><img src="https://img.shields.io/badge/ESP--IDF-v5.4.4-0F172A?style=flat-square&logo=espressif&logoColor=E7352C" alt="ESP-IDF v5.4.4" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-0F172A?style=flat-square&logo=python&logoColor=3776AB" alt="Python 3.11" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-0F172A?style=flat-square&logo=pytorch&logoColor=EE4C2C" alt="PyTorch 2.0+" /></a>
  <a href="firmware/README.md"><img src="https://img.shields.io/badge/Target-ESP32--S3%20HT40-0F172A?style=flat-square" alt="Target ESP32-S3 HT40" /></a>
  <a href="docs/SG_PROJECT_DAY_KNOWLEDGE_BASE.md"><img src="https://img.shields.io/badge/Context-SG%20Project%20Day%202026-0F172A?style=flat-square" alt="SG Project Day 2026" /></a>
</p>

<p align="center">
  <a href="#architecture">Architecture</a> &middot;
  <a href="#live-interface">Live Interface</a> &middot;
  <a href="#hardware-topology">Hardware</a> &middot;
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#verification-status">Verification</a> &middot;
  <a href="#quickstart">Quickstart</a> &middot;
  <a href="#repository-layout">Repository</a>
</p>

---

Device-free 2.4 GHz wireless sensing system for passive human activity monitoring and elderly fall detection built on a 3-node **ESP32-S3** dual-receiver array (`802.11n` HT40, Channel 6). The firmware packs 114 occupied HT-LTF subcarriers into **244-byte CRC-16 binary frames** at 100 Hz with manual PHY gain/FFT scaling locked (`0` gain-step glitches), while the host pipeline pairs causal DSP (`0.5–35 Hz` 8th-order SOS), exact gain- and subcarrier-permutation-invariant Doppler/STFT classification (`58,611` NN parameters + `300` ExtraTrees), decision-level Dual-Link fusion with automatic single-link failover, and a 3-stage long-lie verification state machine with Telegram and local buzzer alerting.

| Metric | Measured Result | Scope / Evaluation Basis |
| :--- | :--- | :--- |
| **5-Fold Real-Only OOF ROC-AUC** | **`0.9748`** (`PR-AUC 0.7775`) | 25 real recordings (`682` event-aligned windows, zero synthetic data) |
| **Worst-Case Cross-Room ROC-AUC** | **`0.9750`** (`PR-AUC 0.7763`) | Permuted 114 carriers + `0.25x` gain + `+10 dB` synthetic AGC steps |
| **25-File Streaming Replay** | **`5/5` Falls &middot; `0/20` ADL FPs** | Original & simulated new room (`25.4 ms/window` CPU, `6.8 ms` inference) |
| **Live 3-Board Hardware Telemetry** | **`99–100 Hz` &middot; `0` Glitches** | Binary 244B frames on `COM3` + `COM4` (`MANUAL_SCALE SHIFT=2`) |

---

## Architecture

<p align="center">
  <img src="assets/readme_architecture.svg" width="100%" alt="System Architecture and Dual-Link V-Topology" />
</p>

1. **244-Byte Binary Wire Protocol & Manual PHY Scale Lock**: Stock `esp-csi` ASCII frames (`~1,800 B/pkt`) saturate 921,600 baud UART around 60–75 Hz and exhibit common-mode `+/-6 dB` amplitude ping-pong when ESP32-S3 PHY auto-scale toggles. [`firmware/esp32s3_csi_rx_binary`](firmware/esp32s3_csi_rx_binary/main/app_main.c) extracts the 114 occupied HT-LTF subcarriers into a 244-byte little-endian packet with `CRC-16/CCITT-FALSE`, locks analog RX gain after 100 calibration frames, enforces `CONFIG_CSI_MANUAL_SCALE=y` (`SHIFT=2`, zero `int8` clipping), and synchronizes `pkt_id` against the [`esp32s3_csi_tx_beacon`](firmware/esp32s3_csi_tx_beacon/main/app_main.c) magic (`0x53474353`).
2. **Causal Host DSP Parity**: [`scripts/csi_dsp.py`](scripts/csi_dsp.py) runs identically across offline training and live inference: [`AGCFaultGuard`](scripts/csi_dsp.py) (with 5-packet startup median recovery), hardware `timestamp_us` reconstruction into a uniform `100 Hz` grid via [`StreamingResampler`](scripts/csi_dsp.py), quasi-causal `StreamingHampel`, and a stateful 8th-order (`4` biquad) `0.5–35 Hz` Butterworth SOS bandpass filter.
3. **Gain- & Subcarrier-Permutation-Invariant Hybrid Model**: [`scripts/room_invariant_features.py`](scripts/room_invariant_features.py) computes 34 room-normalized Doppler/SVD features and a `3 x 23 x 16` log-STFT tensor (`Common-Mode LoS`, `Top-1 Frequency-Selective SVD`, `Subcarrier-Mean PSD`) with zero drift across `0.25x–4.0x` gain changes or arbitrary subcarrier permutations. [`model/room_invariant_models.py`](model/room_invariant_models.py) blends 300 ExtraTrees (`0.5`) with a temperature-scaled (`T = 0.4996`) 58,611-parameter BiLSTM (`0.5`).
4. **Decision-Level Dual-Link Fusion & 3-Stage Long-Lie FSM**: [`scripts/dual_link.py`](scripts/dual_link.py) unwraps 16-bit `pkt_id` across `65535 -> 0`, interleaves `Rx1` and `Rx2` chronologically via `rx_monotonic` (`drain_step_workers`), applies an `OR` impact trigger with `max(snr_rx1, snr_rx2)` stillness monitoring to prevent parallel-walking blind spots, and automatically fails over to Single-Link if one board disconnects. [`scripts/fall_state_machine.py`](scripts/fall_state_machine.py) requires `2.5 s` of post-impact stillness (`CALIBRATING 10s -> IDLE/ACTIVE -> IMPACT_VERIFYING 2.5s -> FALL_CONFIRMED -> FALL_ESCALATED 15s`) to block continuous-walking false positives before firing Telegram inline alerts ([`scripts/notifier.py`](scripts/notifier.py)) and `winsound` buzzer fallback.

---

## Live Interface

<p align="center">
  <img src="assets/readme_gui_dual.png" width="49%" alt="Dual-Link 60 FPS Monitor Dashboard on COM3 and COM4" />
  <img src="assets/readme_gui_fall.png" width="49%" alt="Real Fall Confirmation in Unified Monitor" />
</p>

- **Left — Live Dual-Link V-Topology (`python scripts/realtime_unified_monitor.py --dual`)**: Precision RF-instrument workspace streaming live from `COM3` (`RX1`, `101.0 Hz`, `-50 dBm`, `AGC:40 FFT:+18 [LCK]`) and `COM4` (`RX2`, `97.0 Hz`, `-59 dBm`, `AGC:44 FFT:+17 [LCK]`) in `DUAL-90° // BINARY-244B`, displaying dual-beam causal waveforms, `114`-carrier HT-LTF waterfall, live 2D Fresnel topology, and segmented LED meters (`E_bg = 0.290 dB^2`, `0.9%` risk).
- **Right — Long-Lie Fall Confirmation (`sample_20260909_200400.csv` Replay)**: Real human forward-fall capture showing an early walking burst rejected (`WALK FPs BLOCKED = 1`, `tail SNR = 18.6x`), followed by impact detection (`p = 94.7%`, `SNR = 27.0x`), 2.5 s immobility verification, and `FALL CONFIRMED · PEAK 96.1%` (`04 ALARM` stage lit while post-fall tail settles to `5.9%`).

---

## Hardware Topology

Deployed in **Option 1 + Option 3A (Wide-Baseline V-Topology)**: the lower-gain `2–3 dBi` short omni antenna transmits (`Tx`) to provide wider vertical beamwidth and omnidirectional room illumination, while the two matched `6 dBi` receivers (`Rx1`, `Rx2`) sit apart at roughly 90° angular diversity so moving bodies perturb at least one non-orthogonal Fresnel zone without dual-link SNR asymmetry.

| Node Role | COM Port | CH343 USB Serial | eFuse / Soft MAC | Antenna | Firmware Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tx Beacon** | `COM5` | `5C38009384` | `e8:3d:c1:f2:59:74` (Soft `1A:00:00:00:00:01`) | Short omni (~2–3 dBi) | [`firmware/esp32s3_csi_tx_beacon`](firmware/esp32s3_csi_tx_beacon/main/app_main.c) |
| **Rx1 Primary** | `COM3` | `5B5E003074` | `ac:a7:04:2c:2b:e8` | External 6 dBi omni | [`firmware/esp32s3_csi_rx_binary`](firmware/esp32s3_csi_rx_binary/main/app_main.c) |
| **Rx2 Diversity** | `COM4` | `5B5E002124` | `ac:a7:04:2c:41:dc` | External 6 dBi omni | [`firmware/esp32s3_csi_rx_binary`](firmware/esp32s3_csi_rx_binary/main/app_main.c) |

- Radio settings: `2.4 GHz` Wi-Fi Channel 6 (`2437 MHz`), `802.11n` HT40 (`114` occupied HT-LTF carriers), `100 Hz` ESP-NOW broadcast, `921,600` baud UART.
- Port assignments are stored in [`config.yaml`](config.yaml) and [`config_dual.yaml`](config_dual.yaml) and can run either Dual-Link (`--dual` / `--port COM3 --port2 COM4`) or backward-compatible Single-Link (`--port COM3`).

---

## Benchmarks

All production metrics in [`model/saved/evaluation/ablation_results.json`](model/saved/evaluation/ablation_results.json) are evaluated on **25 real human ESP32-S3 recordings** (`5` forward falls on safety mat, `10` walking, `10` sitting) yielding **`682` event-aligned windows** (`78` fall, `604` non-fall) under strict recording-level 5-fold `StratifiedGroupKFold` (`*synth*.csv` excluded; all scalers/PCA fit strictly inside each fold).

| Model (5-Fold Real-Only CV) | Params | ROC-AUC | PR-AUC (Fall) | Fall F1 | Recall | Precision | Specificity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0`: Legacy Raw PCA + BiLSTM | 968,706 | 0.8205 | 0.2813 | 0.4597 | 73.1% | 33.5% | 81.3% |
| `M1`: Physics-Only Doppler | 11 | 0.9593 | 0.6295 | 0.7485 | 82.1% | 68.8% | 95.2% |
| `M2`: ExtraTrees (34 Invariant Feats) | 300 trees | 0.9616 | 0.7176 | 0.6962 | 70.5% | 68.8% | 95.9% |
| `M3`: Light 2D-CNN (STFT) | 30,007 | 0.9599 | 0.6157 | 0.7317 | 76.9% | 69.8% | 95.7% |
| `M4`: Pruned BiLSTM + Attentive Pool | 58,611 | 0.9676 | 0.6535 | 0.8144 | 87.2% | 76.4% | 96.5% |
| **`M5`: Hybrid Room-Inv Ensemble (Prod)** | **58,611** | **0.9748** | **0.7775** | **0.8121** | **85.9%** | **77.0%** | **96.7%** |

<p align="center">
  <img src="assets/ablation_comparison.png" width="49%" alt="5-Fold Real-Only Ablation Comparison" />
  <img src="assets/cross_room_stress_test.png" width="49%" alt="Cross-Room Generalization Stress Test" />
</p>

- **Cross-Room Perturbation Stress Test**: Under subcarrier permutation + `0.25x` (`-12 dB`) gain scaling + `+10 dB` synthetic AGC glitches, Legacy Raw PCA drops from `0.8205` to `0.3701` ROC-AUC (`0.0860` PR-AUC), while Hybrid `M5` holds at **`0.9750` ROC-AUC** (`0.7763` PR-AUC).
- **Event-Level Streaming Evaluation**: Strict per-fold out-of-fold streaming detects **`5/5` impact candidates**, **`4/5` confirmed falls**, and **`2/20` ADL false alarms** over `292.9 s` (`2` walking impacts suppressed by the 2.5 s stillness check). Deploying the unified production bundle [`model/saved/production_fall_model.pkl`](model/saved/production_fall_model.pkl) through [`scripts/verify_production_replay.py`](scripts/verify_production_replay.py) achieves **`5/5` falls detected** and **`0/20` ADL false alarms** in both the Original Room and Simulated New Room (`25.4 ms` total CPU time per window; `6.8 ms` inference vs `250 ms` 4 Hz budget).

---

## Verification Status

| Check / Test | Outcome | Exact Scope & Notes |
| :--- | :--- | :--- |
| `pytest -v tests/test_production_pipeline.py` | **Passed (`13/13`, exit `0`)** | DSP parity, invariance, state machine, Telegram payload, `int8` negative `fft_gain`, 16-bit `pkt_id` wraparound, Dual-Link blind-spot & failover |
| `python scripts/verify_production_replay.py` | **Passed (`179.8 s`, exit `0`)** | Original Room: `5/5` falls, `0/20` ADL FPs; Sim New Room (`0.25x` + permuted): `5/5` falls, `0/5` walking FPs |
| Live 3-Board Calibration (`COM5`->`COM3`+`COM4`) | **Verified (`13 s`, calm room)** | `100.0 Hz` on both links, `0` glitches, `0` saturations, `DUAL-90°`, `last_id=34382`, `E_bg = 0.571 / 0.060 dB^2` |
| Live Dual-Link Continuous Walk Test | **Verified (`19 s`, exit `0`)** | `RX1 96.0 Hz (1,757 pkts)` / `RX2 97.0 Hz (1,878 pkts)`, synced `last_id=47006`, `glitches=0`, peak `p_fall=0.4263`, **`0` False Alarms** |
| Live Physical Fall on Mat & Telegram Live Push | **Not run live yet** | Deferred by operator during current session; fall logic verified on 5 real falls via streaming replay & Dual-Link unit tests, Telegram verified via unit tests |

---

## Quickstart

### 1. Python Environment

```powershell
git clone https://github.com/Ken35943/SG_106B07.git
cd SG_106B07
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Firmware & Live Hardware Verification

Flash [`esp32s3_csi_tx_beacon`](firmware/esp32s3_csi_tx_beacon/main/app_main.c) (`COM5`) and [`esp32s3_csi_rx_binary`](firmware/esp32s3_csi_rx_binary/main/app_main.c) (`COM3`, `COM4`) using the full ESP-IDF v5.4 build instructions in [firmware/README.md](firmware/README.md), then verify raw 244-byte streams:

```powershell
python scripts/parse_csi.py --port COM3 --baud 921600 --protocol auto --max-packets 20
python scripts/parse_csi.py --port COM4 --baud 921600 --protocol auto --max-packets 20
```

### 3. Run Real-Time Fall Detection

Allow `~10 s` of calm room baseline immediately after opening `COM3`/`COM4` (port open triggers a hardware DTR/RTS reset and 100-packet gain lock):

```powershell
# Recommended: Dual-Link 90-degree 60 FPS GUI (COM3 + COM4 from config_dual.yaml)
python scripts/realtime_unified_monitor.py --dual

# Headless 24/7 Dual-Link terminal detector
python scripts/realtime_detect.py --dual

# Backward-compatible Single-Link modes
python scripts/realtime_unified_monitor.py --port COM3
python scripts/realtime_detect.py --port COM3

# Offline GUI replay on recorded human fall
python scripts/realtime_unified_monitor.py --replay data/raw/fall_forward/sample_20260909_200400.csv --skip-cal
```

### 4. Telegram Caregiver Alerts & Automated Test Suite

```powershell
# Optional Telegram Bot notifications (local buzzer works offline without these)
$env:TELEGRAM_BOT_TOKEN = "<botfather-token>"
python scripts/test_telegram.py --discover-chat-id
$env:TELEGRAM_CHAT_ID = "<chat-id>"
python scripts/test_telegram.py --send-test

# Re-run unit tests, 25-file replay audit, or full 5-fold benchmark
pytest -v tests/test_production_pipeline.py
python scripts/verify_production_replay.py
python model/ablation_benchmark.py
```

---

## Repository Layout

```text
SG_106B07/
├── assets/                                  # Verified benchmark plots, hardware photo, SVG diagrams & GUI captures
├── config.yaml                              # Hardware ports, DSP parameters, calibration, FSM & notifier config
├── config_dual.yaml                         # Dual-Link receiver port mapping (COM3, COM4) and runtime defaults
├── data/
│   ├── raw/                                 # Real ESP32-S3 CSI recordings (fall_forward/, walking/, sitting_down/, ...)
│   └── processed/                           # Preprocessed dataset tensors and pipeline state
├── docs/
│   └── SG_PROJECT_DAY_KNOWLEDGE_BASE.md     # Full technical engineering report and RF background notes
├── firmware/
│   ├── esp32s3_csi_tx_beacon/               # 100 Hz HT40 ESP-NOW beacon (Tx on COM5, Sync Magic 0x53474353)
│   ├── esp32s3_csi_rx_binary/               # 244 B CRC-16 CSI receiver (Rx1/Rx2 on COM3/COM4, Manual Scale)
│   └── README.md                            # Binary wire spec, auto-scale fix & ESP-IDF v5.4 build/flash guide
├── model/
│   ├── room_invariant_models.py             # Hybrid ExtraTrees + Pruned BiLSTM bundle & inference API
│   ├── ablation_benchmark.py                # Real-only 5-fold StratifiedGroupKFold benchmark & bundle trainer
│   └── saved/
│       ├── production_fall_model.pkl        # Deployed 58.6k-param hybrid ensemble + scalers + metadata
│       └── evaluation/                      # Ablation metrics, replay audit JSON & evaluation curves
├── scripts/
│   ├── parse_csi.py                         # Auto-detect Binary 244B / Legacy ASCII serial reader + CRC-16
│   ├── csi_dsp.py                           # Canonical AGCFaultGuard, 100 Hz Resampler, Hampel, 0.5-35 Hz SOS
│   ├── room_invariant_features.py           # 34 Doppler/SVD features + 3x23x16 gain/perm-invariant STFT
│   ├── fall_state_machine.py                # 10s room calibration + 3-stage Long-Lie state machine
│   ├── dual_link.py                         # Dual-port LinkWorker, pkt_id unwrap, OR+maxSNR fusion & failover
│   ├── notifier.py                          # Async Telegram Bot alerts (Acknowledge / False Alarm) & buzzer
│   ├── realtime_unified_monitor.py          # 60 FPS RF-instrument GUI (Single & Dual-Link + Waterfall)
│   ├── ui_instruments.py                    # Machined LED meters, 2D Fresnel RF map & FSM sequencer widgets
│   ├── realtime_detect.py                   # Low-overhead 24/7 headless CLI detector (Single & Dual-Link)
│   └── verify_production_replay.py          # Packet-by-packet streaming replay verification script
├── tests/
│   └── test_production_pipeline.py          # 13 unit and integration tests for DSP, protocol & Dual-Link FSM
├── requirements.txt                         # Python 3.11 runtime dependencies
└── README.md
```

---

## Technical Appendix

<details>
<summary><strong>Signal Physics & Event-Aligned Real-Fall Dataset</strong></summary>

The plots below illustrate real human fall captures vs. normal walking (`114` HT-LTF subcarriers) and the energy-thresholded event alignment used to isolate actual fall transients inside each recording rather than labeling an entire 12 s clip as positive.

<p align="center">
  <img src="assets/csi_comparison.png" width="95%" alt="CSI Amplitude Perturbation Signatures: Real Fall vs Walking" />
</p>
<p align="center">
  <img src="assets/real_falls_event_alignment.png" width="95%" alt="Event-Aligned Labeling on 5 Real ESP32-S3 Human Falls" />
</p>

</details>

<details>
<summary><strong>244-Byte Compact Binary Frame Layout (14 B Header + 228 B IQ + 2 B CRC-16)</strong></summary>

Defined identically in [`firmware/esp32s3_csi_rx_binary/main/app_main.c`](firmware/esp32s3_csi_rx_binary/main/app_main.c) and `BIN_HEADER_FMT = "<2sBHIbBBbB"` in [`scripts/parse_csi.py`](scripts/parse_csi.py):

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `2 B` | `uint8[2]` | `magic` | Sync bytes `0xAA, 0x55` |
| `2` | `1 B` | `uint8` | `flags` | Bit `0`: HT40 HT-LTF 114-carrier; Bit `1`: Manual Gain Locked; Bit `2`: Gain Telemetry Valid |
| `3` | `2 B` | `uint16` | `pkt_id` | Synchronized 16-bit sequence from Tx payload magic `0x53474353` (fallback `rx_seq`) |
| `5` | `4 B` | `uint32` | `timestamp_us` | Hardware `rx_ctrl.timestamp` in microseconds |
| `9` | `1 B` | `int8` | `rssi` | Received signal strength (dBm) |
| `10` | `1 B` | `uint8` | `channel` | Primary Wi-Fi channel (`6`) |
| `11` | `1 B` | `uint8` | `agc_gain` | PHY AGC gain index (`rx_ctrl[23]`) |
| `12` | `1 B` | `int8` | `fft_gain` | Signed PHY FFT gain index (`rx_ctrl[22]`) |
| `13` | `1 B` | `uint8` | `n_subcarriers` | `114` occupied HT-LTF carriers (`k` in `[-58, -2] U [2, 58]`) |
| `14` | `228 B` | `int8[228]` | `iq` | `[Q0, I0, Q1, I1, ..., Q113, I113]` |
| `242` | `2 B` | `uint16` | `crc16` | `CRC-16/CCITT-FALSE` (`poly=0x1021`, `init=0xFFFF`) over bytes `[2..241]` |

</details>

<details>
<summary><strong>Measured Hardware Setup & Engineering Fixes</strong></summary>

<p align="center">
  <img src="assets/hardware_setup.jpg" width="60%" alt="ESP32-S3 Hardware Assembly" />
</p>

- **Eliminating `+/-6 dB` Hardware Auto-Scale Oscillation**: Even after locking analog `agc_gain` via `phy_force_rx_gain`, ESP32-S3 PHY hardware leaves IQ bit-shift auto-scaling (`manu_scale=false`) active, toggling `fft_gain` packet-by-packet (`41.7 <-> 20.5`). Enabling `CONFIG_CSI_MANUAL_SCALE=y` with `CONFIG_CSI_MANUAL_SHIFT=2` eliminated every `+/-6.02 dB` glitch (`0` glitches, `0` `int8` saturations; `SHIFT=4` clipped at `max_abs_iq = 128`).
- **Dual-Link Synchronization Without False Failover**: Draining `Rx1` completely before `Rx2` starves the partner queue chronologically and triggers false `FAILOVER` transitions. [`DualLinkProductionDetector.drain_step_workers`](scripts/dual_link.py) merges packets from both background `LinkWorker` threads sorted by `rx_monotonic` timestamp and unwraps 16-bit `pkt_id` cleanly across `65535 -> 0`.
- **ESP-IDF v5.4 Windows Build Note**: If an Expressif install relocates (`pyvenv.cfg` pointing to an absent drive path), pass a temporary local Python shim venv pointing to `idf5.4_py3.11_env\Lib\site-packages` rather than modifying the system SDK folder.

</details>

---

## Documentation

- **Firmware Build, Wiring & Auto-Scale Reference**: [firmware/README.md](firmware/README.md)
- **Full Technical Report & Physics Derivations**: [docs/SG_PROJECT_DAY_KNOWLEDGE_BASE.md](docs/SG_PROJECT_DAY_KNOWLEDGE_BASE.md)
- **Academic Project**: Saint Gabriel's College — SG Project Day 2026 (`SG_106B07`)
