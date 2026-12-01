# ESP32-S3 Binary CSI Firmware Guide (ESP-IDF v5.4+)

High-rate binary Channel State Information (CSI) transmitter and receiver firmware for the `SG_106B07` dual-receiver WiFi sensing array (`802.11n` HT40, Channel 6, `100 Hz` ESP-NOW broadcast).

---

## Protocol Comparison

| Metric | Legacy `esp-csi` ASCII CSV | [`esp32s3_csi_rx_binary`](esp32s3_csi_rx_binary/main/app_main.c) |
| :--- | :--- | :--- |
| **Wire Frame Size** | `~1,800 B/packet` (ASCII + LLTF + nulls) | **`244 B/packet`** (`14 B` header + `228 B` IQ + `2 B` CRC-16) |
| **Throughput @ 921,600 Baud** | `~50–75 Hz` (buffer oversubscription drops) | **`100 Hz` continuous** (`>350 Hz` theoretical headroom) |
| **Native USB-Serial-JTAG** | N/A | **`>1,000 Hz`** (`12 Mbps` USB CDC option via menuconfig) |
| **PHY Gain & FFT Scale** | Free-running hardware auto-scale (`+/-6 dB` steps) | **Locked RX gain + `CONFIG_CSI_MANUAL_SCALE=y` (`SHIFT=2`)** |
| **Dual-Rx Synchronization** | Separate local Rx sequences | **Shared 16-bit `pkt_id`** extracted from Tx magic `0x53474353` |
| **Host Compatibility** | ASCII parser only | [`../scripts/parse_csi.py`](../scripts/parse_csi.py) auto-detects Binary and ASCII |

---

## 244-Byte Binary Frame Specification

Little-endian packet layout shared verbatim with `BIN_HEADER_FMT = "<2sBHIbBBbB"` in [`../scripts/parse_csi.py`](../scripts/parse_csi.py):

| Offset | Size | Type | Field | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `2 B` | `uint8[2]` | `magic` | Sync header `0xAA, 0x55` |
| `2` | `1 B` | `uint8` | `flags` | Bit `0`: HT40 114-carrier; Bit `1`: Manual Gain Locked; Bit `2`: Gain Telemetry Valid |
| `3` | `2 B` | `uint16` | `pkt_id` | Extracted from Tx `csi_beacon_payload_t` (`magic = 0x53474353`), fallback `rx_seq` |
| `5` | `4 B` | `uint32` | `timestamp_us` | Hardware `rx_ctrl.timestamp` in microseconds |
| `9` | `1 B` | `int8` | `rssi` | Signal strength in dBm |
| `10` | `1 B` | `uint8` | `channel` | Primary Wi-Fi channel (`6`) |
| `11` | `1 B` | `uint8` | `agc_gain` | Raw PHY AGC gain index (`rx_ctrl[23]`) |
| `12` | `1 B` | `int8` | `fft_gain` | Signed raw PHY FFT gain index (`rx_ctrl[22]`) |
| `13` | `1 B` | `uint8` | `n_subcarriers` | `114` occupied HT-LTF subcarriers (`k` in `[-58, -2] U [2, 58]`) |
| `14` | `228 B` | `int8[228]` | `iq` | Interleaved `[Q0, I0, Q1, I1, ..., Q113, I113]` |
| `242` | `2 B` | `uint16` | `crc16` | `CRC-16/CCITT-FALSE` (`poly=0x1021`, `init=0xFFFF`) over bytes `[2..241]` |

---

## Hardware Auto-Scale Fix (`CONFIG_CSI_MANUAL_SCALE`)

Disassembly of ESP-IDF v5.4.4 `libesp_csi_gain_ctrl.a` and `libphy.a` confirmed that locking `phy_force_rx_gain` alone still leaves hardware IQ scaling (`manu_scale=false`) free to toggle `rx_ctrl[22]` (`int8_t fft_gain`) on a per-packet basis, producing `+/-6.02 dB` step oscillations across all 114 subcarriers even during static room calibration.

[`esp32s3_csi_rx_binary/sdkconfig.defaults`](esp32s3_csi_rx_binary/sdkconfig.defaults) and [`Kconfig.projbuild`](esp32s3_csi_rx_binary/main/Kconfig.projbuild) enforce:
- `CONFIG_CSI_MANUAL_GAIN_LOCK=y` — calibrates median `agc_gain` / `fft_gain` over the first 100 packets and locks RX gain.
- `CONFIG_CSI_MANUAL_SCALE=y` with `CONFIG_CSI_MANUAL_SHIFT=2` — freezes the FFT down-shift (`SHIFT=4` saturated `int8` IQ at `128`, whereas `SHIFT=2` measured `max_abs_iq = 41`, `0` saturations, and `0` glitches across live Dual-Link testing).
- `CONFIG_CSI_FILTER_MAC_ENABLE=y` — accepts frames strictly from Tx soft MAC `1A:00:00:00:00:01`.

---

## Build & Flash Instructions (ESP-IDF v5.4+)

### Verified Hardware Mapping

- **`COM5`** (`CH343 5C38009384`, eFuse MAC `e8:3d:c1:f2:59:74`) — Flash **`esp32s3_csi_tx_beacon`** (short 2–3 dBi antenna)
- **`COM3`** (`CH343 5B5E003074`, eFuse MAC `ac:a7:04:2c:2b:e8`) — Flash **`esp32s3_csi_rx_binary`** (`Rx1`, 6 dBi antenna)
- **`COM4`** (`CH343 5B5E002124`, eFuse MAC `ac:a7:04:2c:41:dc`) — Flash **`esp32s3_csi_rx_binary`** (`Rx2`, 6 dBi antenna)

### 1. Build & Flash Tx Beacon (`COM5`)

```powershell
cd firmware/esp32s3_csi_tx_beacon
idf.py set-target esp32s3
idf.py build
idf.py -p COM5 -b 921600 flash
```

### 2. Build & Flash Binary Receivers (`COM3` & `COM4`)

```powershell
cd firmware/esp32s3_csi_rx_binary
idf.py set-target esp32s3
# Optional: enable Native USB-Serial-JTAG or adjust CONFIG_CSI_MANUAL_SHIFT
idf.py menuconfig
idf.py build
idf.py -p COM3 -b 921600 flash
idf.py -p COM4 -b 921600 flash
```

### 3. Verify Binary Frame Stream in Python

Keep the room calm for the first ~2 seconds after opening the serial port so the 100-packet hardware gain lock completes:

```powershell
python ../scripts/parse_csi.py --port COM3 --baud 921600 --protocol auto --max-packets 50
python ../scripts/parse_csi.py --port COM4 --baud 921600 --protocol auto --max-packets 50
```

Configuration defaults for dual-receiver and single-receiver runs live in [`../config.yaml`](../config.yaml) and [`../config_dual.yaml`](../config_dual.yaml). Return to the main overview in [`../README.md`](../README.md).
