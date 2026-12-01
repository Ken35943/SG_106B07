# ESP32-S3 Binary CSI Firmware Upgrade Guide (ESP-IDF v5.4+)

## Why Upgrade?

| Metric | Legacy `esp-csi` ASCII CSV | Upgraded Binary Firmware (`esp32s3_csi_rx_binary`) |
|---|---|---|
| Frame Size | ~1,800 bytes/packet (ASCII text + LLTF + nulls) | **244 bytes/packet** (114 HT-LTF IQ pairs + CRC-16) |
| Max Rate @ 921,600 baud | ~50–75 Hz (oversubscribed, 45–132 ms drops) | **>350 Hz theoretical (100–200 Hz zero-drop)** |
| Max Rate @ Native USB-CDC | N/A | **>1,000 Hz (12 Mbps)** |
| AGC Step Glitch Mitigation | Post-hoc heuristic only | **Auto-Lock Manual RX Gain + per-packet `agc_gain`/`fft_gain` telemetry** |
| Backward Compatibility | Legacy ASCII | `scripts/parse_csi.py` **auto-detects BOTH Binary and Legacy ASCII!** |

## Build & Flash Instructions (ESP-IDF v5.4 PowerShell / Terminal)

### 1. Flash Receiver (`COM3`)
```powershell
cd firmware/esp32s3_csi_rx_binary
idf.py set-target esp32s3
# Optional: enable Native USB-Serial-JTAG or MAC filter
idf.py menuconfig
idf.py build
idf.py -p COM3 -b 921600 flash
```

### 2. Flash Transmitter (`COM5`)
```powershell
cd firmware/esp32s3_csi_tx_beacon
idf.py set-target esp32s3
idf.py build
idf.py -p COM5 -b 921600 flash
```

### 3. Verify from Python (Auto-Detects Binary or ASCII)
```powershell
python scripts/parse_csi.py --port COM3 --baud 921600 --max-packets 50
```
