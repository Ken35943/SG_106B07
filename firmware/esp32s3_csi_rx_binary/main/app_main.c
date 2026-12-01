/*
 * SG_106B07 — ESP32-S3 High-Rate Binary CSI Receiver Firmware (ESP-IDF v5.4+)
 * ===========================================================================
 * Replaces ~1,800-byte ASCII CSI_DATA CSV lines with a compact 244-byte
 * binary frame (7.4x bandwidth reduction), unlocking jitter-free 100–200 Hz
 * streaming over 921,600 baud UART (or >1,000 Hz over Native USB-Serial-JTAG).
 *
 * Binary Frame Wire Format (Little-Endian, 244 bytes for 114 HT-LTF carriers):
 *   Offset  Size  Type      Field
 *   ------  ----  --------  ------------------------------------------------
 *   0       2     uint8[2]  Magic sync header: 0xAA, 0x55
 *   2       1     uint8     Flags:
 *                             bit 0 = HT40 HT-LTF 114-carrier layout
 *                             bit 1 = Manual RX gain locked
 *                             bit 2 = AGC/FFT gain fields valid
 *   3       2     uint16    pkt_id (Tx sequence or Rx monotonic counter)
 *   5       4     uint32    timestamp_us (hardware rx_ctrl.timestamp)
 *   9       1     int8      rssi (dBm)
 *   10      1     uint8     channel (Wi-Fi primary channel)
 *   11      1     uint8     agc_gain (raw PHY AGC gain index)
 *   12      1     uint8     fft_gain (raw PHY FFT gain index)
 *   13      1     uint8     n_subcarriers (114 for HT40 HT-LTF occupied set)
 *   14      228   int8[]    iq[2 * n_subcarriers]: [Q0, I0, Q1, I1, ...]
 *   242     2     uint16    crc16 (CRC-16/CCITT-FALSE over bytes [2..241])
 *
 * Architecture:
 *   - Wi-Fi CSI callback runs on Wi-Fi task → packs 244B frame → enqueues to
 *     FreeRTOS queue (zero blocking inside Wi-Fi stack).
 *   - Dedicated TX-to-Host task pinned to Core 1 drains queue to UART0 or
 *     USB-Serial-JTAG.
 *   - Optional auto-lock manual RX gain after 100 packets eliminates the
 *     +/- 6 dB AGC compensation-lag glitch at the physical layer.
 */

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdio.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "nvs_flash.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_log.h"
#include "driver/uart.h"
#if CONFIG_CSI_USE_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#endif

/* ── Wire Protocol Constants ──────────────────────────────────────────────── */
#define CSI_MAGIC_0          0xAA
#define CSI_MAGIC_1          0x55
#define CSI_FLAG_HT40_HTLTF  (1U << 0)
#define CSI_FLAG_GAIN_LOCKED (1U << 1)
#define CSI_FLAG_GAIN_VALID  (1U << 2)

#define HT40_RAW_BYTES       384  /* 192 complex IQ pairs (LLTF 64 + HT-LTF 128) */
#define HT40_LLTF_PAIRS      64
#define HT40_HTLTF_PAIRS     128
#define HT40_OCCUPIED_COUNT  114  /* k in [-58,-2] U [2,58] */
#define CSI_FRAME_BYTES            (14 + 2 * HT40_OCCUPIED_COUNT + 2)  /* 244 bytes */
#define CSI_QUEUE_DEPTH            64
#define CSI_BEACON_MAGIC           0x53474353U /* "SGCS" */
#define ESPNOW_USER_PAYLOAD_OFFSET 15

/* Strong declarations for Espressif ESP32-S3 PHY manual RX gain APIs (verified in libphy.a for v5.4.4) */
#if CONFIG_IDF_TARGET_ESP32S3
extern void phy_fft_scale_force(bool force_en, uint8_t force_value);
extern void phy_force_rx_gain(int force_en, int force_value);
#endif

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint64_t tx_us;
} csi_beacon_payload_t;

typedef struct __attribute__((packed)) {
    uint8_t  magic[2];
    uint8_t  flags;
    uint16_t pkt_id;
    uint32_t timestamp_us;
    int8_t   rssi;
    uint8_t  channel;
    uint8_t  agc_gain;
    int8_t   fft_gain;
    uint8_t  n_subcarriers;
    int8_t   iq[2 * HT40_OCCUPIED_COUNT];
    uint16_t crc16;
} csi_bin_frame_t;

_Static_assert(sizeof(csi_bin_frame_t) == CSI_FRAME_BYTES, "csi_bin_frame_t size mismatch");

/* ── Global State ─────────────────────────────────────────────────────────── */
static QueueHandle_t s_frame_queue = NULL;
static uint8_t s_occupied_pair_idx[HT40_OCCUPIED_COUNT];
static volatile bool s_gain_locked = false;

#if CONFIG_CSI_AUTO_LOCK_GAIN
#define GAIN_CAL_SAMPLES 100
static uint8_t s_agc_samples[GAIN_CAL_SAMPLES];
static int8_t  s_fft_samples[GAIN_CAL_SAMPLES];
static uint32_t s_gain_cal_cnt = 0;

static uint8_t median_u8(const uint8_t *vals, size_t n)
{
    uint8_t buf[GAIN_CAL_SAMPLES];
    memcpy(buf, vals, n);
    for (size_t i = 1; i < n; ++i) {
        uint8_t key = buf[i];
        size_t j = i;
        while (j > 0 && buf[j - 1] > key) {
            buf[j] = buf[j - 1];
            --j;
        }
        buf[j] = key;
    }
    return buf[n / 2];
}

static int8_t median_i8(const int8_t *vals, size_t n)
{
    int8_t buf[GAIN_CAL_SAMPLES];
    memcpy(buf, vals, n);
    for (size_t i = 1; i < n; ++i) {
        int8_t key = buf[i];
        size_t j = i;
        while (j > 0 && buf[j - 1] > key) {
            buf[j] = buf[j - 1];
            --j;
        }
        buf[j] = key;
    }
    return buf[n / 2];
}
#endif

#if CONFIG_CSI_FILTER_MAC_ENABLE
static uint8_t s_target_mac[6] = {0};
#endif

/* ── CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) ───────────────────────── */
static uint16_t crc16_ccitt(const uint8_t *data, size_t len)
{
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= ((uint16_t)data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000) {
                crc = (uint16_t)((crc << 1) ^ 0x1021);
            } else {
                crc <<= 1;
            }
        }
    }
    return crc;
}

/* Precompute the exact 114 occupied HT-LTF complex-pair indices matching
 * scripts/csi_dsp.py::ht40_htltf_layout():
 *   raw_buf has 192 IQ pairs (0..63 = LLTF, 64..191 = HT-LTF).
 *   For j in [0..127], physical k = (j < 64) ? j : (j - 128).
 *   Occupied set: 2 <= |k| <= 58  -->  114 carriers in exact FFT order.
 */
static void init_ht40_occupied_map(void)
{
    int out = 0;
    for (int j = 0; j < HT40_HTLTF_PAIRS; ++j) {
        int k = (j < 64) ? j : (j - 128);
        int abs_k = (k < 0) ? -k : k;
        if (abs_k >= 2 && abs_k <= 58) {
            s_occupied_pair_idx[out++] = (uint8_t)(HT40_LLTF_PAIRS + j);
        }
    }
}

#if CONFIG_CSI_FILTER_MAC_ENABLE
static bool parse_mac_str(const char *str, uint8_t out[6])
{
    unsigned int b[6];
    if (sscanf(str, "%x:%x:%x:%x:%x:%x",
               &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        out[i] = (uint8_t)b[i];
    }
    return true;
}
#endif

/* ── Wi-Fi CSI Callback (non-blocking) ────────────────────────────────────── */
static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || info->len < HT40_RAW_BYTES) {
        return;
    }

#if CONFIG_CSI_FILTER_MAC_ENABLE
    if (memcmp(info->mac, s_target_mac, 6) != 0) {
        return;
    }
#endif

    /* Verified ESP32-S3 ESP-IDF v5.4 rx_ctrl byte offsets (from libesp_csi_gain_ctrl.a):
     * byte 22 = signed int8_t fft_gain, byte 23 = uint8_t agc_gain. */
    const uint8_t *rx_ctrl_bytes = (const uint8_t *)&info->rx_ctrl;
    int8_t  fft_gain = (int8_t)rx_ctrl_bytes[22];
    uint8_t agc_gain = rx_ctrl_bytes[23];

#if CONFIG_CSI_AUTO_LOCK_GAIN && CONFIG_IDF_TARGET_ESP32S3
    if (!s_gain_locked && s_gain_cal_cnt < GAIN_CAL_SAMPLES) {
        s_agc_samples[s_gain_cal_cnt] = agc_gain;
        s_fft_samples[s_gain_cal_cnt] = fft_gain;
        s_gain_cal_cnt++;
        if (s_gain_cal_cnt >= GAIN_CAL_SAMPLES) {
            uint8_t med_agc = median_u8(s_agc_samples, GAIN_CAL_SAMPLES);
            int8_t  med_fft = median_i8(s_fft_samples, GAIN_CAL_SAMPLES);
            phy_force_rx_gain(1, (int)med_agc);
            phy_fft_scale_force(true, (uint8_t)med_fft);
            s_gain_locked = true;
        }
    }
#endif

    /* Extract Tx-synchronized sequence ID from ESP-NOW beacon payload so
     * dual receivers align identically on the exact same over-the-air frame. */
    uint16_t pkt_id = info->rx_seq;
    if (info->payload != NULL && info->payload_len >= sizeof(csi_beacon_payload_t)) {
        bool found = false;
        if (info->payload_len >= ESPNOW_USER_PAYLOAD_OFFSET + sizeof(csi_beacon_payload_t)) {
            csi_beacon_payload_t beacon;
            memcpy(&beacon, info->payload + ESPNOW_USER_PAYLOAD_OFFSET, sizeof(beacon));
            if (beacon.magic == CSI_BEACON_MAGIC) {
                pkt_id = (uint16_t)(beacon.seq & 0xFFFFU);
                found = true;
            }
        }
        if (!found) {
            size_t limit = info->payload_len - sizeof(csi_beacon_payload_t);
            for (size_t off = 0; off <= limit; ++off) {
                csi_beacon_payload_t beacon;
                memcpy(&beacon, info->payload + off, sizeof(beacon));
                if (beacon.magic == CSI_BEACON_MAGIC) {
                    pkt_id = (uint16_t)(beacon.seq & 0xFFFFU);
                    break;
                }
            }
        }
    }

    csi_bin_frame_t frame;
    frame.magic[0]      = CSI_MAGIC_0;
    frame.magic[1]      = CSI_MAGIC_1;
    frame.flags         = CSI_FLAG_HT40_HTLTF | CSI_FLAG_GAIN_VALID |
                          (s_gain_locked ? CSI_FLAG_GAIN_LOCKED : 0U);
    frame.pkt_id        = pkt_id;
    frame.timestamp_us  = info->rx_ctrl.timestamp;
    frame.rssi          = (int8_t)info->rx_ctrl.rssi;
    frame.channel       = (uint8_t)info->rx_ctrl.channel;
    frame.agc_gain      = agc_gain;
    frame.fft_gain      = fft_gain;
    frame.n_subcarriers = HT40_OCCUPIED_COUNT;

    /* Extract 114 occupied HT-LTF IQ pairs directly (no ASCII conversion) */
    const int8_t *raw = info->buf;
    for (int i = 0; i < HT40_OCCUPIED_COUNT; ++i) {
        int pair_offset = (int)s_occupied_pair_idx[i] * 2;
        frame.iq[2 * i]     = raw[pair_offset];      /* Q */
        frame.iq[2 * i + 1] = raw[pair_offset + 1];  /* I */
    }

    /* CRC over bytes [2 .. 241] */
    frame.crc16 = crc16_ccitt(((const uint8_t *)&frame) + 2, CSI_FRAME_BYTES - 4);

    /* Non-blocking push: drop newest if host link is saturated */
    xQueueSend(s_frame_queue, &frame, 0);
}

/* ── Dedicated Host Streaming Task (Core 1) ───────────────────────────────── */
static void host_stream_task(void *arg)
{
    csi_bin_frame_t frame;
    while (1) {
        if (xQueueReceive(s_frame_queue, &frame, portMAX_DELAY) == pdTRUE) {
#if CONFIG_CSI_USE_USB_SERIAL_JTAG
            usb_serial_jtag_write_bytes((const char *)&frame, sizeof(frame), pdMS_TO_TICKS(10));
#else
            uart_write_bytes(UART_NUM_0, (const char *)&frame, sizeof(frame));
#endif
        }
    }
}

static void init_host_transport(void)
{
#if CONFIG_CSI_USE_USB_SERIAL_JTAG
    usb_serial_jtag_driver_config_t usb_cfg = {
        .tx_buffer_size = 8192,
        .rx_buffer_size = 512,
    };
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb_cfg));
#else
    const uart_config_t uart_cfg = {
        .baud_rate  = CONFIG_CSI_UART_BAUD_RATE,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 512, 16384, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_NUM_0, &uart_cfg));
#endif
}

static void init_wifi_csi(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT40));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_CSI_WIFI_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

    /* Enable ESP-NOW reception so broadcast beacons trigger CSI cleanly */
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((uint8_t *)"pmk1234567890123"));

    wifi_csi_config_t csi_cfg = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = true,
        .channel_filter_en = false,
#if CONFIG_CSI_MANUAL_SCALE
        .manu_scale        = true,
        .shift             = CONFIG_CSI_MANUAL_SHIFT,
#else
        .manu_scale        = false,
        .shift             = 0,
#endif
        .dump_ack_en       = false,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }

    init_ht40_occupied_map();
#if CONFIG_CSI_FILTER_MAC_ENABLE
    parse_mac_str(CONFIG_CSI_TX_MAC_ADDR, s_target_mac);
#endif

    s_frame_queue = xQueueCreate(CSI_QUEUE_DEPTH, sizeof(csi_bin_frame_t));
    configASSERT(s_frame_queue != NULL);

    /* Silence ESP_LOG on UART0 once binary streaming begins so text logs never corrupt frames */
    esp_log_level_set("*", ESP_LOG_NONE);

    init_host_transport();
    xTaskCreatePinnedToCore(host_stream_task, "csi_host_tx", 4096, NULL, 10, NULL, 1);
    init_wifi_csi();
}
