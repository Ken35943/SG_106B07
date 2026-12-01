/*
 * SG_106B07 — ESP32-S3 Precision 100 Hz HT40 CSI Transmitter Beacon (ESP-IDF v5.4+)
 * =================================================================================
 * Uses esp_timer (hardware microsecond timer) instead of vTaskDelay() so inter-packet
 * spacing stays locked at 100.0 Hz (10,000 us) or 150.0 Hz with minimal jitter.
 * Broadcasts 802.11n HT40 ESP-NOW frames to FF:FF:FF:FF:FF:FF so single or dual
 * receivers observe the EXACT same physical packet simultaneously.
 */

#include <stdint.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "nvs_flash.h"
#include "esp_mac.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_log.h"

static const char *TAG = "CSI_TX_BEACON";

#define CSI_TX_CHANNEL       6
#define CSI_TX_RATE_HZ       100   /* Raise up to 200 Hz when RX uses Binary UART */
#define CSI_TX_PERIOD_US     (1000000ULL / CSI_TX_RATE_HZ)

static const uint8_t s_broadcast_mac[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static const uint8_t s_custom_tx_mac[6] = {0x1A, 0x00, 0x00, 0x00, 0x00, 0x01};

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint64_t tx_us;
} csi_beacon_payload_t;

static volatile uint32_t s_seq = 0;
static volatile uint32_t s_send_err = 0;

static void tx_timer_cb(void *arg)
{
    (void)arg;
    csi_beacon_payload_t pkt = {
        .magic = 0x53474353U, /* "SGCS" */
        .seq   = s_seq++,
        .tx_us = (uint64_t)esp_timer_get_time(),
    };
    esp_err_t err = esp_now_send(s_broadcast_mac, (const uint8_t *)&pkt, sizeof(pkt));
    if (err != ESP_OK) {
        s_send_err++;
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT40));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CSI_TX_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, s_custom_tx_mac));

    /* Configure ESP-NOW broadcast peer at HT40 MCS0 for deterministic HT-LTF CSI */
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((uint8_t *)"pmk1234567890123"));
    esp_now_peer_info_t peer = {0};
    memcpy(peer.peer_addr, s_broadcast_mac, 6);
    peer.channel = CSI_TX_CHANNEL;
    peer.ifidx   = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));

    esp_now_rate_config_t rate_cfg = {
        .phymode = WIFI_PHY_MODE_HT40,
        .rate    = WIFI_PHY_RATE_MCS0_LGI,
        .ersu    = false,
        .dcm     = false,
    };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(s_broadcast_mac, &rate_cfg));

    const esp_timer_create_args_t timer_args = {
        .callback = &tx_timer_cb,
        .name     = "csi_tx_100hz",
    };
    esp_timer_handle_t timer = NULL;
    ESP_ERROR_CHECK(esp_timer_create(&timer_args, &timer));
    ESP_ERROR_CHECK(esp_timer_start_periodic(timer, CSI_TX_PERIOD_US));

    ESP_LOGI(TAG, "HT40 CSI TX Beacon started on ch %d @ %d Hz (MAC " MACSTR ")",
             CSI_TX_CHANNEL, CSI_TX_RATE_HZ, MAC2STR(s_custom_tx_mac));

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        ESP_LOGI(TAG, "Sent %lu beacons (errors=%lu)",
                 (unsigned long)s_seq, (unsigned long)s_send_err);
    }
}
