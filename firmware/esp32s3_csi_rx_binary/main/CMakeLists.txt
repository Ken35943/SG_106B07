idf_component_register(
    SRCS "app_main.c"
    INCLUDE_DIRS "."
    REQUIRES esp_wifi nvs_flash esp_netif driver esp_event esp_timer
)
