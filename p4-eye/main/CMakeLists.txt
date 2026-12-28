set(stt "${CMAKE_CURRENT_LIST_DIR}/../../components/thai_stt")      # the same recogniser as on the ESP32-S3
idf_component_register(
  SRCS main.cpp lv_mem_psram.c ${stt}/stt.c ${stt}/beam.c ${stt}/stt_core.c
       ${stt}/mmrt/mmrt.c ${stt}/mmrt/mmrt_ref.c ${stt}/mmrt/mmrt_f32.c ${stt}/mmrt/mmrt_port.c ${stt}/mmrt/mmrt_p4.S
  INCLUDE_DIRS . ${stt} ${stt}/mmrt
  EMBED_FILES ${stt}/font/SarabunForms-Medium.ttf ${stt}/font/breaks.bin
  REQUIRES nvs_flash esp_partition esp_driver_gpio esp_driver_i2s esp_lcd esp_timer esp_mm)
# the engine on the P4's vector unit, sound features with esp-dsp
target_compile_definitions(${COMPONENT_LIB} PRIVATE MMRT_P4 MMRT_C1 MMRT_ROWDOT STT_USE_DSP)
if(LAB)      # idf.py -DLAB=1 flash: every recording goes out over USB with its text, for tools/lab.py
  target_compile_definitions(${COMPONENT_LIB} PRIVATE THAI_STT_LAB)
endif()
target_link_libraries(${COMPONENT_LIB} INTERFACE "-u lv_malloc_core")   # the linker reads this library before LVGL's, which asks for lv_mem_psram.c
