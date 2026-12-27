# BabyTalk's MMRT engine as a local ESP-IDF component: ESPHome does not compile assembler files from a component's own folder.
idf_component_register(SRCS mmrt.c mmrt_ref.c mmrt_f32.c mmrt_s3.c mmrt_s3.S INCLUDE_DIRS . REQUIRES esp_timer heap freertos esp_hw_support)
target_compile_definitions(${COMPONENT_LIB} PUBLIC MMRT_S3 PRIVATE MMRT_S3_HEAP_BUFFERS)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2)
include(${CMAKE_SOURCE_DIR}/thai_stt_files.cmake OPTIONAL)      # written by ../__init__.py: which files go into partitions of their own
