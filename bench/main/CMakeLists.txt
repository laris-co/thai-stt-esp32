set(stt "${CMAKE_CURRENT_LIST_DIR}/../../components/thai_stt")      # the recogniser of the finished boards, not a copy
set(srcs bench.c ${stt}/stt.c ${stt}/beam.c ${stt}/stt_core.c)
if(SOAK)      # idf.py -DSOAK=60: not the benchmark but soak.c, so many seconds for each line
  list(APPEND srcs soak.c)
endif()
if(LENGTHS)   # idf.py -DLENGTHS=1: every length of a recording once, against what bench.py lengths has computed
  set(files ../lengths.bin)
endif()
set(engine ${stt}/mmrt/mmrt.c ${stt}/mmrt/mmrt_ref.c ${stt}/mmrt/mmrt_f32.c)
if(IDF_TARGET STREQUAL "esp32s3")
  list(APPEND engine ${stt}/mmrt/mmrt_s3.c ${stt}/mmrt/mmrt_s3.S)
  set(defs MMRT_S3 MMRT_S3_HEAP_BUFFERS)
else()
  list(APPEND engine ${stt}/mmrt/mmrt_port.c ${stt}/mmrt/mmrt_p4.S)
  set(defs MMRT_P4 MMRT_C1 MMRT_ROWDOT)
endif()
idf_component_register(SRCS ${srcs} ${engine} INCLUDE_DIRS . ${stt} ${stt}/mmrt EMBED_FILES ${files} REQUIRES esp_mm esp_partition esp_timer esp_psram esp_rom esp_hw_support heap spi_flash freertos)
target_compile_definitions(${COMPONENT_LIB} PRIVATE STT_USE_DSP ${defs})
set_source_files_properties(${engine} PROPERTIES COMPILE_OPTIONS -O2)
if(STEPS)     # idf.py -DSTEPS=1: how long every layer takes, too (this costs a little time by itself)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE STT_TIMES)
endif()
foreach(option RUNS WRITES VOLTAGE KEEP SOAK WIDTH LENGTHS)
  # RUNS=150: every recording so often (usual: 7), to find mistakes that are rare
  # WRITES=1: another task writes into the flash all the time
  # VOLTAGE=2: the S3's core gets two steps more than ESP-IDF gives it, as with the app's voltage_steps: 2
  # WIDTH=96: the layers of the soak test have so many channels. Usual: 256
  # KEEP=200: so many KB of the fast memory are left to the recogniser. Usual: as many as beside a finished app
  if(NOT "${${option}}" STREQUAL "")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ${option}=${${option}})
  endif()
endforeach()
