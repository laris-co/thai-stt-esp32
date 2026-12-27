# How fast is the recogniser on a real chip? README.md says how to run it. With ESP-IDF 5.5, for an ESP32-S3 or an ESP32-P4:
#   idf.py -B build-s3 -DIDF_TARGET=esp32s3 -DSDKCONFIG=build-s3/sdkconfig build
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(thai-stt-bench)
esptool_py_flash_to_partition(flash "words" "${CMAKE_SOURCE_DIR}/../model/thai-stt.lm")
esptool_py_flash_to_partition(flash "model" "${CMAKE_SOURCE_DIR}/../model/thai-stt.mmrt")
if(EXISTS "${CMAKE_SOURCE_DIR}/clips.bin")          # made by bench.py clips
  esptool_py_flash_to_partition(flash "clips" "${CMAKE_SOURCE_DIR}/clips.bin")
endif()
