# Thai speech to text on the ESP32-P4-EYE. With ESP-IDF 5.5:   idf.py flash monitor
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(thai-stt-p4-eye)
# both models are written along with the app, each into its partition
esptool_py_flash_to_partition(flash "model" "${CMAKE_SOURCE_DIR}/../model/thai-stt.mmrt")
esptool_py_flash_to_partition(flash "words" "${CMAKE_SOURCE_DIR}/../model/thai-stt.lm")
