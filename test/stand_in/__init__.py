"""The parts of the board that Espressif's emulator lacks: a panel that keeps its pixels, a finger, a microphone that the test speaks into, a loudspeaker that counts.

ESPHome 2026.8.1 knows the emulator's network card (OPENETH), but its driver only compiles on chips with an Ethernet port of their own: it names types that the
ESP32-S3 does not have, without using them for this card. The flags supply the names."""

import esphome.codegen as cg
import esphome.config_validation as cv

ns = cg.esphome_ns.namespace("stand_in")
CONFIG_SCHEMA = cv.Schema({})


async def to_code(config):
    for flag in ("emac_rmii_clock_mode_t=int", "EMAC_CLK_EXT_IN=0", "EMAC_CLK_OUT=1"):
        cg.add_build_flag(f"-D{flag}")
