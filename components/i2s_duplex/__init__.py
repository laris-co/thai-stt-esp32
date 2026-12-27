"""i2s_duplex: a codec's microphone and its loudspeaker at the same time (ESP32-S3, 16 kHz, 16 bit, mono).

ESPHome's own microphone and speaker take turns on the bus, so a board would be deaf for every sound that it makes. Here one task
reads and writes all the time: on_data brings 20 ms of sound, ring() plays a short bell. The bell lies above the sounds that a voice is told
by, and while it rings the microphone's sound goes through a filter that takes it away again.
The amplifier is switched on only while something plays: less noise in the microphone, less current.
"""

from esphome import automation, pins
import esphome.codegen as cg
from esphome.components.esp32 import VARIANT_ESP32S3, include_builtin_idf_component, only_on_variant
import esphome.config_validation as cv
from esphome.const import CONF_ID

ns = cg.esphome_ns.namespace("i2s_duplex")
I2sDuplex = ns.class_("I2sDuplex", cg.Component)

PINS = ("mclk_pin", "bclk_pin", "lrclk_pin", "din_pin", "dout_pin")
CONF_AMPLIFIER_PIN = "amplifier_pin"
CONF_ON_DATA = "on_data"

CONFIG_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.GenerateID(): cv.declare_id(I2sDuplex),
            **{cv.Required(p): pins.internal_gpio_input_pin_number if p == "din_pin" else pins.internal_gpio_output_pin_number for p in PINS},
            cv.Optional(CONF_AMPLIFIER_PIN): pins.gpio_output_pin_schema,
            # x = samples, n = how many of them (320); runs in the task that reads the bus
            cv.Required(CONF_ON_DATA): automation.validate_automation(single=True),
        }
    ).extend(cv.COMPONENT_SCHEMA),
    only_on_variant(supported=[VARIANT_ESP32S3]),
)


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    include_builtin_idf_component("esp_driver_i2s")
    cg.add(var.set_pins(*(config[p] for p in PINS)))
    if CONF_AMPLIFIER_PIN in config:
        cg.add(var.set_amplifier(await cg.gpio_pin_expression(config[CONF_AMPLIFIER_PIN])))
    await automation.build_automation(var.get_data_trigger(), [(cg.int16.operator("const").operator("ptr"), "x"), (cg.int_, "n")], config[CONF_ON_DATA])
