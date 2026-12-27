"""Takes the place of components/i2s_duplex in the emulator: there is no bus. The test gives the sound and counts the bells."""

from esphome import automation
import esphome.codegen as cg
import esphome.config_validation as cv
from esphome.const import CONF_ID

AUTO_LOAD = ["stand_in"]
CONF_ON_DATA = "on_data"
Sound = cg.esphome_ns.namespace("stand_in").class_("Sound", cg.Component)
CONFIG_SCHEMA = cv.Schema(
    {cv.GenerateID(): cv.declare_id(Sound), cv.Required(CONF_ON_DATA): automation.validate_automation(single=True)}, extra=cv.ALLOW_EXTRA
).extend(cv.COMPONENT_SCHEMA)


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    await automation.build_automation(var.get_data_trigger(), [(cg.int16.operator("const").operator("ptr"), "x"), (cg.int_, "n")], config[CONF_ON_DATA])
