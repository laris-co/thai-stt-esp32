import esphome.codegen as cg
import esphome.config_validation as cv
from esphome.components import touchscreen
from esphome.const import CONF_ID

from . import ns

Finger = ns.class_("Finger", touchscreen.Touchscreen)
CONFIG_SCHEMA = touchscreen.touchscreen_schema("50ms").extend({cv.GenerateID(): cv.declare_id(Finger)})


async def to_code(config):
    await touchscreen.register_touchscreen(cg.new_Pvariable(config[CONF_ID]), config)
