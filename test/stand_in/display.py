import esphome.codegen as cg
import esphome.config_validation as cv
from esphome.components import display
from esphome.const import CONF_ID

from . import ns

Panel = ns.class_("Panel", display.Display)
CONFIG_SCHEMA = display.FULL_DISPLAY_SCHEMA.extend({cv.GenerateID(): cv.declare_id(Panel)})


async def to_code(config):
    await display.register_display(cg.new_Pvariable(config[CONF_ID]), config)
