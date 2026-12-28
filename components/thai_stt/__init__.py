"""thai_stt: Thai speech to text on the board itself (ESP32-S3 with 8 MB PSRAM). No sound leaves the board.

The model (6.2 MB, 4-bit weights) and the language model (3.9 MB) lie in the chip's flash, in partitions named "model" and "words";
`esphome run` over USB writes them there. Or the model comes over HTTP at every start (model_url), checked against its .md5; then the
language model is built into the app itself.
The app feeds 16 kHz sound from its microphone. A voice alone begins a recording, or start() and stop() mark what to write down;
on_text brings the text. With LVGL, screen() draws everything: what the board is doing, the words as they come, how busy the chip is.
Where the models and the engine come from: CREDITS.md.
"""

import hashlib
from pathlib import Path

from esphome import automation, external_files
import esphome.codegen as cg
from esphome.components.esp32 import (
    VARIANT_ESP32S3,
    add_idf_component,
    add_idf_sdkconfig_option,
    include_builtin_idf_component,
    only_on_variant,
)
import esphome.config_validation as cv
from esphome.const import CONF_ID, CONF_MODEL
from esphome.core import CORE
from esphome.helpers import write_file_if_changed

DOMAIN = "thai_stt"
DEPENDENCIES = ["psram"]

thai_stt_ns = cg.esphome_ns.namespace("thai_stt")
ThaiStt = thai_stt_ns.class_("ThaiStt", cg.Component)
CONF_MODEL_URL = "model_url"
CONF_LANGUAGE_MODEL = "language_model"
CONF_ON_TEXT = "on_text"
CONF_ON_DONE = "on_done"
CONF_ON_CHANGE = "on_change"
CONF_PATIENCE = "patience"
CONF_LAB = "lab"
CONF_VOLTAGE_STEPS = "voltage_steps"


def for_the_screen(config):
    """ESPHome builds only those parts of LVGL that some YAML uses: screen.h draws a graph and two labels in colour."""
    if "lvgl" in CORE.loaded_integrations or "lvgl" in (CORE.raw_config or {}):
        from esphome.components.lvgl.defines import add_lv_use

        add_lv_use("chart", "label", "bar")
    return config


def file_or_url(value):
    """Fetched when the app is built, not by the board."""
    value = cv.string_strict(value)
    return cv.url(value) if value.startswith("http") else str(CORE.relative_config_path(cv.file_(value)))


CONFIG_SCHEMA = cv.All(
    cv.Schema(
        {
            cv.GenerateID(): cv.declare_id(ThaiStt),
            # an .mmrt file for the flash; or where the board gets it at every start, with <url>.md5 beside it
            cv.Optional(CONF_MODEL): file_or_url,
            cv.Optional(CONF_MODEL_URL): cv.url,
            # an .lm file: a fifth of the mistakes go away
            cv.Optional(CONF_LANGUAGE_MODEL): file_or_url,
            # x = the text, seconds = length of the sound, took = seconds of computing
            cv.Optional(CONF_ON_TEXT): automation.validate_automation(single=True),
            # new words are on the screen and nobody is speaking: the moment for a bell
            cv.Optional(CONF_ON_DONE): automation.validate_automation(single=True),
            # somebody has closed or opened the microphone at the screen
            cv.Optional(CONF_ON_CHANGE): automation.validate_automation(single=True),
            # after so long a silence a sentence has ended, if its text is there by then. Less: the text comes sooner, but more sentences are cut in two
            cv.Optional(CONF_PATIENCE, default="900ms"): cv.All(
                cv.positive_time_period_milliseconds, cv.Range(min=cv.TimePeriod(milliseconds=600), max=cv.TimePeriod(milliseconds=900))
            ),
            # to find out why a word is wrong: every recording with its text goes out over USB
            cv.Optional(CONF_LAB, default=False): cv.boolean,
            # the chip's core gets so many steps of about 21 mV more than ESP-IDF gives it at 240 MHz, up to ESP-IDF's own limit of 1.3 V. Without
            # them a layer has a wrong number now and then: the engine's loops ask for more than other programs (mmrt/mmrt_s3.c, mmrt_s3_voltage)
            cv.Optional(CONF_VOLTAGE_STEPS, default=0): cv.int_range(min=0, max=3),
        }
    ).extend(cv.COMPONENT_SCHEMA),
    cv.has_exactly_one_key(CONF_MODEL, CONF_MODEL_URL),
    for_the_screen,
    only_on_variant(supported=[VARIANT_ESP32S3]),
)


def check_network(config):
    if CONF_MODEL_URL in config and "network" not in CORE.loaded_integrations:
        raise cv.Invalid("a model from the network needs wifi: or ethernet:", path=[CONF_MODEL_URL])
    return config


FINAL_VALIDATE_SCHEMA = check_network


def fetch(what, kind, name):
    """A local copy of a model file, after a look at its first bytes."""
    path = Path(what)
    if what.startswith("http"):
        path = external_files.compute_local_file_path(DOMAIN, what)
        external_files.download_content(what, path)
    data = path.read_bytes()
    if data[:4] != kind:
        raise cv.Invalid(f"{what} is not a {name} for this component")
    return path.resolve(), hashlib.md5(data).hexdigest()


async def to_code(config):
    var = cg.new_Pvariable(config[CONF_ID])
    await cg.register_component(var, config)
    if CONF_ON_TEXT in config:
        await automation.build_automation(
            var.get_text_trigger(),
            [(cg.std_string, "x"), (cg.float_, "seconds"), (cg.float_, "took")],
            config[CONF_ON_TEXT],
        )
    for conf, trigger in ((CONF_ON_DONE, var.get_done_trigger()), (CONF_ON_CHANGE, var.get_change_trigger())):
        if conf in config:
            await automation.build_automation(trigger, [], config[conf])
    cg.add(var.patience(config[CONF_PATIENCE]))
    if config[CONF_LAB]:
        cg.add_define("THAI_STT_LAB")
    cg.add_define("THAI_STT_VOLTAGE_STEPS", config[CONF_VOLTAGE_STEPS])
    lm = config.get(CONF_LANGUAGE_MODEL)
    files = {}
    if CONF_MODEL in config:
        files["model"], _ = fetch(config[CONF_MODEL], b"MMRT", "model")
        if lm:
            files["words"], _ = fetch(lm, b"TLM3", "language model")
        include_builtin_idf_component("esp_partition")
    else:
        cg.add(var.set_url(config[CONF_MODEL_URL]))
        cg.add_define("THAI_STT_FROM_NET")
        include_builtin_idf_component("esp_http_client")
        if lm:
            path, md5 = fetch(lm, b"TLM3", "language model")
            cg.add_define("THAI_STT_LM", str(path))
            cg.add_define("THAI_STT_LM_MD5", md5)       # a new file under the same name: compile again
    # mmrt/CMakeLists.txt reads this: the files become part of the image that is written over USB (firmware.factory.bin)
    write_file_if_changed(
        CORE.relative_build_path("thai_stt_files.cmake"),
        "".join(f'esptool_py_flash_to_partition(flash "{name}" "{path.as_posix()}")\n' for name, path in files.items()),
    )
    breaks = Path(__file__).parent / "font" / "breaks.bin"
    cg.add_define("THAI_STT_BREAKS", str(breaks.resolve()))
    cg.add_define("THAI_STT_BREAKS_MD5", hashlib.md5(breaks.read_bytes()).hexdigest())
    add_idf_component(name="mmrt", path=str(Path(__file__).parent / "mmrt"))
    add_idf_component(name="espressif/esp-dsp", ref="1.8.2")
    cg.add_build_flag("-DSTT_USE_DSP")
    # the engine reads weights and layers through the data cache in long runs: a big one with long lines waits less. The two bigger caches cost
    # 48 KB of the fast RAM
    add_idf_sdkconfig_option("CONFIG_ESP32S3_DATA_CACHE_64KB", True)
    add_idf_sdkconfig_option("CONFIG_ESP32S3_DATA_CACHE_LINE_64B", True)
    add_idf_sdkconfig_option("CONFIG_ESP32S3_INSTRUCTION_CACHE_32KB", True)
    # the engine takes 72 KB of the fast RAM, so Wi-Fi gives some back, if there is Wi-Fi: its buffers go to PSRAM and its code stays in flash
    add_idf_sdkconfig_option("CONFIG_SPIRAM_TRY_ALLOCATE_WIFI_LWIP", True)
    add_idf_sdkconfig_option("CONFIG_ESP_WIFI_IRAM_OPT", False)
    add_idf_sdkconfig_option("CONFIG_ESP_WIFI_RX_IRAM_OPT", False)
    if CONF_MODEL_URL in config:
        # 6.2 MB over Wi-Fi: lwIP's window of four packets would make the server wait after each of them
        add_idf_sdkconfig_option("CONFIG_LWIP_TCP_WND_DEFAULT", 17280)
        add_idf_sdkconfig_option("CONFIG_LWIP_TCP_RECVMBOX_SIZE", 16)
    # how busy both cores are, for the strip on the screen
    add_idf_sdkconfig_option("CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS", True)
