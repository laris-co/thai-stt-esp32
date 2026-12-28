// A plugin for the QEMU of the C906's maker: how many instructions a program ran, all of them, told at its end. Not a time. That QEMU is older than the one of
// ../k230 and lets no program ask for the number in between (../k230/count.c), so check.sh runs a sound once and twice and takes the difference.
#include <qemu-plugin.h>
#include <stdio.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;
static qemu_plugin_u64 count;

static void block(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    qemu_plugin_register_vcpu_tb_exec_inline_per_vcpu(tb, QEMU_PLUGIN_INLINE_ADD_U64, count, qemu_plugin_tb_n_insns(tb));
}

static void end(qemu_plugin_id_t id, void *unused)
{
    char line[64];
    snprintf(line, sizeof(line), "instructions %llu\n", (unsigned long long)qemu_plugin_u64_sum(count));
    qemu_plugin_outs(line);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    count = qemu_plugin_scoreboard_u64(qemu_plugin_scoreboard_new(sizeof(uint64_t)));
    qemu_plugin_register_vcpu_tb_trans_cb(id, block);
    qemu_plugin_register_atexit_cb(id, end, NULL);
    return 0;
}
