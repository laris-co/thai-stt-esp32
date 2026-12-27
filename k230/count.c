// A plugin for QEMU: counts the instructions that a program runs, all of them and exactly, and tells the program how many when it asks. This is not a time:
// QEMU does not know how long a chip takes for an instruction.
//   qemu-riscv64 -plugin build/count.so build/riscv64/thai-stt -i ...
// The program asks with a system call that Linux does not have (main.c, COUNT). It cannot ask the processor: rdinstret and rdcycle give it the PC's clock here.
#include <qemu-plugin.h>
#include <stdio.h>

#define COUNT 0x4b323330
QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;
static qemu_plugin_u64 count;

static void block(struct qemu_plugin_tb *tb, void *unused)      // some instructions that always run together, one after the other, seen for the first time
{
    qemu_plugin_register_vcpu_tb_exec_inline_per_vcpu(tb, QEMU_PLUGIN_INLINE_ADD_U64, count, qemu_plugin_tb_n_insns(tb));
}

static bool asked(unsigned cpu, int64_t number, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7, uint64_t a8,
                  int64_t *answer, void *unused)
{
    if (number != COUNT) return false;
    *answer = qemu_plugin_u64_sum(count);
    return true;
}

static void end(void *unused)                                  // seen with -d plugin
{
    char line[64];
    snprintf(line, sizeof(line), "count.so: %llu instructions\n", (unsigned long long)qemu_plugin_u64_sum(count));
    qemu_plugin_outs(line);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    count = qemu_plugin_scoreboard_u64(qemu_plugin_scoreboard_new(sizeof(uint64_t)));
    qemu_plugin_register_vcpu_tb_trans_cb(id, block, NULL);
    qemu_plugin_register_vcpu_syscall_filter_cb(id, asked, NULL);
    qemu_plugin_register_atexit_cb(id, end, NULL);
    return 0;
}
