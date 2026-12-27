// The inner loops of the network for RISC-V processors with vectors: RVV 1.0, registers of 128 bits or more. Made for the XuanTie C908 of the K230.
// What they compute is, bit for bit, what the plain C in ../components/thai_stt/mmrt computes. mmrt.c there calls them if MMRT_RVV is defined.
#pragma once

#include "mmrt.h"

// Layer i of a model, from x to y. 1, or 0 if there are no vectors for it: then plain C has to do it. The weights of 1x1 layers are unpacked the first time and
// kept in m->wdec, where mmrt_close finds them
int mmrt_layer_rvv(mmrt_model_t *m, int i, const int8_t *x, int T_in, const int8_t *w, int8_t *y, int T_out);

// The end of a block, as mmrt_port.h describes it and under the same name: a program has one of them
void mmrt_tail_c1(const int8_t *a, const int8_t *s, const int8_t *r, int T, int C, int shift, int relu, int8_t *y);
