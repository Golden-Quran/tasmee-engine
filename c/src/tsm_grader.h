/*
 * The grader's internals: what its own sources share beyond the public header. A
 * line-for-line port of the Kotlin of v0.1 (android/tasmee at tag 0.1.0), which is the
 * reference: same constants, same order of operations, same tie-breaks.
 */
#ifndef TSM_GRADER_H
#define TSM_GRADER_H

#include "tasmee.h"

/* Internal to the matcher (TasmeePhonemeAlignment). */
typedef struct {
    int *land;                 /* per expected index, the heard index it consumed, or -1 */
    int n;
    int start, end;            /* the stretch of heard that expected covers */
} tsm_alignment;

tsm_alignment tsm_align_to(const tsm_cp *expected, int n, const tsm_cp *heard, int m);
tsm_alignment tsm_align_stretch(const tsm_cp *expected, int n, const tsm_cp *heard, int m);
int tsm_substring_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m);
int tsm_prefix_cost(const tsm_cp *pattern, int n, const tsm_cp *text, int m);
void tsm_prefix_costs_from(const tsm_cp *pattern, int n, const tsm_cp *text, int m, int *out);
/* The heard slice as [*from, *to) offsets into heard; empty when *from == *to. */
void tsm_heard_slice(const tsm_skel *h, int n_heard, int prev_last, int end, int *from, int *to);
tsm_grade tsm_align_compare(const tsm_cp *expected, int n_expected, const tsm_cp *heard, int n_heard,
                            const tsm_skel *e, const tsm_skel *h, const int *land, int lo, int hi, int prev,
                            bool at_stop, bool from_start, tsm_reason *why);

#endif
