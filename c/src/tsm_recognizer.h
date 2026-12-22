/*
 * One recognition stream: audio in, CTC tokens out. Front end, model and greedy search wired
 * the way sherpa-onnx's online zipformer2-CTC recognizer does it (what v0.1 ran on): a chunk
 * of 77 feature frames is decoded whenever more than 77 unread frames are ready, the stream
 * then moves on 64 frames; each of the chunk's 16 output frames gives its most likely token,
 * and a token is written when it is not blank and differs from the frame before.
 *
 * One thread at a time per recognizer; any number of recognizers may share a model.
 */
#ifndef TSM_RECOGNIZER_H
#define TSM_RECOGNIZER_H

#include "tsm_model.h"

typedef struct tsm_recognizer tsm_recognizer;

tsm_recognizer *tsm_recognizer_new(const tsm_model *model);
void tsm_recognizer_free(tsm_recognizer *r);

/* Back to a fresh stream (zero caches, no tokens), keeping the allocations. */
void tsm_recognizer_reset(tsm_recognizer *r);

/* More audio (16 kHz, -1..1); decodes every chunk that becomes ready. 0 = out of memory. */
int tsm_recognizer_accept(tsm_recognizer *r, const float *samples, size_t n);

/* End of the audio: the last frames are computed and what can still be decoded is. */
int tsm_recognizer_finish(tsm_recognizer *r);

/* The tokens so far: ids, the time each was first seen (seconds from the stream's start, in
 * steps of 0.04 s), and the model's probability for it at that frame. */
int tsm_recognizer_count(const tsm_recognizer *r);
const int32_t *tsm_recognizer_tokens(const tsm_recognizer *r);
const float *tsm_recognizer_times(const tsm_recognizer *r);
const float *tsm_recognizer_confidences(const tsm_recognizer *r);

/*
 * Per token, how a noon or meem was said, which its token does not tell: the model writes a
 * ghunnah and a hidden noon wherever the mushaf has one, said or not, and the encoder's rows
 * around the token still tell the two apart (tsm_nasal.h, fitted by tools/fit_nasal.py).
 * Below 0: said with no ghunnah. Above: with one, or a plain noon or meem. 0: not judged: no
 * noon, meem or hidden noon, a token whose rows have not all come yet (the three frames after
 * its own; tsm_recognizer_finish judges what is left), or a model the weights were not fitted on.
 */
const float *tsm_recognizer_nasal(const tsm_recognizer *r);
/* Whether it judges any: false with a model tsm_nasal.h was not fitted on. */
bool tsm_recognizer_judges_nasals(const tsm_recognizer *r);
/* Every token's window as it becomes whole (n floats, valid during the call): for fit_nasal. */
typedef void (*tsm_window_fn)(void *ctx, int index, const float *window, int n);
void tsm_recognizer_set_window(tsm_recognizer *r, tsm_window_fn fn, void *ctx);

/* Consecutive blank CTC frames at the end of the decoded audio (40 ms each). */
int tsm_recognizer_trailing_blanks(const tsm_recognizer *r);

/* Chunks decoded since the last reset. */
int tsm_recognizer_chunks(const tsm_recognizer *r);

/* 0 = portable kernels only (tests). */
void tsm_recognizer_set_simd(tsm_recognizer *r, int level);   /* see tsm_state_set_simd */

#endif
