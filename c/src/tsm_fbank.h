/*
 * The front end: 16 kHz PCM in, 80 log-mel filterbank energies per 10 ms out, computed the
 * way kaldi-native-fbank does for sherpa-onnx (which v0.1 used and the model was measured
 * with): 25 ms povey window, no dither, DC removed, pre-emphasis 0.97, 512-point FFT, power
 * spectrum, Kaldi mel filters 20..7600 Hz, log with a floor, frames centred (snip_edges off)
 * with the signal mirrored at both ends.
 *
 * The window, the filters and the FFT's cosines and sines come from the model file, so no
 * libm call is made and the features are the same bits on every platform.
 */
#ifndef TSM_FBANK_H
#define TSM_FBANK_H

#include <stddef.h>

typedef struct tsm_fbank tsm_fbank;

/* `tables` is the model file's front-end block (tsm_model_frontend); it must outlive the
 * object. NULL when the block is damaged or memory runs out. */
tsm_fbank *tsm_fbank_new(const void *tables, size_t bytes);
void tsm_fbank_free(tsm_fbank *f);
void tsm_fbank_reset(tsm_fbank *f);

int tsm_fbank_dim(const tsm_fbank *f);

/* More audio, samples in -1..1. Returns 0 when out of memory (the audio is then dropped). */
int tsm_fbank_accept(tsm_fbank *f, const float *samples, size_t n);

/* No more audio: the frames that reach past the end are computed on its mirror image. */
int tsm_fbank_finish(tsm_fbank *f);

/* Frames computed since the last reset. */
int tsm_fbank_frames(const tsm_fbank *f);

/* Frame `index` (dim floats); frames below the last tsm_fbank_discard are gone. */
const float *tsm_fbank_frame(const tsm_fbank *f, int index);

/* Frames below `index` will not be asked for again. */
void tsm_fbank_discard(tsm_fbank *f, int index);

#endif
