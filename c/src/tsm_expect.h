/*
 * A take read against the text the reciter is expected to say (tsm_engine_expect).
 *
 * The recognizer writes each frame's likeliest token and the grader takes that as what was
 * said. Where it differs from the expected text, the model was often nearly as ready to write
 * the expected letters, and the difference is the model's, not the reciter's. So each stretch
 * where the two differ is scored twice over its own frames, from the token before it to the
 * token after it: the best CTC path that writes what was heard there, and the best that writes
 * the expected tokens. When the expected ones cost no more than TSM_EXPECT_MARGIN in
 * log-probability, they are what the take says. The margin is small on purpose: at 4 nats a
 * real word one letter off (lakum said for lahum) was read as the expected one 5 times in 15,
 * at 2 never.
 *
 * Differences of tajweed alone are left as heard (a madd of another length, a shadda for a
 * ghunnah, a plain noon for a hidden one): the model writes those signs from the text, and
 * where it goes against the text it heard something.
 *
 * Only sums and comparisons of the model's log-probabilities in a fixed order: the same bits
 * wherever the recognizer's are the same.
 */
#ifndef TSM_EXPECT_H
#define TSM_EXPECT_H

#include "tsm_model.h"

#include <stdbool.h>
#include <stdint.h>

/* How much less likely the expected tokens may be than the heard ones (nats, best path). */
#define TSM_EXPECT_MARGIN 2.0f

typedef struct tsm_expect tsm_expect;

tsm_expect *tsm_expect_new(const tsm_model *model);
void tsm_expect_free(tsm_expect *x);

/* The expected text in the model's tokens, one code point each (tsm_script_tokens); a code
 * point that is no token is left out. n = 0: nothing is expected. */
void tsm_expect_set(tsm_expect *x, const uint32_t *tokens, int n);
int tsm_expect_count(const tsm_expect *x);

/*
 * Tokens [from, to) of a take of `count` tokens (ids, times as tsm_recognizer_times gives
 * them, nasal as tsm_recognizer_nasal) with the stretches the expected text explains nearly as
 * well rewritten. lp holds the log-probabilities of frames [lp_first, lp_first + lp_frames)
 * (tsm_recognizer_log_probs). final = false leaves the take's last stretch alone: the tokens
 * after it are still to come. Returns how many tokens there are now; tsm_expect_tokens, _times
 * and _nasal give them (a rewritten token has the time its best path gives it and nasal 0).
 */
int tsm_expect_read(tsm_expect *x, const float *lp, int lp_first, int lp_frames, const int32_t *tok, const float *times,
                    const float *nasal, int from, int to, int count, bool final);
const int32_t *tsm_expect_tokens(const tsm_expect *x);
const float *tsm_expect_times(const tsm_expect *x);
const float *tsm_expect_nasal(const tsm_expect *x);
/* Stretches rewritten by the last tsm_expect_read. */
int tsm_expect_rewritten(const tsm_expect *x);

#endif
