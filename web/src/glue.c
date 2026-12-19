/*
 * What the WebAssembly build adds to the C library: no code, only checks. tasmee.js reads the
 * library's structures straight out of the module's memory, at the offsets below; this file
 * stops compiling when a structure moves, so the two cannot drift apart unnoticed.
 */
#include <stddef.h>

#include "tasmee.h"

#define AT(type, field, offset) _Static_assert(offsetof(type, field) == (offset), #type "." #field " moved: update web/src/tasmee.js")
#define SIZE(type, bytes) _Static_assert(sizeof(type) == (bytes), #type " changed size: update web/src/tasmee.js")

_Static_assert(sizeof(void *) == 4 && sizeof(int) == 4 && sizeof(tsm_cp) == 4, "tasmee.js is written for wasm32");

AT(tsm_buf, p, 0);
AT(tsm_buf, n, 4);
SIZE(tsm_buf, 12);

AT(tsm_event, kind, 0);
AT(tsm_event, text, 4);
AT(tsm_event, n, 8);
AT(tsm_event, level, 12);
AT(tsm_event, speech, 16);
AT(tsm_event, reason, 20);
SIZE(tsm_event, 24);

AT(tsm_word, status, 0);
AT(tsm_word, reason, 4);
AT(tsm_word, excluded, 8);
AT(tsm_word, spoken, 12);
AT(tsm_word, spoken_len, 16);
SIZE(tsm_word, 20);

AT(tsm_ayah, number, 0);
AT(tsm_ayah, complete, 4);
AT(tsm_ayah, words, 8);
AT(tsm_ayah, n_words, 12);
SIZE(tsm_ayah, 16);

AT(tsm_session, ayahs, 0);
AT(tsm_session, n, 4);

AT(tsm_locate_result, kind, 0);
SIZE(tsm_locate_result, 20);

_Static_assert(TSM_EVENT_PARTIAL == 0 && TSM_EVENT_FINAL == 1 && TSM_EVENT_LEVEL == 2 && TSM_EVENT_ERROR == 3, "tsm_event_kind");
_Static_assert(TSM_WORD_PENDING == 0 && TSM_WORD_CURRENT == 1 && TSM_WORD_CORRECT == 2 && TSM_WORD_HARAKAT == 3 &&
               TSM_WORD_WRONG == 4, "tsm_word_status");
_Static_assert(TSM_REASON_NONE == 0 && TSM_REASON_VOWEL == 1 && TSM_REASON_MADD == 2 && TSM_REASON_GHUNNAH == 3 && TSM_REASON_QALQALAH == 4, "tsm_reason");
