/*
 * The JNI side of org.goldenquran.tasmee.TasmeeNative: every Kotlin class of the library is
 * a thin wrapper over these calls into c/include/tasmee.h.
 *
 * Strings cross as UTF-16 and become code points here. Every character the grader meets is
 * in the BMP, so the offsets it returns (cuts, heard starts) are the same in both.
 * No call keeps a JNIEnv or a local reference past its return.
 */
#include "tasmee.h"

#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define JNI(type, name) JNIEXPORT type JNICALL Java_org_goldenquran_tasmee_TasmeeNative_##name

/* ---- strings ------------------------------------------------------------------------------ */

static void to_cps(JNIEnv *env, jstring s, tsm_buf *out) {
    if (!s) return;
    const jsize n = (*env)->GetStringLength(env, s);
    const jchar *u = (*env)->GetStringChars(env, s, NULL);
    if (!u) return;
    for (jsize i = 0; i < n; i++) {
        tsm_cp c = u[i];
        if (c >= 0xD800 && c < 0xDC00 && i + 1 < n && u[i + 1] >= 0xDC00 && u[i + 1] < 0xE000)
            c = 0x10000 + ((c - 0xD800) << 10) + (u[++i] - 0xDC00);
        tsm_buf_push(out, c);
    }
    (*env)->ReleaseStringChars(env, s, u);
}

static jstring to_jstring(JNIEnv *env, const tsm_cp *s, int n) {
    jchar *u = tsm_xalloc(sizeof(jchar) * 2 * (size_t)(n > 0 ? n : 1));
    jsize m = 0;
    for (int i = 0; i < n; i++) {
        tsm_cp c = s[i];
        if (c >= 0x10000 && c <= 0x10FFFF) {
            c -= 0x10000;
            u[m++] = (jchar)(0xD800 + (c >> 10));
            u[m++] = (jchar)(0xDC00 + (c & 0x3FF));
        } else u[m++] = (jchar)(c <= 0xFFFF ? c : 0xFFFD);
    }
    jstring out = (*env)->NewString(env, u, m);
    free(u);
    return out;
}

static void throw_state(JNIEnv *env, const char *message) {
    jclass cls = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (cls) (*env)->ThrowNew(env, cls, message);
}

/* ---- TasmeeScript, TasmeePhonemeText -------------------------------------------------------- */

JNI(jstring, scriptConvert)(JNIEnv *env, jclass cls, jstring tokens) {
    (void)cls;
    tsm_buf in = {0}, out = {0};
    to_cps(env, tokens, &in);
    tsm_script_convert(in.p, in.n, &out);
    jstring s = to_jstring(env, out.p, out.n);
    tsm_buf_free(&in);
    tsm_buf_free(&out);
    return s;
}

JNI(jboolean, scriptIsConsonant)(JNIEnv *env, jclass cls, jstring token) {
    (void)cls;
    tsm_buf in = {0};
    to_cps(env, token, &in);
    const jboolean is = tsm_script_is_consonant(in.p, in.n);
    tsm_buf_free(&in);
    return is;
}

JNI(jstring, readable)(JNIEnv *env, jclass cls, jstring phonemes) {
    (void)cls;
    tsm_buf in = {0}, out = {0};
    to_cps(env, phonemes, &in);
    tsm_text_readable(in.p, in.n, &out);
    jstring s = to_jstring(env, out.p, out.n);
    tsm_buf_free(&in);
    tsm_buf_free(&out);
    return s;
}

/* ---- TasmeePhonemeSpans --------------------------------------------------------------------- */

/* { int[] (sura, ayah) pairs, String[] phonemes, int[] cuts per row, int[] all cuts }, or null. */
JNI(jobjectArray, parseSpans)(JNIEnv *env, jclass cls, jbyteArray json) {
    (void)cls;
    const jsize bytes = (*env)->GetArrayLength(env, json);
    jbyte *data = (*env)->GetByteArrayElements(env, json, NULL);
    if (!data) return NULL;
    tsm_table *table = tsm_table_parse((const char *)data, (size_t)bytes);
    (*env)->ReleaseByteArrayElements(env, json, data, JNI_ABORT);
    if (!table) return NULL;

    const int n = tsm_table_size(table);
    int total = 0;
    tsm_span span;
    int sura, ayah;
    for (int i = 0; i < n; i++) {
        tsm_table_row(table, i, &sura, &ayah, &span);
        total += span.n_cuts;
    }
    jclass string_class = (*env)->FindClass(env, "java/lang/String");
    jclass object_class = (*env)->FindClass(env, "java/lang/Object");
    jintArray keys = (*env)->NewIntArray(env, 2 * n);
    jobjectArray phonemes = (*env)->NewObjectArray(env, n, string_class, NULL);
    jintArray counts = (*env)->NewIntArray(env, n);
    jintArray cuts = (*env)->NewIntArray(env, total);
    jobjectArray out = (*env)->NewObjectArray(env, 4, object_class, NULL);
    if (keys && phonemes && counts && cuts && out) {
        for (int i = 0, at = 0; i < n; i++) {
            tsm_table_row(table, i, &sura, &ayah, &span);
            const jint key[2] = {sura, ayah}, count = span.n_cuts;
            (*env)->SetIntArrayRegion(env, keys, 2 * i, 2, key);
            (*env)->SetIntArrayRegion(env, counts, i, 1, &count);
            (*env)->SetIntArrayRegion(env, cuts, at, span.n_cuts, (const jint *)span.cuts);
            at += span.n_cuts;
            jstring p = to_jstring(env, span.phonemes, span.n);
            (*env)->SetObjectArrayElement(env, phonemes, i, p);
            (*env)->DeleteLocalRef(env, p);
        }
        (*env)->SetObjectArrayElement(env, out, 0, keys);
        (*env)->SetObjectArrayElement(env, out, 1, phonemes);
        (*env)->SetObjectArrayElement(env, out, 2, counts);
        (*env)->SetObjectArrayElement(env, out, 3, cuts);
    } else out = NULL;
    tsm_table_free(table);
    return out;
}

/* ---- TasmeePhonemeMatcher ------------------------------------------------------------------- */

/*
 * { cursor, matched, heardLength, spanLength, remainderLength, prefixLength, repeated,
 *   remainderStart, words, then per word: wordIndex, grade, expFrom, expTo, heardFrom, heardTo,
 *   endHeard }. heard_out[0] is the heard text the word offsets and remainderStart index
 * (repeats set aside).
 */
JNI(jintArray, grade)(JNIEnv *env, jclass cls, jstring expected, jintArray cuts, jstring heard, jboolean complete,
                      jstring before, jobjectArray heard_out) {
    (void)cls;
    tsm_buf e = {0}, h = {0}, b = {0};
    to_cps(env, expected, &e);
    to_cps(env, heard, &h);
    to_cps(env, before, &b);
    const jsize n_cuts = (*env)->GetArrayLength(env, cuts);
    jint *c = (*env)->GetIntArrayElements(env, cuts, NULL);
    jintArray out = NULL;
    if (c) {
        tsm_ayah_result *r = tsm_matcher_grade(e.p, e.n, (const int *)c, n_cuts, h.p, h.n, complete, b.p, b.n);
        (*env)->ReleaseIntArrayElements(env, cuts, c, JNI_ABORT);
        const int n = 9 + 7 * r->n_words;
        jint *v = tsm_xalloc(sizeof(jint) * (size_t)n);
        v[0] = r->cursor; v[1] = r->matched; v[2] = r->heard_length; v[3] = r->span_length;
        v[4] = r->remainder_length; v[5] = r->prefix_length; v[6] = r->repeated;
        v[7] = r->remainder_start; v[8] = r->n_words;
        for (int i = 0; i < r->n_words; i++) {
            const tsm_word_result *w = &r->words[i];
            jint *o = v + 9 + 7 * i;
            o[0] = w->word_index; o[1] = w->grade; o[2] = w->exp_from; o[3] = w->exp_to;
            o[4] = w->heard_from; o[5] = w->heard_to; o[6] = w->end_heard;
        }
        out = (*env)->NewIntArray(env, n);
        if (out) (*env)->SetIntArrayRegion(env, out, 0, n, v);
        free(v);
        jstring hs = to_jstring(env, r->heard, r->heard_len);
        (*env)->SetObjectArrayElement(env, heard_out, 0, hs);
        tsm_ayah_result_free(r);
    }
    tsm_buf_free(&e);
    tsm_buf_free(&h);
    tsm_buf_free(&b);
    return out;
}

/* ---- TasmeePhonemeLane ---------------------------------------------------------------------- */

typedef struct {
    JNIEnv *env;
    jobject spans;              /* TasmeeNative.Spans */
    jmethodID phonemes, cuts;
    jclass cls;                 /* TasmeeNative, for log() */
    jmethodID log;
    tsm_buf p;
    int *c;
    int cap;
} lane_ctx;

/* The app's span lookup. The row stays valid until the next call, which is all the lane asks. */
static bool lane_spans(void *ctx, int sura, int ayah, tsm_span *out) {
    lane_ctx *l = ctx;
    JNIEnv *env = l->env;
    if ((*env)->ExceptionCheck(env)) return false;
    jstring p = (*env)->CallObjectMethod(env, l->spans, l->phonemes, (jint)sura, (jint)ayah);
    if ((*env)->ExceptionCheck(env) || !p) return false;
    jintArray c = (*env)->CallObjectMethod(env, l->spans, l->cuts);
    if ((*env)->ExceptionCheck(env) || !c) { (*env)->DeleteLocalRef(env, p); return false; }
    l->p.n = 0;
    to_cps(env, p, &l->p);
    const jsize n = (*env)->GetArrayLength(env, c);
    if (n > l->cap) {
        l->c = tsm_xrealloc(l->c, sizeof(int) * (size_t)n);
        l->cap = n;
    }
    (*env)->GetIntArrayRegion(env, c, 0, n, (jint *)l->c);
    (*env)->DeleteLocalRef(env, p);
    (*env)->DeleteLocalRef(env, c);
    out->phonemes = l->p.p;
    out->n = l->p.n;
    out->cuts = l->c;
    out->n_cuts = n;
    return true;
}

static void lane_log(void *ctx, int level, const char *line) {
    lane_ctx *l = ctx;
    JNIEnv *env = l->env;
    if ((*env)->ExceptionCheck(env)) return;
    tsm_buf cps = {0};
    tsm_utf8_decode(line, strlen(line), &cps);
    jstring s = to_jstring(env, cps.p, cps.n);
    tsm_buf_free(&cps);
    if (s) (*env)->CallStaticVoidMethod(env, l->cls, l->log, (jint)level, s);
    (*env)->DeleteLocalRef(env, s);
}

#define WORD_STATUS 7
#define WORD_EXCLUDED 8
#define WORD_TA_END 16
#define WORD_REASON_SHIFT 5    /* three bits: tsm_reason */

/*
 * One TasmeePhonemeLane.judge. meta is the session: { ayahs, then per ayah: number, complete,
 * words, one int per word (status | WORD_EXCLUDED | WORD_TA_END | reason << WORD_REASON_SHIFT) }, rewritten in place with
 * what the lane decided. spoken_out, one slot per word in session order, gets the spoken text
 * of every word the lane wrote one for (the others stay null). carry[0] is the lane's carry,
 * in and out. Returns the Outcome's ordinal.
 */
JNI(jint, laneJudge)(JNIEnv *env, jclass cls, jobject spans, jobjectArray carry, jobjectArray shown, jboolean debug, jintArray meta,
                     jint sura, jstring text, jboolean is_final, jboolean judge_tail, jobjectArray spoken_out) {
    jclass spans_class = (*env)->GetObjectClass(env, spans);
    lane_ctx ctx = {0};
    ctx.env = env;
    ctx.spans = spans;
    ctx.phonemes = (*env)->GetMethodID(env, spans_class, "phonemes", "(II)Ljava/lang/String;");
    ctx.cuts = (*env)->GetMethodID(env, spans_class, "cuts", "()[I");
    ctx.cls = cls;
    ctx.log = (*env)->GetStaticMethodID(env, cls, "log", "(ILjava/lang/String;)V");
    if (!ctx.phonemes || !ctx.cuts || !ctx.log) return 0;

    const jsize n_meta = (*env)->GetArrayLength(env, meta);
    jint *m = (*env)->GetIntArrayElements(env, meta, NULL);
    if (!m) return 0;
    /* meta is [ayat, then per ayah: number, complete, words, a flag per word]: every ayah it
     * counts has to be there whole, since the verdicts are written back at the same places. */
    {
        bool whole = n_meta >= 1 && m[0] >= 0;
        jsize at = 1;
        for (int a = 0; whole && a < m[0]; a++) {
            whole = at + 3 <= n_meta && m[at + 2] >= 0 && m[at + 2] <= n_meta - (at + 3);
            if (whole) at += 3 + m[at + 2];
        }
        if (!whole) {
            (*env)->ReleaseIntArrayElements(env, meta, m, JNI_ABORT);
            return 0;
        }
    }

    /* A word's spoken length of -1 marks "not written by the lane": the lane never reads
     * spoken text, it only sets it. */
    tsm_session *session = tsm_session_new();
    for (int at = 1, a = 0; a < m[0] && at + 3 <= n_meta; a++) {
        const int n_words = m[at + 2];
        const int idx = tsm_session_add_ayah(session, m[at], n_words);
        session->ayahs[idx].complete = m[at + 1] != 0;
        for (int w = 0; w < n_words && at + 3 + w < n_meta; w++) {
            tsm_word *word = &session->ayahs[idx].words[w];
            const jint f = m[at + 3 + w];
            word->status = (tsm_word_status)(f & WORD_STATUS);
            word->excluded = (f & WORD_EXCLUDED) != 0;
            word->ta_end = (f & WORD_TA_END) != 0;
            word->reason = (tsm_reason)((f >> WORD_REASON_SHIFT) & 7);
            word->spoken_len = -1;
        }
        at += 3 + n_words;
    }

    tsm_buf said = {0}, carried = {0};
    to_cps(env, text, &said);
    jstring carry_in = (*env)->GetObjectArrayElement(env, carry, 0);
    to_cps(env, carry_in, &carried);

    tsm_lane *lane = tsm_lane_new(lane_spans, &ctx);
    tsm_lane_set_log(lane, lane_log, &ctx, debug);
    tsm_lane_set_carry(lane, carried.p, carried.n);
    jintArray shown_in = (*env)->GetObjectArrayElement(env, shown, 0);
    if (shown_in) {
        jint *v = (*env)->GetIntArrayElements(env, shown_in, NULL);
        if (v) {
            tsm_lane_set_shown(lane, (const int *)v, (int)(*env)->GetArrayLength(env, shown_in));
            (*env)->ReleaseIntArrayElements(env, shown_in, v, JNI_ABORT);
        }
    }
    const tsm_outcome outcome = tsm_lane_judge(lane, session, sura, said.p, said.n, is_final, judge_tail);

    if (!(*env)->ExceptionCheck(env)) {
        int n_carry = 0;
        const tsm_cp *c = tsm_lane_carry(lane, &n_carry);
        jstring carry_out = to_jstring(env, c, n_carry);
        (*env)->SetObjectArrayElement(env, carry, 0, carry_out);
        (*env)->DeleteLocalRef(env, carry_out);
        int n_shown = 0;
        const int *v = tsm_lane_shown(lane, &n_shown);
        jintArray shown_out = v ? (*env)->NewIntArray(env, n_shown) : NULL;
        if (shown_out) (*env)->SetIntArrayRegion(env, shown_out, 0, n_shown, (const jint *)v);
        (*env)->SetObjectArrayElement(env, shown, 0, shown_out);
        for (int at = 1, a = 0, flat = 0; a < session->n; a++) {
            const tsm_ayah *ayah = &session->ayahs[a];
            m[at + 1] = ayah->complete;
            for (int w = 0; w < ayah->n_words; w++, flat++) {
                const tsm_word *word = &ayah->words[w];
                m[at + 3 + w] = (jint)word->status | (word->excluded ? WORD_EXCLUDED : 0) | (word->ta_end ? WORD_TA_END : 0) |
                                ((jint)word->reason << WORD_REASON_SHIFT);
                if (word->spoken_len < 0) continue;
                jstring s = to_jstring(env, word->spoken, word->spoken_len);
                (*env)->SetObjectArrayElement(env, spoken_out, flat, s);
                (*env)->DeleteLocalRef(env, s);
            }
            at += 3 + ayah->n_words;
        }
    }
    (*env)->ReleaseIntArrayElements(env, meta, m, 0);
    tsm_lane_free(lane);
    tsm_session_free(session);
    tsm_buf_free(&said);
    tsm_buf_free(&carried);
    tsm_buf_free(&ctx.p);
    free(ctx.c);
    return (jint)outcome;
}

/* ---- TasmeeAyahLocator ---------------------------------------------------------------------- */

JNI(jlong, locatorNew)(JNIEnv *env, jclass cls, jintArray keys, jobjectArray phonemes, jintArray counts, jintArray cuts) {
    (void)cls;
    const int n = (*env)->GetArrayLength(env, counts);
    const jsize n_cuts = (*env)->GetArrayLength(env, cuts);
    jint *k = (*env)->GetIntArrayElements(env, keys, NULL);
    jint *cn = (*env)->GetIntArrayElements(env, counts, NULL);
    jint *c = (*env)->GetIntArrayElements(env, cuts, NULL);
    /* Two keys and a text a row, and every row's cuts inside the array of them. */
    bool whole = k && cn && c && (*env)->GetArrayLength(env, keys) >= 2 * (jsize)n && (*env)->GetArrayLength(env, phonemes) >= n;
    for (jsize i = 0, at = 0; whole && i < n; i++) {
        whole = cn[i] >= 0 && cn[i] <= n_cuts - at;
        if (whole) at += cn[i];
    }
    if (!whole) {
        if (k) (*env)->ReleaseIntArrayElements(env, keys, k, JNI_ABORT);
        if (cn) (*env)->ReleaseIntArrayElements(env, counts, cn, JNI_ABORT);
        if (c) (*env)->ReleaseIntArrayElements(env, cuts, c, JNI_ABORT);
        return 0;
    }
    tsm_locator_row *rows = tsm_xalloc(sizeof(tsm_locator_row) * (size_t)(n ? n : 1));
    tsm_buf *text = tsm_xalloc(sizeof(tsm_buf) * (size_t)(n ? n : 1));
    for (int i = 0, at = 0; i < n; i++) {
        memset(&text[i], 0, sizeof text[i]);
        jstring p = (*env)->GetObjectArrayElement(env, phonemes, i);
        to_cps(env, p, &text[i]);
        (*env)->DeleteLocalRef(env, p);
        rows[i].sura = k[2 * i];
        rows[i].ayah = k[2 * i + 1];
        rows[i].phonemes = text[i].p;
        rows[i].n = text[i].n;
        rows[i].cuts = (const int *)c + at;
        rows[i].n_cuts = cn[i];
        at += cn[i];
    }
    tsm_locator *loc = tsm_locator_new(rows, n);
    for (int i = 0; i < n; i++) tsm_buf_free(&text[i]);
    free(text);
    free(rows);
    (*env)->ReleaseIntArrayElements(env, keys, k, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, counts, cn, JNI_ABORT);
    (*env)->ReleaseIntArrayElements(env, cuts, c, JNI_ABORT);
    return (jlong)(intptr_t)loc;
}

JNI(void, locatorFree)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    tsm_locator_free((tsm_locator *)(intptr_t)handle);
}

JNI(jint, locatorSize)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    return tsm_locator_size((const tsm_locator *)(intptr_t)handle);
}

/* { kind, sura, ayah, word, heardStart } */
JNI(jintArray, locatorLocate)(JNIEnv *env, jclass cls, jlong handle, jstring heard) {
    (void)cls;
    tsm_buf h = {0};
    to_cps(env, heard, &h);
    const tsm_locate_result r = tsm_locator_locate((tsm_locator *)(intptr_t)handle, h.p, h.n);
    tsm_buf_free(&h);
    const jint v[5] = {r.kind, r.sura, r.ayah, r.word, r.heard_start};
    jintArray out = (*env)->NewIntArray(env, 5);
    if (out) (*env)->SetIntArrayRegion(env, out, 0, 5, v);
    return out;
}

/* ---- TasmeeStreamingPolicy ------------------------------------------------------------------ */

JNI(jint, policyChunkSamples)(JNIEnv *env, jclass cls, jint rate) {
    (void)env; (void)cls;
    return tsm_policy_chunk_samples(rate);
}

JNI(jboolean, policyReportDue)(JNIEnv *env, jclass cls, jlong fed, jlong last, jint rate) {
    (void)env; (void)cls;
    return tsm_policy_report_due(fed, last, rate);
}

JNI(jboolean, policyMicLooksSilent)(JNIEnv *env, jclass cls, jfloat peak) {
    (void)env; (void)cls;
    return tsm_policy_mic_looks_silent(peak);
}

JNI(jboolean, policySilentLongEnough)(JNIEnv *env, jclass cls, jlong fed, jint rate) {
    (void)env; (void)cls;
    return tsm_policy_silent_long_enough(fed, rate);
}

JNI(void, policyPcm16ToFloat)(JNIEnv *env, jclass cls, jshortArray shorts, jint count, jfloatArray out) {
    (void)cls;
    if (count <= 0 || count > (*env)->GetArrayLength(env, shorts) || count > (*env)->GetArrayLength(env, out)) return;
    jshort *in = (*env)->GetPrimitiveArrayCritical(env, shorts, NULL);
    jfloat *o = in ? (*env)->GetPrimitiveArrayCritical(env, out, NULL) : NULL;
    if (o) tsm_policy_pcm16_to_float(in, count, o);
    if (o) (*env)->ReleasePrimitiveArrayCritical(env, out, o, 0);
    if (in) (*env)->ReleasePrimitiveArrayCritical(env, shorts, in, JNI_ABORT);
}

/* ---- TasmeeEngine --------------------------------------------------------------------------- */

static jlong model_handle(JNIEnv *env, tsm_model *m, const char *error) {
    if (!m) throw_state(env, error ? error : "model load failed");
    return (jlong)(intptr_t)m;
}

JNI(jlong, modelLoadPath)(JNIEnv *env, jclass cls, jstring path) {
    (void)cls;
    /* Not GetStringUTFChars: that is modified UTF-8, which no file system reads past the BMP. */
    tsm_buf cps = {0};
    to_cps(env, path, &cps);
    char *p = tsm_utf8_encode(cps.p, cps.n, NULL);
    tsm_buf_free(&cps);
    const char *error = NULL;
    tsm_model *m = tsm_model_load(p, &error);
    free(p);
    return model_handle(env, m, error);
}

JNI(jlong, modelLoadBytes)(JNIEnv *env, jclass cls, jbyteArray bytes) {
    (void)cls;
    const jsize n = (*env)->GetArrayLength(env, bytes);
    jbyte *data = (*env)->GetByteArrayElements(env, bytes, NULL);
    if (!data) return 0;
    const char *error = NULL;
    tsm_model *m = tsm_model_from_memory(data, (size_t)n, 1, &error);
    (*env)->ReleaseByteArrayElements(env, bytes, data, JNI_ABORT);
    return model_handle(env, m, error);
}

/* A model stored in an APK: the asset's file descriptor, where it starts and how long it is. */
JNI(jlong, modelLoadFd)(JNIEnv *env, jclass cls, jint fd, jlong offset, jlong length) {
    (void)cls;
    if (length <= 0) { throw_state(env, "model load failed"); return 0; }
    char *data = malloc((size_t)length);
    const char *error = "cannot read the model file";
    tsm_model *m = NULL;
    if (data) {
        jlong got = 0;
        while (got < length) {
            const ssize_t n = pread(fd, data + got, (size_t)(length - got), (off_t)(offset + got));
            if (n <= 0) break;
            got += n;
        }
        if (got == length) m = tsm_model_adopt(data, (size_t)length, &error);
        else free(data);
    }
    return model_handle(env, m, error);
}

JNI(void, modelFree)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    tsm_model_free((tsm_model *)(intptr_t)handle);
}

/* ---- tsm_audio.c: resampling, PCM16 and WAV helpers ----------------------------------------- */

JNI(jlong, resamplerNew)(JNIEnv *env, jclass cls, jint from_rate, jint to_rate) {
    (void)env; (void)cls;
    return (jlong)(intptr_t)tsm_resampler_new(from_rate, to_rate);
}

JNI(void, resamplerFree)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    tsm_resampler_free((tsm_resampler *)(intptr_t)handle);
}

JNI(void, resamplerReset)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    tsm_resampler_reset((tsm_resampler *)(intptr_t)handle);
}

JNI(jfloatArray, resamplerProcess)(JNIEnv *env, jclass cls, jlong handle, jfloatArray input, jint count) {
    (void)cls;
    tsm_resampler *r = (tsm_resampler *)(intptr_t)handle;
    if (!r || count < 0 || count > (*env)->GetArrayLength(env, input)) return (*env)->NewFloatArray(env, 0);
    const size_t cap = tsm_resampler_out_max(r, (size_t)count);
    jfloat *in = count > 0 ? (*env)->GetFloatArrayElements(env, input, NULL) : NULL;
    if (count > 0 && !in) return NULL;
    float *tmp = cap > 0 ? malloc(cap * sizeof(float)) : NULL;
    if (cap > 0 && !tmp) {
        if (in) (*env)->ReleaseFloatArrayElements(env, input, in, JNI_ABORT);
        return NULL;
    }
    const size_t n = tsm_resampler_process(r, in, (size_t)count, tmp, cap);
    if (in) (*env)->ReleaseFloatArrayElements(env, input, in, JNI_ABORT);
    jfloatArray out = (*env)->NewFloatArray(env, (jsize)n);
    if (out && n > 0) (*env)->SetFloatArrayRegion(env, out, 0, (jsize)n, tmp);
    free(tmp);
    return out;
}

JNI(jfloatArray, resamplerFlush)(JNIEnv *env, jclass cls, jlong handle) {
    (void)cls;
    tsm_resampler *r = (tsm_resampler *)(intptr_t)handle;
    if (!r) return (*env)->NewFloatArray(env, 0);
    const size_t cap = tsm_resampler_flush_max(r);
    float *tmp = cap > 0 ? malloc(cap * sizeof(float)) : NULL;
    if (cap > 0 && !tmp) return NULL;
    const size_t n = tsm_resampler_flush(r, tmp, cap);
    jfloatArray out = (*env)->NewFloatArray(env, (jsize)n);
    if (out && n > 0) (*env)->SetFloatArrayRegion(env, out, 0, (jsize)n, tmp);
    free(tmp);
    return out;
}

JNI(jbyteArray, floatToPcm16Le)(JNIEnv *env, jclass cls, jfloatArray input, jint count) {
    (void)cls;
    if (count <= 0 || count > (*env)->GetArrayLength(env, input)) return (*env)->NewByteArray(env, 0);
    jbyteArray out = (*env)->NewByteArray(env, count * 2);
    if (!out) return NULL;
    jfloat *in = (*env)->GetPrimitiveArrayCritical(env, input, NULL);
    jbyte *o = in ? (*env)->GetPrimitiveArrayCritical(env, out, NULL) : NULL;
    if (o) tsm_float_to_pcm16_le(in, (size_t)count, (uint8_t *)o);
    if (o) (*env)->ReleasePrimitiveArrayCritical(env, out, o, 0);
    if (in) (*env)->ReleasePrimitiveArrayCritical(env, input, in, JNI_ABORT);
    return out;
}

JNI(jbyteArray, wavHeader)(JNIEnv *env, jclass cls, jint sample_rate, jint data_bytes) {
    (void)cls;
    uint8_t hdr[44];
    tsm_wav_header(hdr, sample_rate, data_bytes > 0 ? (uint32_t)data_bytes : 0u);
    jbyteArray out = (*env)->NewByteArray(env, 44);
    if (out) (*env)->SetByteArrayRegion(env, out, 0, 44, (const jbyte *)hdr);
    return out;
}

JNI(jfloatArray, readPcm16WavBytes)(JNIEnv *env, jclass cls, jbyteArray wav) {
    (void)cls;
    const jsize bytes = (*env)->GetArrayLength(env, wav);
    jbyte *data = (*env)->GetByteArrayElements(env, wav, NULL);
    if (!data) return NULL;
    int sr = 0, ch = 0, bits = 0;
    size_t off = 0, dbytes = 0;
    jfloatArray out = NULL;
    if (tsm_wav_parse((const uint8_t *)data, (size_t)bytes, &sr, &ch, &bits, &off, &dbytes) && bits == 16) {
        const size_t n = dbytes / 2;
        float *pcm = malloc(sizeof(float) * (n ? n : 1));
        if (pcm) {
            const uint8_t *body = (const uint8_t *)data + off;
            for (size_t i = 0; i < n; i++)
                pcm[i] = (float)(int16_t)((uint16_t)body[2 * i] | ((uint16_t)body[2 * i + 1] << 8)) / 32768.0f;
            out = (*env)->NewFloatArray(env, (jsize)n);
            if (out && n > 0) (*env)->SetFloatArrayRegion(env, out, 0, (jsize)n, pcm);
            free(pcm);
        }
    }
    (*env)->ReleaseByteArrayElements(env, wav, data, JNI_ABORT);
    return out;
}

JNI(jlong, engineNew)(JNIEnv *env, jclass cls, jlong model) {
    (void)env; (void)cls;
    return (jlong)(intptr_t)tsm_engine_new((const tsm_model *)(intptr_t)model);
}

JNI(void, engineFree)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    tsm_engine_free((tsm_engine *)(intptr_t)handle);
}

/* Hands every queued event to a TasmeeNative.Events. */
static void drain(JNIEnv *env, tsm_engine *e, jobject events) {
    jclass c = (*env)->GetObjectClass(env, events);
    jmethodID partial = (*env)->GetMethodID(env, c, "onPartial", "(Ljava/lang/String;)V");
    jmethodID final = (*env)->GetMethodID(env, c, "onFinal", "(Ljava/lang/String;)V");
    jmethodID level = (*env)->GetMethodID(env, c, "onLevel", "(FZ)V");
    jmethodID error = (*env)->GetMethodID(env, c, "onError", "(Ljava/lang/String;)V");
    tsm_event ev;
    while (partial && final && level && error && !(*env)->ExceptionCheck(env) && tsm_engine_poll(e, &ev)) {
        if (ev.kind == TSM_EVENT_LEVEL) {
            (*env)->CallVoidMethod(env, events, level, (jfloat)ev.level, (jboolean)ev.speech);
            continue;
        }
        jstring s = ev.kind == TSM_EVENT_ERROR ? (*env)->NewStringUTF(env, ev.reason) : to_jstring(env, ev.text, ev.n);
        if (s) (*env)->CallVoidMethod(env, events, ev.kind == TSM_EVENT_PARTIAL ? partial : ev.kind == TSM_EVENT_FINAL ? final : error, s);
        (*env)->DeleteLocalRef(env, s);
    }
    (*env)->DeleteLocalRef(env, c);
}

JNI(void, engineFeed)(JNIEnv *env, jclass cls, jlong handle, jfloatArray samples, jint n, jobject events) {
    (void)cls;
    tsm_engine *e = (tsm_engine *)(intptr_t)handle;
    if (n < 0 || n > (*env)->GetArrayLength(env, samples)) return;
    jfloat *pcm = (*env)->GetFloatArrayElements(env, samples, NULL);
    if (!pcm) return;
    tsm_engine_feed(e, pcm, (size_t)n);
    (*env)->ReleaseFloatArrayElements(env, samples, pcm, JNI_ABORT);
    drain(env, e, events);
}

JNI(void, engineEnd)(JNIEnv *env, jclass cls, jlong handle, jobject events) {
    (void)cls;
    tsm_engine *e = (tsm_engine *)(intptr_t)handle;
    tsm_engine_end(e);
    drain(env, e, events);
}

/* The expected rows in order: each one's phonemes, how many cuts it has, and all the cuts. No
 * rows: nothing is expected. */
JNI(void, engineExpect)(JNIEnv *env, jclass cls, jlong handle, jobjectArray phonemes, jintArray counts, jintArray cuts) {
    (void)cls;
    enum { MAX_ROWS = 8 };
    tsm_buf text[MAX_ROWS] = {{0}};
    tsm_span rows[MAX_ROWS] = {{0}};
    const jsize given = (*env)->GetArrayLength(env, phonemes);
    const int n = given < MAX_ROWS ? given : MAX_ROWS;
    const jsize n_cuts = (*env)->GetArrayLength(env, cuts);
    if ((*env)->GetArrayLength(env, counts) < n) return;
    jint *each = (*env)->GetIntArrayElements(env, counts, NULL);
    jint *all = (*env)->GetIntArrayElements(env, cuts, NULL);
    if (each && all) {
        int at = 0;
        for (int i = 0; i < n; i++) {
            jstring s = (*env)->GetObjectArrayElement(env, phonemes, i);
            to_cps(env, s, &text[i]);
            (*env)->DeleteLocalRef(env, s);
            const int c = each[i] >= 0 && each[i] <= n_cuts - at ? each[i] : 0;
            rows[i] = (tsm_span){ .phonemes = text[i].p, .n = text[i].n, .cuts = (const int *)all + at, .n_cuts = c };
            at += c;
        }
        tsm_engine_expect((tsm_engine *)(intptr_t)handle, rows, n);
        for (int i = 0; i < n; i++) tsm_buf_free(&text[i]);
    }
    if (all) (*env)->ReleaseIntArrayElements(env, cuts, all, JNI_ABORT);
    if (each) (*env)->ReleaseIntArrayElements(env, counts, each, JNI_ABORT);
}

JNI(void, engineResetAyah)(JNIEnv *env, jclass cls, jlong handle) {
    (void)env; (void)cls;
    tsm_engine_reset_ayah((tsm_engine *)(intptr_t)handle);
}
