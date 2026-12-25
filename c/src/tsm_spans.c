/*
 * TasmeePhonemeSpans: the phoneme/word-span table. Each ayah's expected phonemes, in the
 * script TasmeeScript writes the model's output in, and the offset at which each mushaf word
 * ends. Built by tools/build_tables.py (word_spans.json), one row per ayah:
 *
 *     { "1:2": { "p": "...", "cuts": [8,17,22,36] } }
 *
 * Connected speech merges words wherever idghaam or tanween bridges them, so a word owns a
 * cut point in the ayah's phoneme string rather than a slice of its own.
 *
 * The reader below is JSON for this shape only: an object of objects, the members "p"
 * (string) and "cuts" (array of integers); any other member is skipped.
 */
#include "tsm_grader.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    int sura, ayah, seq;
    tsm_cp *p;
    int n;
    int *cuts;
    int n_cuts;
} row;

struct tsm_table {
    row *rows;
    int n;
};

typedef struct {
    const unsigned char *s;
    size_t i, n;
    bool bad;
} reader;

static void ws(reader *r) {
    while (r->i < r->n && (r->s[r->i] == ' ' || r->s[r->i] == '\t' || r->s[r->i] == '\n' || r->s[r->i] == '\r')) r->i++;
}

static bool eat(reader *r, char c) {
    ws(r);
    if (r->i < r->n && r->s[r->i] == (unsigned char)c) {
        r->i++;
        return true;
    }
    return false;
}

static int hex4(reader *r) {
    if (r->i + 4 > r->n) return -1;
    int v = 0;
    for (int k = 0; k < 4; k++) {
        unsigned char c = r->s[r->i + (size_t)k];
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return -1;
        v = v * 16 + d;
    }
    r->i += 4;
    return v;
}

/* A JSON string appended to out as code points. */
static void string(reader *r, tsm_buf *out) {
    if (!eat(r, '"')) { r->bad = true; return; }
    size_t run = r->i;                       /* start of the current unescaped stretch */
    for (;;) {
        if (r->i >= r->n) { r->bad = true; return; }
        unsigned char c = r->s[r->i];
        if (c != '"' && c != '\\') { r->i++; continue; }
        tsm_utf8_decode((const char *)r->s + run, r->i - run, out);
        r->i++;
        if (c == '"') return;
        if (r->i >= r->n) { r->bad = true; return; }
        unsigned char e = r->s[r->i++];
        switch (e) {
        case '"': case '\\': case '/': tsm_buf_push(out, e); break;
        case 'b': tsm_buf_push(out, '\b'); break;
        case 'f': tsm_buf_push(out, '\f'); break;
        case 'n': tsm_buf_push(out, '\n'); break;
        case 'r': tsm_buf_push(out, '\r'); break;
        case 't': tsm_buf_push(out, '\t'); break;
        case 'u': {
            int v = hex4(r);
            if (v < 0) { r->bad = true; return; }
            tsm_cp cp = (tsm_cp)v;
            /* A surrogate pair is one code point. */
            if (v >= 0xD800 && v <= 0xDBFF && r->i + 1 < r->n && r->s[r->i] == '\\' && r->s[r->i + 1] == 'u') {
                size_t save = r->i;
                r->i += 2;
                int lo = hex4(r);
                if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + (((tsm_cp)v - 0xD800) << 10) + ((tsm_cp)lo - 0xDC00);
                else r->i = save;
            }
            tsm_buf_push(out, cp);
            break;
        }
        default: r->bad = true; return;
        }
        run = r->i;
    }
}

static void value(reader *r, int depth);

/* Skips any JSON value. */
static void value(reader *r, int depth) {
    ws(r);
    if (r->i >= r->n || depth > 32) { r->bad = true; return; }
    unsigned char c = r->s[r->i];
    if (c == '"') {
        tsm_buf tmp = {0};
        string(r, &tmp);
        tsm_buf_free(&tmp);
    } else if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        r->i++;
        if (eat(r, close)) return;
        do {
            if (c == '{') {
                tsm_buf tmp = {0};
                string(r, &tmp);
                tsm_buf_free(&tmp);
                if (!eat(r, ':')) r->bad = true;
            }
            if (r->bad) return;
            value(r, depth + 1);
            if (r->bad) return;
        } while (eat(r, ','));
        if (!eat(r, close)) r->bad = true;
    } else {
        /* number, true, false, null */
        size_t start = r->i;
        while (r->i < r->n && r->s[r->i] != ',' && r->s[r->i] != '}' && r->s[r->i] != ']' && r->s[r->i] != ' ' &&
               r->s[r->i] != '\t' && r->s[r->i] != '\n' && r->s[r->i] != '\r')
            r->i++;
        if (r->i == start) r->bad = true;
    }
}

static bool integer(reader *r, int *out) {
    ws(r);
    size_t start = r->i;
    bool neg = r->i < r->n && r->s[r->i] == '-';
    if (neg) r->i++;
    long v = 0;
    size_t digits = r->i;
    while (r->i < r->n && r->s[r->i] >= '0' && r->s[r->i] <= '9') {
        v = v * 10 + (r->s[r->i] - '0');
        if (v > 100000000L) return false;
        r->i++;
    }
    if (r->i == digits) { r->i = start; return false; }
    *out = (int)(neg ? -v : v);
    return true;
}

/* "12:34" exactly as Kotlin's "$sura:$ayah" writes it; anything else can never be looked up. */
static bool key(const tsm_buf *k, int *sura, int *ayah) {
    int v[2] = {0, 0}, part = 0, digits = 0;
    for (int i = 0; i < k->n; i++) {
        tsm_cp c = k->p[i];
        if (c == ':' && part == 0 && digits > 0) { part = 1; digits = 0; continue; }
        if (c < '0' || c > '9' || digits >= 6) return false;
        if (digits == 1 && v[part] == 0) return false;      /* leading zero */
        v[part] = v[part] * 10 + (int)(c - '0');
        digits++;
    }
    if (part != 1 || digits == 0) return false;
    *sura = v[0];
    *ayah = v[1];
    return true;
}

static int by_key(const void *a, const void *b) {
    const row *x = a, *y = b;
    if (x->sura != y->sura) return x->sura < y->sura ? -1 : 1;
    if (x->ayah != y->ayah) return x->ayah < y->ayah ? -1 : 1;
    return x->seq < y->seq ? -1 : x->seq > y->seq;
}

static bool member_is(const tsm_buf *name, const char *ascii) {
    int n = (int)strlen(ascii);
    if (name->n != n) return false;
    for (int i = 0; i < n; i++)
        if (name->p[i] != (unsigned char)ascii[i]) return false;
    return true;
}

tsm_table *tsm_table_parse(const char *json, size_t bytes) {
    reader r = {(const unsigned char *)json, 0, bytes, false};
    tsm_table *t = tsm_xalloc(sizeof *t);
    t->rows = NULL;
    t->n = 0;
    int cap = 0;
    tsm_buf name = {0};

    /* A UTF-8 byte order mark is not JSON, but files carry one. */
    if (bytes >= 3 && r.s[0] == 0xEF && r.s[1] == 0xBB && r.s[2] == 0xBF) r.i = 3;
    if (!eat(&r, '{')) r.bad = true;
    if (!r.bad && !eat(&r, '}')) {
        do {
            row w = {0, 0, t->n, NULL, 0, NULL, 0};
            tsm_buf p = {0};
            int cuts_cap = 0;
            bool has_p = false, has_cuts = false;
            name.n = 0;
            string(&r, &name);
            bool usable = !r.bad && key(&name, &w.sura, &w.ayah);
            if (!eat(&r, ':') || !eat(&r, '{')) r.bad = true;
            if (!r.bad && !eat(&r, '}')) {
                do {
                    name.n = 0;
                    string(&r, &name);
                    if (!eat(&r, ':')) r.bad = true;
                    if (r.bad) break;
                    if (member_is(&name, "p")) {
                        p.n = 0;
                        string(&r, &p);
                        has_p = true;
                    } else if (member_is(&name, "cuts")) {
                        w.n_cuts = 0;
                        has_cuts = true;
                        if (!eat(&r, '[')) r.bad = true;
                        if (!r.bad && !eat(&r, ']')) {
                            do {
                                int v;
                                if (!integer(&r, &v)) { r.bad = true; break; }
                                if (w.n_cuts == cuts_cap) {
                                    cuts_cap = cuts_cap ? cuts_cap * 2 : 16;
                                    w.cuts = tsm_xrealloc(w.cuts, (size_t)cuts_cap * sizeof(int));
                                }
                                w.cuts[w.n_cuts++] = v;
                            } while (eat(&r, ','));
                            if (!r.bad && !eat(&r, ']')) r.bad = true;
                        }
                    } else {
                        value(&r, 0);
                    }
                } while (!r.bad && eat(&r, ','));
                if (!r.bad && !eat(&r, '}')) r.bad = true;
            }
            /* Kotlin's getString("p") / getJSONArray("cuts") throw on a row without them. */
            if (!has_p || !has_cuts) r.bad = true;
            /* A cut is an offset into p, each no smaller than the one before: every reader of
             * the table (tsm_checker_new, the lane, the locator) slices p by them. */
            for (int i = 0; i < w.n_cuts && !r.bad; i++)
                if (w.cuts[i] < (i ? w.cuts[i - 1] : 0) || w.cuts[i] > p.n) r.bad = true;
            if (r.bad || !usable) {
                tsm_buf_free(&p);
                free(w.cuts);
                continue;
            }
            w.p = tsm_cp_dup(p.p, p.n);
            w.n = p.n;
            tsm_buf_free(&p);
            if (t->n == cap) {
                cap = cap ? cap * 2 : 1024;
                t->rows = tsm_xrealloc(t->rows, (size_t)cap * sizeof(row));
            }
            t->rows[t->n++] = w;
        } while (!r.bad && eat(&r, ','));
        if (!r.bad && !eat(&r, '}')) r.bad = true;
    }
    ws(&r);
    if (r.i != r.n) r.bad = true;
    tsm_buf_free(&name);
    if (r.bad) {
        tsm_table_free(t);
        return NULL;
    }

    /* Sorted for lookup; of two rows with one key the later wins, as in a JSON object. */
    if (t->n > 0) qsort(t->rows, (size_t)t->n, sizeof(row), by_key);
    int out = 0;
    for (int i = 0; i < t->n; i++) {
        if (i + 1 < t->n && t->rows[i + 1].sura == t->rows[i].sura && t->rows[i + 1].ayah == t->rows[i].ayah) {
            free(t->rows[i].p);
            free(t->rows[i].cuts);
            continue;
        }
        t->rows[out++] = t->rows[i];
    }
    t->n = out;
    return t;
}

void tsm_table_free(tsm_table *t) {
    if (!t) return;
    for (int i = 0; i < t->n; i++) {
        free(t->rows[i].p);
        free(t->rows[i].cuts);
    }
    free(t->rows);
    free(t);
}

int tsm_table_size(const tsm_table *t) { return t->n; }

static void span_of(const row *w, tsm_span *out) {
    out->phonemes = w->p;
    out->n = w->n;
    out->cuts = w->cuts;
    out->n_cuts = w->n_cuts;
}

bool tsm_table_get(const tsm_table *t, int sura, int ayah, tsm_span *out) {
    int lo = 0, hi = t->n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        const row *w = &t->rows[mid];
        if (w->sura == sura && w->ayah == ayah) {
            if (out) span_of(w, out);
            return true;
        }
        if (w->sura < sura || (w->sura == sura && w->ayah < ayah)) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

void tsm_table_row(const tsm_table *t, int i, int *sura, int *ayah, tsm_span *out) {
    *sura = t->rows[i].sura;
    *ayah = t->rows[i].ayah;
    span_of(&t->rows[i], out);
}

bool tsm_table_spans(void *table, int sura, int ayah, tsm_span *out) {
    return tsm_table_get(table, sura, ayah, out);
}
