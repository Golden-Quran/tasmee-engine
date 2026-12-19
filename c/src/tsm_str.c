/* Code-point strings for the grader: a growable buffer, UTF-8 in and out, Kotlin's whitespace. */
#include "tsm_grader.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

void *tsm_xalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) abort();
    return p;
}

void *tsm_xrealloc(void *p, size_t bytes) {
    p = realloc(p, bytes ? bytes : 1);
    if (!p) abort();
    return p;
}

void tsm_buf_free(tsm_buf *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

static void reserve(tsm_buf *b, int extra) {
    if (extra <= b->cap - b->n) return;
    if (extra > INT_MAX / 2 - b->n) abort();        /* past what an int counts: as out of memory */
    int cap = b->cap ? b->cap : 32;
    while (cap < b->n + extra) cap *= 2;
    b->p = tsm_xrealloc(b->p, (size_t)cap * sizeof(tsm_cp));
    b->cap = cap;
}

void tsm_buf_push(tsm_buf *b, tsm_cp c) {
    reserve(b, 1);
    b->p[b->n++] = c;
}

void tsm_buf_append(tsm_buf *b, const tsm_cp *s, int n) {
    if (n <= 0) return;
    reserve(b, n);
    memcpy(b->p + b->n, s, (size_t)n * sizeof(tsm_cp));
    b->n += n;
}

void tsm_buf_set(tsm_buf *b, const tsm_cp *s, int n) {
    if (n < 0) n = 0;
    if (n > b->cap) {
        /* s may point into b: build the copy before letting go of the old block. */
        tsm_cp *p = tsm_xalloc((size_t)n * sizeof(tsm_cp));
        memcpy(p, s, (size_t)n * sizeof(tsm_cp));
        free(b->p);
        b->p = p;
        b->cap = n;
    } else if (n > 0) {
        memmove(b->p, s, (size_t)n * sizeof(tsm_cp));
    }
    b->n = n;
}

tsm_cp *tsm_cp_dup(const tsm_cp *s, int n) {
    if (n < 0) n = 0;
    tsm_cp *p = tsm_xalloc((size_t)n * sizeof(tsm_cp));
    if (n > 0) memcpy(p, s, (size_t)n * sizeof(tsm_cp));
    return p;
}

bool tsm_cp_eq(const tsm_cp *a, int an, const tsm_cp *b, int bn) {
    return an == bn && (an == 0 || memcmp(a, b, (size_t)an * sizeof(tsm_cp)) == 0);
}

void tsm_utf8_decode(const char *s, size_t bytes, tsm_buf *out) {
    const unsigned char *u = (const unsigned char *)s;
    size_t i = 0;
    while (i < bytes) {
        unsigned char c = u[i];
        int extra;
        tsm_cp cp, min;
        if (c < 0x80) { extra = 0; cp = c; min = 0; }
        else if ((c & 0xE0) == 0xC0) { extra = 1; cp = c & 0x1Fu; min = 0x80; }
        else if ((c & 0xF0) == 0xE0) { extra = 2; cp = c & 0x0Fu; min = 0x800; }
        else if ((c & 0xF8) == 0xF0) { extra = 3; cp = c & 0x07u; min = 0x10000; }
        else { tsm_buf_push(out, 0xFFFD); i++; continue; }
        bool ok = i + (size_t)extra < bytes;
        for (int k = 1; ok && k <= extra; k++) {
            if ((u[i + (size_t)k] & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (u[i + (size_t)k] & 0x3Fu);
        }
        if (!ok || cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            tsm_buf_push(out, 0xFFFD);
            i++;
            continue;
        }
        tsm_buf_push(out, cp);
        i += (size_t)extra + 1;
    }
}

char *tsm_utf8_encode(const tsm_cp *s, int n, size_t *bytes) {
    if (n < 0) n = 0;
    char *out = tsm_xalloc((size_t)n * 4 + 1);
    size_t k = 0;
    for (int i = 0; i < n; i++) {
        tsm_cp c = s[i];
        if (c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) c = 0xFFFD;
        if (c < 0x80) {
            out[k++] = (char)c;
        } else if (c < 0x800) {
            out[k++] = (char)(0xC0 | (c >> 6));
            out[k++] = (char)(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            out[k++] = (char)(0xE0 | (c >> 12));
            out[k++] = (char)(0x80 | ((c >> 6) & 0x3F));
            out[k++] = (char)(0x80 | (c & 0x3F));
        } else {
            out[k++] = (char)(0xF0 | (c >> 18));
            out[k++] = (char)(0x80 | ((c >> 12) & 0x3F));
            out[k++] = (char)(0x80 | ((c >> 6) & 0x3F));
            out[k++] = (char)(0x80 | (c & 0x3F));
        }
    }
    out[k] = '\0';
    if (bytes) *bytes = k;
    return out;
}

bool tsm_is_whitespace(tsm_cp c) {
    return (c >= 0x0009 && c <= 0x000D) || (c >= 0x001C && c <= 0x0020) || c == 0x00A0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

void tsm_strip_whitespace(const tsm_cp *s, int n, tsm_buf *out) {
    for (int i = 0; i < n; i++)
        if (!tsm_is_whitespace(s[i])) tsm_buf_push(out, s[i]);
}
