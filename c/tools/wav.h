/* A 16 kHz mono PCM16 wav as -1..1 floats; NULL when it is anything else. Shared by the tools. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *read_wav(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)size);
    if (!b || fread(b, 1, (size_t)size, f) != (size_t)size) { fclose(f); free(b); return NULL; }
    fclose(f);
    float *out = NULL;
    /* RIFF chunks: "fmt " must say PCM16 mono 16 kHz; "data" holds the samples. */
    long at = 12;
    int ok = size > 12 && !memcmp(b, "RIFF", 4) && !memcmp(b + 8, "WAVE", 4), fmt = 0;
    while (ok && at + 8 <= size) {
        const unsigned long len = b[at + 4] | (b[at + 5] << 8) | (b[at + 6] << 16) | ((unsigned long)b[at + 7] << 24);
        const unsigned char *body = b + at + 8;
        if (!memcmp(b + at, "fmt ", 4) && len >= 16) {
            fmt = body[0] == 1 && body[2] == 1 && (body[4] | (body[5] << 8) | (body[6] << 16)) == 16000 && body[14] == 16;
        } else if (!memcmp(b + at, "data", 4)) {
            unsigned long bytes = len;
            if (at + 8 + (long)bytes > size) bytes = (unsigned long)(size - at - 8);
            *n = bytes / 2;
            out = malloc(sizeof(float) * (*n ? *n : 1));
            for (size_t i = 0; out && i < *n; i++) out[i] = (float)(short)(body[2 * i] | (body[2 * i + 1] << 8)) / 32768.0f;
            break;
        }
        at += 8 + (long)len + (long)(len & 1);
    }
    free(b);
    if (!fmt) { free(out); return NULL; }
    return out;
}
