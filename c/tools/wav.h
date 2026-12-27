/* A 16 kHz mono PCM16 wav as -1..1 floats; NULL when it is anything else. Shared by the tools. */
#include "tasmee.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *read_wav(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size <= 0) { fclose(f); return NULL; }
    uint8_t *b = malloc((size_t)size);
    if (!b || fread(b, 1, (size_t)size, f) != (size_t)size) { fclose(f); free(b); return NULL; }
    fclose(f);
    float *out = NULL;
    int sr = 0, ch = 0, bits = 0;
    size_t off = 0, bytes = 0;
    if (tsm_wav_parse(b, (size_t)size, &sr, &ch, &bits, &off, &bytes) && sr == 16000 && ch == 1 && bits == 16) {
        const uint8_t *body = b + off;
        *n = bytes / 2;
        out = malloc(sizeof(float) * (*n ? *n : 1));
        for (size_t i = 0; out && i < *n; i++)
            out[i] = (float)(int16_t)((uint16_t)body[2 * i] | ((uint16_t)body[2 * i + 1] << 8)) / 32768.0f;
    }
    free(b);
    return out;
}
