/* Loads the installed model and table through the installed header and library, and grades
 * Al-Fatiha from its own expected phonemes: consumer <prefix>/share/tasmee */
#include <tasmee.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: consumer DATA_DIR\n"); return 2; }
    char path[1024];
    const char *error = NULL;
    snprintf(path, sizeof path, "%s/model.tsm", argv[1]);
    tsm_model *model = tsm_model_load(path, &error);
    if (!model) { fprintf(stderr, "%s: %s\n", path, error); return 1; }
    snprintf(path, sizeof path, "%s/word_spans.json", argv[1]);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *json = malloc((size_t)size);
    if (fread(json, 1, (size_t)size, f) != (size_t)size) return 1;
    fclose(f);
    tsm_table *table = tsm_table_parse(json, (size_t)size);
    free(json);
    if (!table) { fprintf(stderr, "%s: not a span table\n", path); return 1; }

    tsm_checker *checker = tsm_checker_new(model, table, 1, 1, 0);
    if (!checker) return 1;
    const tsm_session *session = tsm_checker_session(checker);
    tsm_buf said = {0};
    for (int a = 0; a < session->n; a++) {
        tsm_span span;
        if (!tsm_table_get(table, 1, session->ayahs[a].number, &span)) return 1;
        tsm_buf_append(&said, span.phonemes, span.n);
    }
    tsm_checker_hear(checker, said.p, said.n, true);
    const int done = tsm_checker_done(checker);
    printf("tasmee %s (%s kernels): %d ayat, %s\n", tsm_version(), tsm_kernels(), session->n, done ? "all complete" : "NOT complete");
    tsm_buf_free(&said);
    tsm_checker_free(checker);
    tsm_table_free(table);
    tsm_model_free(model);
    return done && !strcmp(tsm_version(), TSM_VERSION) ? 0 : 1;
}
