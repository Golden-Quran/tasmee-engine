/*
 * The recognition model: loader and interpreter for model.tsm (written by
 * tools/convert_model.py, which also documents the file format).
 *
 * A tsm_model is read-only after loading and may be shared by any number of streams and
 * threads. A tsm_state belongs to one stream: the arena the ops compute in, the streaming
 * caches, and the chunk counter. One thread at a time per state.
 */
#ifndef TSM_MODEL_H
#define TSM_MODEL_H

#include "tasmee.h"

enum {
    TSM_OP_CONV, TSM_OP_DQL, TSM_OP_QMATMUL, TSM_OP_MATMUL, TSM_OP_ADD, TSM_OP_SUB, TSM_OP_MUL,
    TSM_OP_POW, TSM_OP_SWOOSH_A, TSM_OP_SWOOSH_B, TSM_OP_SIGMOID, TSM_OP_TANH, TSM_OP_SOFTMAX,
    TSM_OP_LOGSOFTMAX, TSM_OP_REDUCE_MEAN, TSM_OP_REDUCE_SUM, TSM_OP_GATHER_ELEMENTS,
    TSM_OP_TRANSPOSE, TSM_OP_SLICE, TSM_OP_CONCAT, TSM_OP_EXPAND, TSM_OP_MASKFILL, TSM_OP_COUNT
};

enum { TSM_KIND_CONST, TSM_KIND_ARENA, TSM_KIND_STATE };
enum { TSM_F32, TSM_U8, TSM_I8, TSM_I32 };

typedef struct {
    uint8_t kind, dtype, ndim, pad;
    int32_t dims[4];            /* unused dimensions are 1 */
    uint32_t offset, bytes;
} tsm_tensor;

typedef struct {
    uint16_t opcode;
    uint8_t n_in, pad;
    int32_t in[4];              /* tensor ids; -1 = absent */
    int32_t out;
    int32_t ia[10];
    float fa[4];
} tsm_op;

typedef struct tsm_state tsm_state;

/* tsm_model_from_memory, tsm_model_load and tsm_model_free are in tasmee.h. */

int tsm_model_chunk_frames(const tsm_model *m);   /* feature frames one run takes (77) */
int tsm_model_chunk_shift(const tsm_model *m);    /* frames a run advances by (64) */
int tsm_model_feature_dim(const tsm_model *m);    /* 80 */
int tsm_model_out_frames(const tsm_model *m);     /* rows of log-probabilities per run (16) */
int tsm_model_vocab(const tsm_model *m);          /* 50 */
const char *tsm_model_token(const tsm_model *m, int id);   /* UTF-8 */
/* The front end's tables (see tsm_fbank.h). */
const void *tsm_model_frontend(const tsm_model *m, size_t *bytes);

/* A fresh stream: caches zero, no chunk seen. NULL when out of memory. */
tsm_state *tsm_state_new(const tsm_model *model);
void tsm_state_reset(const tsm_model *model, tsm_state *state);
void tsm_state_free(tsm_state *state);

/*
 * One chunk: `features` is chunk_frames x feature_dim, row-major. Returns
 * out_frames x vocab log-probabilities, valid until the next call on this state.
 */
const float *tsm_model_run(const tsm_model *model, tsm_state *state, const float *features);

/*
 * What the output layer read in the last run: out_frames rows of tsm_model_encoder_dim floats,
 * valid until the next call on this state. The tokens say what the mushaf has at a place; these
 * rows still hold how it was said (tsm_nasal.h). NULL and 0 for a model file that does not leave
 * them whole. tsm_model_head_hash tells one trained model from another: a hash of the output
 * layer's weights.
 */
const float *tsm_model_encoder(const tsm_model *model, tsm_state *state);
int tsm_model_encoder_dim(const tsm_model *model);
uint32_t tsm_model_head_hash(const tsm_model *model);

/* --- for the verification tools (c/tools) and tests ------------------------------------ */

int tsm_model_op_count(const tsm_model *m);
int tsm_model_tensor_count(const tsm_model *m);
const tsm_op *tsm_model_op(const tsm_model *m, int index);
const tsm_tensor *tsm_model_tensor(const tsm_model *m, int id);
const char *tsm_op_name(int opcode);
int tsm_model_input_id(const tsm_model *m);
int tsm_model_output_id(const tsm_model *m);

/* A tensor's storage; for a quantized tensor also where its scale and zero point live. */
void *tsm_state_tensor(const tsm_model *m, tsm_state *s, int id);
float *tsm_state_qscale(tsm_state *s, int id);
int32_t *tsm_state_qzero(tsm_state *s, int id);

/* One op alone, on whatever its input tensors hold; and which chunk the masks are for. */
void tsm_model_run_op(const tsm_model *m, tsm_state *s, int index);
void tsm_state_set_chunk(tsm_state *s, int chunk);

/* The kernel level (tsm_kernels.h): 0 = plain C only, 1 = the family's SIMD, higher = what
 * the CPU adds; a level the CPU lacks runs as the best below it. A new state runs the best.
 * Every level gives the same bits. */
void tsm_state_set_simd(tsm_state *s, int level);

#endif
