/* Author: kelexine <https://github.com/kelexine> */
#ifndef QUIP_ENGINE_H
#define QUIP_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#define QUIP_MAGIC          0x50495551u /* "QUIP" LE */
#define QUIP_VERSION        1u
#define QUIP_VERSION_V2     2u

#define QUIP_MAX_VOCAB      65536u
#define QUIP_MAX_DIM        4096u
#define QUIP_MAX_LAYERS     32u
#define QUIP_MAX_LOOPS      32u
#define QUIP_MAX_EFF_LAYERS 128u
#define QUIP_MAX_SEQ        8192u
#define QUIP_MAX_BLOB       (4u * 1024u * 1024u)
#define QUIP_MAX_MERGES     65536u
#define QUIP_MAX_STATE_BYTES (256u * 1024u * 1024u)

#define QUIP_TOK_PAD  0
#define QUIP_TOK_BOS  1
#define QUIP_TOK_END  2
#define QUIP_TOK_USER 3
#define QUIP_TOK_ASST 4
#define QUIP_TOK_TOOL 5
#define QUIP_TOK_RES  6

typedef struct {
    uint32_t version;
    uint32_t vocab_size;
    uint32_t d_emb;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t n_unique_layers;
    uint32_t n_loops;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t max_seq_len;
    uint32_t n_specials;
    uint32_t n_mxfp4_blocks;
    uint32_t n_fp16_params;
    uint32_t vocab_blob_bytes;
    uint32_t n_merges;
    uint32_t kda_mask;
    uint32_t d_head;
    uint32_t d_kv;
    uint32_t n_eff_layers;
    uint32_t n_kda_eff;
    uint32_t n_gqa_eff;
    uint32_t n_gqa_unique;
} QuipHeader;

typedef struct {
    size_t wq_blk, wk_blk, wv_blk, wo_blk;
    size_t wg_blk, wu_blk, wd_blk;
    size_t extra_fp16_off;
    int is_kda;
    int gqa_unique_slot; /* -1 if KDA */
} QuipLayerLayout;

typedef struct {
    size_t gate_w_off;
    size_t gate_b_off;
    size_t gamma_off;
    size_t entry_scale_off;
    size_t entry_shift_off;
    size_t entry_hin_off;
    size_t exit_gate_off;
    size_t final_scale_off;
    size_t final_shift_off;
} QuipAdaptiveLayout;

typedef struct {
    size_t norm1_off, norm2_off, q_norm_off, k_norm_off;
    size_t loop_bias_off; /* SIZE_MAX if n_loops == 1 */
    size_t attn_res_q_off, mhc_p_off, mhc_in_off, mhc_out_off;
    int kda_slot; /* -1 if GQA */
    int gqa_slot; /* -1 if KDA */
} QuipPassLayout;

typedef struct {
    QuipHeader h;
    uint8_t  *mxfp4_nib;
    int8_t   *mxfp4_exp;
    float    *fp32_params; /* FP16 params unpacked once at load for SIMD dot/FMA */
    char     *vocab_blob;
    uint32_t *vocab_off;
    uint16_t *vocab_len;
    int16_t   byte_to_tok[128];
    uint16_t *bpe_merges; /* [n_merges * 3] */

    size_t emb_blk;
    size_t emb_proj_blk;
    size_t final_norm_off;
    QuipAdaptiveLayout adaptive;
    QuipLayerLayout *layers;
    QuipPassLayout  *passes;
} QuipModel;

typedef struct {
    const QuipModel *m;
    int pos;
    int max_seq;
    int n_loops_run;
    int last_loop_kv;
    uint32_t gqa_slots;
    uint32_t rng_state;
    size_t kda_s_n;
    size_t kda_c_n;
    size_t gqa_n;

    /* Recurrent & head-major contiguous FP32 KV caches */
    float *kda_s;    /* [n_kda_eff * n_q_heads * d_head * d_head] */
    float *kda_conv; /* [n_kda_eff * 3 * d_model] */
    float *gqa_k;    /* [gqa_slots * n_kv_heads * max_seq * d_head] */
    float *gqa_v;    /* [gqa_slots * n_kv_heads * max_seq * d_head] */

    /* Output logits */
    float *logits;   /* [vocab_size] */

    /* Preallocated step scratch (zero heap allocations and no variable-bound stack buffers) */
    float  *s0, *s1, *history, *h_in, *h_mid, *h_norm, *h_conv;
    float  *h_in_emb, *s0_prev, *s1_prev, *s_tilde, *loop_beta;
    float  *q, *k, *v, *abg, *attn_out, *ffn_g, *ffn_u, *ffn_out;
    float  *attn_scores, *ar_scores, *kda_pred, *kda_delta, *h_emb, *sample_logits;
    int8_t *xq;
    uint8_t *sample_seen;
} QuipState;

const char *quip_simd_name(void);

int  quip_load(QuipModel *m, const char *path);
void quip_free(QuipModel *m);

int  quip_state_init(QuipState *st, const QuipModel *m, int max_seq, uint32_t seed);
int  quip_state_init_ex(QuipState *st, const QuipModel *m, int max_seq, uint32_t seed,
                        int n_loops_run, int last_loop_kv);
void quip_state_reset(QuipState *st, uint32_t seed);
void quip_state_free(QuipState *st);

size_t quip_state_bytes(const QuipState *st);

void quip_step(QuipState *st, int tok_id);
int  quip_sample(QuipState *st, const int *history, int hist_len,
                 float temperature, float top_p, float rep_penalty);

int  quip_bpe_encode(const QuipModel *m, const char *text, int *out_ids, int max_out);
int  quip_bpe_encode_plain(const QuipModel *m, const char *text, int *out_ids, int max_out);
int  quip_tok_str(const QuipModel *m, int tok_id, char *buf, int buf_sz);

#endif
