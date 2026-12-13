#ifndef LILA_ASI_TOKENIZER_H
#define LILA_ASI_TOKENIZER_H

/*
 * Pure C11 O(N) Hash-Accelerated Byte-Level BPE Tokenizer (`Exp 8D` promoted).
 * Replaces both Python's 248K-entry dictionary parser (AsiBpeTokenizer) and
 * the legacy O(N*V) CLI greedy matcher with a single arena-backed C11 engine
 * inside liblila_asi.so.
 */

#include "lila_asi.h"

#ifdef __cplusplus
extern "C" {
#endif

LilaAsiTokenizer *lila_asi_tok_create(const LilaAsiModel *model);
LilaAsiTokenizer *lila_asi_tok_create_from_json(const char *json, size_t json_len);
void              lila_asi_tok_free(LilaAsiTokenizer *tok);

uint32_t          lila_asi_tok_vocab_size(const LilaAsiTokenizer *tok);
int32_t           lila_asi_tok_eos_id(const LilaAsiTokenizer *tok);
int32_t           lila_asi_tok_find_id(const LilaAsiTokenizer *tok, const char *raw_tok, size_t len);
int               lila_asi_tok_piece_raw(const LilaAsiTokenizer *tok, int32_t id, const char **out_ptr, uint32_t *out_len);
int               lila_asi_tok_piece_bytes(const LilaAsiTokenizer *tok, int32_t id, const char **out_ptr, uint32_t *out_len);

int32_t           lila_asi_tok_encode(const LilaAsiTokenizer *tok,
                                      const char *text,
                                      size_t text_len,
                                      uint32_t flags,
                                      int32_t *out_ids,
                                      uint32_t max_ids);

int32_t           lila_asi_tok_decode(const LilaAsiTokenizer *tok,
                                      const int32_t *ids,
                                      uint32_t n_ids,
                                      char *out_buf,
                                      size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_ASI_TOKENIZER_H */
