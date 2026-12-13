#include "asi_tokenizer.h"

#include <ctype.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TOK_SP_SPACE "\xE2\x96\x81" /* U+2581 '▁' */

typedef struct {
    uint32_t off;
    uint32_t len;
} TokSpan;

typedef struct {
    uint64_t hash;
    int32_t  id; /* -1 = empty */
} TokStrSlot;

typedef struct {
    uint64_t key; /* ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; UINT64_MAX = empty */
    uint32_t rank;
    int32_t  merged_id;
} TokMergeSlot;

typedef struct {
    const char *ptr;
    uint32_t    len;
    int32_t     id;
} TokSpecial;

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
} TokBpeNode;

typedef struct {
    int32_t   token_id;
    float     score;
    uint16_t  n_edges;
    uint16_t  cap_edges;
    uint8_t  *edge_ch;
    uint32_t *edge_dst;
} TokSpTrieNode;

struct LilaAsiTokenizer {
    uint32_t  vocab_size;
    uint32_t  vocab_cap;

    char     *raw_arena;
    size_t    raw_arena_len;
    size_t    raw_arena_cap;
    TokSpan  *raw_spans;

    char     *dec_arena;
    size_t    dec_arena_len;
    size_t    dec_arena_cap;
    TokSpan  *dec_spans;

    uint8_t  *token_type;

    TokStrSlot   *str_tab;
    uint32_t      str_mask;
    TokMergeSlot *merge_tab;
    uint32_t      merge_mask;

    int32_t       byte_tok_id[256];
    int32_t       eos_id;

    TokSpecial   *specials;
    uint32_t      n_specials;
    TokSpecial    assistant_specials[4];
    uint32_t      n_assistant_specials;

    uint16_t      b2u[256];
    int16_t       u2b[512];

    /* SentencePiece Unigram Viterbi state (is_spm == 0 for Byte-Level BPE) */
    int            is_spm;
    int            spm_add_bos;
    int            spm_add_dummy_prefix;
    float         *spm_scores;
    float          spm_byte_penalty;
    int32_t        bos_id;
    int32_t        unk_id;
    TokSpTrieNode *spm_trie;
    uint32_t       spm_n_nodes;
    uint32_t       spm_cap_nodes;
};

static inline uint64_t tok_fnv1a(const char *p, uint32_t len)
{
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < len; ++i)
    {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t tok_mix64(uint64_t k)
{
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static void tok_init_gpt2_tables(uint16_t b2u[256], int16_t u2b[512])
{
    for (int i = 0; i < 512; ++i) u2b[i] = -1;
    uint8_t keep[256];
    memset(keep, 0, sizeof(keep));
    for (int b = 33; b <= 126; ++b) keep[b] = 1;
    for (int b = 161; b <= 172; ++b) keep[b] = 1;
    for (int b = 174; b <= 255; ++b) keep[b] = 1;
    int n = 0;
    for (int b = 0; b < 256; ++b)
    {
        uint16_t cp = keep[b] ? (uint16_t)b : (uint16_t)(256 + n++);
        b2u[b] = cp;
        if (cp < 512) u2b[cp] = (int16_t)b;
    }
}

static uint32_t tok_encode_gpt2_byte(const uint16_t b2u[256], uint8_t b, char out[4])
{
    uint16_t cp = b2u[b];
    if (cp < 0x80u)
    {
        out[0] = (char)cp;
        return 1u;
    }
    out[0] = (char)(0xC0u | (cp >> 6u));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2u;
}

static uint32_t tok_decode_gpt2_piece(const int16_t u2b[512], const char *src, uint32_t slen, char *dst, size_t cap)
{
    size_t si = 0u, di = 0u;
    while (si < slen && di + 4u < cap)
    {
        uint8_t b0 = (uint8_t)src[si];
        uint32_t cp = 0xFFFFFFFFu;
        size_t adv = 1u;
        if (b0 < 0x80u)
        {
            cp = b0;
            adv = 1u;
        }
        else if ((b0 & 0xE0u) == 0xC0u && si + 1u < slen && ((uint8_t)src[si + 1u] & 0xC0u) == 0x80u)
        {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)((uint8_t)src[si + 1u] & 0x3Fu);
            adv = 2u;
        }
        if (cp < 512u && u2b[cp] >= 0)
        {
            dst[di++] = (char)(uint8_t)u2b[cp];
            si += adv;
            continue;
        }
        dst[di++] = src[si++];
    }
    dst[di] = '\0';
    return (uint32_t)di;
}

static uint32_t tok_arena_append(char **arena, size_t *len, size_t *cap, const char *src, uint32_t n)
{
    size_t need = *len + (size_t)n + 1u;
    if (need > *cap)
    {
        size_t ncap = (*cap == 0u) ? 65536u : *cap;
        while (ncap < need)
        {
            if (ncap > SIZE_MAX / 2u) return UINT32_MAX;
            ncap *= 2u;
        }
        char *nbuf = (char *)realloc(*arena, ncap);
        if (!nbuf) return UINT32_MAX;
        *arena = nbuf;
        *cap = ncap;
    }
    uint32_t off = (uint32_t)(*len);
    if (n > 0u && src) memcpy(*arena + off, src, n);
    (*arena)[off + n] = '\0';
    *len = off + (size_t)n + 1u;
    return off;
}

static int tok_ensure_vocab_cap(LilaAsiTokenizer *tok, uint32_t min_idx)
{
    if (min_idx < tok->vocab_cap) return 0;
    uint32_t ncap = (tok->vocab_cap == 0u) ? 4096u : tok->vocab_cap;
    while (ncap <= min_idx) ncap *= 2u;
    TokSpan *rs = (TokSpan *)realloc(tok->raw_spans, (size_t)ncap * sizeof(TokSpan));
    if (!rs) return -1;
    memset(rs + tok->vocab_cap, 0, (size_t)(ncap - tok->vocab_cap) * sizeof(TokSpan));
    tok->raw_spans = rs;
    TokSpan *ds = (TokSpan *)realloc(tok->dec_spans, (size_t)ncap * sizeof(TokSpan));
    if (!ds) return -1;
    memset(ds + tok->vocab_cap, 0, (size_t)(ncap - tok->vocab_cap) * sizeof(TokSpan));
    tok->dec_spans = ds;
    uint8_t *tt = (uint8_t *)realloc(tok->token_type, (size_t)ncap);
    if (!tt) return -1;
    memset(tt + tok->vocab_cap, 1, (size_t)(ncap - tok->vocab_cap));
    tok->token_type = tt;
    if (tok->is_spm)
    {
        float *sc = (float *)realloc(tok->spm_scores, (size_t)ncap * sizeof(float));
        if (!sc) return -1;
        for (uint32_t i = tok->vocab_cap; i < ncap; ++i) sc[i] = 0.0f;
        tok->spm_scores = sc;
    }
    tok->vocab_cap = ncap;
    return 0;
}

static inline const char *tok_raw_ptr(const LilaAsiTokenizer *tok, int32_t id, uint32_t *out_len)
{
    if (!tok || id < 0 || (uint32_t)id >= tok->vocab_size) return NULL;
    const TokSpan *sp = &tok->raw_spans[id];
    if (out_len) *out_len = sp->len;
    return tok->raw_arena + sp->off;
}

static void tok_str_insert_overwrite(LilaAsiTokenizer *tok, int32_t id)
{
    uint32_t len = tok->raw_spans[id].len;
    const char *s = tok->raw_arena + tok->raw_spans[id].off;
    uint64_t h = tok_fnv1a(s, len);
    uint32_t slot = (uint32_t)h & tok->str_mask;
    while (tok->str_tab[slot].id >= 0)
    {
        int32_t eid = tok->str_tab[slot].id;
        if (tok->str_tab[slot].hash == h &&
            tok->raw_spans[eid].len == len &&
            memcmp(tok->raw_arena + tok->raw_spans[eid].off, s, len) == 0)
        {
            tok->str_tab[slot].id = id; /* Python dict {t: i} overwrites duplicate tokens with latest index */
            return;
        }
        slot = (slot + 1u) & tok->str_mask;
    }
    tok->str_tab[slot].hash = h;
    tok->str_tab[slot].id = id;
}

static int32_t tok_str_lookup(const LilaAsiTokenizer *tok, const char *s, uint32_t len)
{
    if (!tok || !tok->str_tab || !s) return -1;
    uint64_t h = tok_fnv1a(s, len);
    uint32_t slot = (uint32_t)h & tok->str_mask;
    for (;;)
    {
        int32_t id = tok->str_tab[slot].id;
        if (id < 0) return -1;
        if (tok->str_tab[slot].hash == h &&
            tok->raw_spans[id].len == len &&
            memcmp(tok->raw_arena + tok->raw_spans[id].off, s, len) == 0)
        {
            return id;
        }
        slot = (slot + 1u) & tok->str_mask;
    }
}

static void tok_merge_insert(LilaAsiTokenizer *tok, int32_t a, int32_t b, uint32_t rank, int32_t merged)
{
    uint64_t key = ((uint64_t)(uint32_t)a << 32u) | (uint64_t)(uint32_t)b;
    uint32_t slot = (uint32_t)tok_mix64(key) & tok->merge_mask;
    while (tok->merge_tab[slot].key != UINT64_MAX)
    {
        if (tok->merge_tab[slot].key == key) return;
        slot = (slot + 1u) & tok->merge_mask;
    }
    tok->merge_tab[slot].key = key;
    tok->merge_tab[slot].rank = rank;
    tok->merge_tab[slot].merged_id = merged;
}

static inline int tok_merge_lookup(const LilaAsiTokenizer *tok, int32_t a, int32_t b, uint32_t *out_rank, int32_t *out_id)
{
    if (!tok->merge_tab) return 0;
    uint64_t key = ((uint64_t)(uint32_t)a << 32u) | (uint64_t)(uint32_t)b;
    uint32_t slot = (uint32_t)tok_mix64(key) & tok->merge_mask;
    for (;;)
    {
        uint64_t k = tok->merge_tab[slot].key;
        if (k == UINT64_MAX) return 0;
        if (k == key)
        {
            *out_rank = tok->merge_tab[slot].rank;
            *out_id = tok->merge_tab[slot].merged_id;
            return 1;
        }
        slot = (slot + 1u) & tok->merge_mask;
    }
}

static const char *tok_find_mem(const char *hay, size_t hay_len, const char *needle, size_t nlen)
{
    if (!hay || !needle || nlen == 0u || hay_len < nlen) return NULL;
    for (size_t i = 0u; i + nlen <= hay_len; ++i)
    {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0)
            return hay + i;
    }
    return NULL;
}

static inline int tok_json_ws(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/* Locate JSON key followed by ':' and expected value delimiter ('[' or digit start). */
static const char *tok_find_json_value(const char *json, size_t json_len, const char *key_quoted, char expect_char)
{
    size_t klen = strlen(key_quoted);
    const char *cur = json;
    const char *end = json + json_len;
    while (cur < end)
    {
        const char *hit = tok_find_mem(cur, (size_t)(end - cur), key_quoted, klen);
        if (!hit) return NULL;
        const char *p = hit + klen;
        while (p < end && tok_json_ws(*p)) p++;
        if (p < end && *p == ':')
        {
            p++;
            while (p < end && tok_json_ws(*p)) p++;
            if (p < end)
            {
                if (expect_char == '\0' || *p == expect_char ||
                    (expect_char == '0' && (*p >= '0' && *p <= '9')))
                    return p;
            }
        }
        cur = hit + klen;
    }
    return NULL;
}

static const char *tok_parse_json_string(const char *p, const char *end, char *out, size_t cap, uint32_t *out_len)
{
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t bi = 0u;
    while (p < end && *p != '"')
    {
        if (*p == '\\' && p + 1 < end)
        {
            p++;
            char esc = *p++;
            if      (esc == 'n') { if (bi + 1u < cap) out[bi++] = '\n'; }
            else if (esc == 'r') { if (bi + 1u < cap) out[bi++] = '\r'; }
            else if (esc == 't') { if (bi + 1u < cap) out[bi++] = '\t'; }
            else if (esc == 'b') { if (bi + 1u < cap) out[bi++] = '\b'; }
            else if (esc == 'f') { if (bi + 1u < cap) out[bi++] = '\f'; }
            else if (esc == '"' || esc == '\\' || esc == '/') { if (bi + 1u < cap) out[bi++] = esc; }
            else if (esc == 'u' && p + 4 <= end)
            {
                char hex[5] = {p[0], p[1], p[2], p[3], '\0'};
                uint32_t cp = (uint32_t)strtoul(hex, NULL, 16);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u')
                {
                    char hex2[5] = {p[2], p[3], p[4], p[5], '\0'};
                    uint32_t lo = (uint32_t)strtoul(hex2, NULL, 16);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu)
                    {
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (cp < 0x80u)
                {
                    if (bi + 1u < cap) out[bi++] = (char)cp;
                }
                else if (cp < 0x800u)
                {
                    if (bi + 2u < cap)
                    {
                        out[bi++] = (char)(0xC0u | (cp >> 6u));
                        out[bi++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
                else if (cp < 0x10000u)
                {
                    if (bi + 3u < cap)
                    {
                        out[bi++] = (char)(0xE0u | (cp >> 12u));
                        out[bi++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                        out[bi++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
                else
                {
                    if (bi + 4u < cap)
                    {
                        out[bi++] = (char)(0xF0u | (cp >> 18u));
                        out[bi++] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
                        out[bi++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
                        out[bi++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
            }
        }
        else
        {
            if (bi + 1u < cap) out[bi++] = *p;
            p++;
        }
    }
    if (p < end && *p == '"') p++;
    out[bi] = '\0';
    *out_len = (uint32_t)bi;
    return p;
}

static int tok_cmp_special_desc_len(const void *a, const void *b)
{
    const TokSpecial *sa = (const TokSpecial *)a;
    const TokSpecial *sb = (const TokSpecial *)b;
    if (sa->len > sb->len) return -1;
    if (sa->len < sb->len) return 1;
    uint32_t minl = sa->len;
    int c = memcmp(sa->ptr, sb->ptr, minl);
    if (c != 0) return c;
    return 0;
}

static void tok_collect_specials(LilaAsiTokenizer *tok, int has_token_type)
{
    uint32_t cap = 64u, cnt = 0u;
    tok->specials = (TokSpecial *)malloc((size_t)cap * sizeof(TokSpecial));
    if (!tok->specials) return;

    if (has_token_type)
    {
        for (uint32_t idx = 0u; idx < tok->vocab_size; ++idx)
        {
            uint8_t tt = tok->token_type[idx];
            if (tok->is_spm ? (tt == 3u || tt == 4u || tt == 2u) : (tt != 1u))
            {
                uint32_t rlen = tok->raw_spans[idx].len;
                const char *rptr = tok->raw_arena + tok->raw_spans[idx].off;
                if (tok->is_spm ? (rlen >= 2u) : (rlen >= 2u && rptr[0] == '<' && rptr[rlen - 1u] == '>'))
                {
                    int32_t vid = tok_str_lookup(tok, rptr, rlen);
                    if (vid >= 0)
                    {
                        if (cnt == cap)
                        {
                            cap *= 2u;
                            TokSpecial *ns = (TokSpecial *)realloc(tok->specials, (size_t)cap * sizeof(TokSpecial));
                            if (!ns) break;
                            tok->specials = ns;
                        }
                        tok->specials[cnt].ptr = tok->raw_arena + tok->raw_spans[vid].off;
                        tok->specials[cnt].len = tok->raw_spans[vid].len;
                        tok->specials[cnt].id = vid;
                        cnt++;
                    }
                }
            }
        }
    }

    static const char *std_specials[15] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<think>", "</think>",
        "<s>", "</s>", "<unk>", "<bos>", "<eos>", "<pad>"
    };
    int n_std = tok->is_spm ? 15 : 9;
    for (int i = 0; i < n_std; ++i)
    {
        uint32_t sl = (uint32_t)strlen(std_specials[i]);
        int32_t vid = tok_str_lookup(tok, std_specials[i], sl);
        if (vid >= 0)
        {
            if (cnt == cap)
            {
                cap *= 2u;
                TokSpecial *ns = (TokSpecial *)realloc(tok->specials, (size_t)cap * sizeof(TokSpecial));
                if (!ns) break;
                tok->specials = ns;
            }
            tok->specials[cnt].ptr = tok->raw_arena + tok->raw_spans[vid].off;
            tok->specials[cnt].len = tok->raw_spans[vid].len;
            tok->specials[cnt].id = vid;
            cnt++;
        }
    }

    if (cnt > 1u)
    {
        qsort(tok->specials, cnt, sizeof(TokSpecial), tok_cmp_special_desc_len);
        /* Deduplicate sorted specials */
        uint32_t out = 1u;
        for (uint32_t i = 1u; i < cnt; ++i)
        {
            if (tok->specials[i].len == tok->specials[out - 1u].len &&
                memcmp(tok->specials[i].ptr, tok->specials[out - 1u].ptr, tok->specials[i].len) == 0)
                continue;
            tok->specials[out++] = tok->specials[i];
        }
        cnt = out;
    }
    tok->n_specials = cnt;

    static const char *assist_tags[4] = {"<think>", "</think>", "<tool_call>", "</tool_call>"};
    uint32_t ac = 0u;
    for (int i = 0; i < 4; ++i)
    {
        uint32_t sl = (uint32_t)strlen(assist_tags[i]);
        int32_t vid = tok_str_lookup(tok, assist_tags[i], sl);
        if (vid >= 0)
        {
            tok->assistant_specials[ac].ptr = tok->raw_arena + tok->raw_spans[vid].off;
            tok->assistant_specials[ac].len = tok->raw_spans[vid].len;
            tok->assistant_specials[ac].id = vid;
            ac++;
        }
    }
    tok->n_assistant_specials = ac;
}

static int tok_ascii_ieq(const char *a, uint32_t alen, const char *b)
{
    size_t blen = strlen(b);
    if (alen != blen) return 0;
    for (size_t i = 0; i < blen; ++i)
    {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return 0;
    }
    return 1;
}

static int tok_parse_byte_token(const char *s, uint32_t len, uint8_t *out_byte)
{
    if (len != 6u || s[0] != '<' || s[1] != '0' || (s[2] != 'x' && s[2] != 'X') || s[5] != '>')
        return 0;
    if (!isxdigit((unsigned char)s[3]) || !isxdigit((unsigned char)s[4]))
        return 0;
    unsigned int hi = (unsigned int)(isdigit((unsigned char)s[3]) ? (s[3] - '0') : (tolower((unsigned char)s[3]) - 'a' + 10));
    unsigned int lo = (unsigned int)(isdigit((unsigned char)s[4]) ? (s[4] - '0') : (tolower((unsigned char)s[4]) - 'a' + 10));
    *out_byte = (uint8_t)((hi << 4u) | lo);
    return 1;
}

static uint32_t tok_decode_spm_piece(const char *src, uint32_t slen, char *dst, size_t cap, int is_special)
{
    if (cap == 0u) return 0u;
    if (!is_special)
    {
        uint8_t bv = 0u;
        if (tok_parse_byte_token(src, slen, &bv))
        {
            if (cap >= 2u)
            {
                dst[0] = (char)bv;
                dst[1] = '\0';
                return 1u;
            }
            dst[0] = '\0';
            return 0u;
        }
        size_t si = 0u, di = 0u;
        while (si < slen && di + 1u < cap)
        {
            if (si + 3u <= slen && memcmp(src + si, TOK_SP_SPACE, 3u) == 0)
            {
                dst[di++] = ' ';
                si += 3u;
            }
            else
            {
                dst[di++] = src[si++];
            }
        }
        dst[di] = '\0';
        return (uint32_t)di;
    }
    size_t cp = (slen < cap - 1u) ? (size_t)slen : (cap - 1u);
    if (cp > 0u) memcpy(dst, src, cp);
    dst[cp] = '\0';
    return (uint32_t)cp;
}

static int tok_spm_trie_add(LilaAsiTokenizer *tok, const char *s, uint32_t len, int32_t tid, float score)
{
    if (len == 0u) return 0;
    if (!tok->spm_trie)
    {
        tok->spm_cap_nodes = 4096u;
        tok->spm_trie = (TokSpTrieNode *)calloc(tok->spm_cap_nodes, sizeof(TokSpTrieNode));
        if (!tok->spm_trie) return -1;
        tok->spm_trie[0].token_id = -1;
        tok->spm_n_nodes = 1u;
    }
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < len; ++i)
    {
        uint8_t ch = (uint8_t)s[i];
        int found = -1;
        for (uint16_t e = 0u; e < tok->spm_trie[cur].n_edges; ++e)
        {
            if (tok->spm_trie[cur].edge_ch[e] == ch) { found = (int)e; break; }
        }
        if (found >= 0)
        {
            cur = tok->spm_trie[cur].edge_dst[found];
        }
        else
        {
            if (tok->spm_n_nodes == tok->spm_cap_nodes)
            {
                uint32_t ncap = tok->spm_cap_nodes * 2u;
                TokSpTrieNode *nn = (TokSpTrieNode *)realloc(tok->spm_trie, (size_t)ncap * sizeof(TokSpTrieNode));
                if (!nn) return -1;
                tok->spm_trie = nn;
                tok->spm_cap_nodes = ncap;
            }
            uint32_t nxt = tok->spm_n_nodes++;
            memset(&tok->spm_trie[nxt], 0, sizeof(TokSpTrieNode));
            tok->spm_trie[nxt].token_id = -1;

            TokSpTrieNode *cn = &tok->spm_trie[cur];
            if (cn->n_edges == cn->cap_edges)
            {
                uint16_t nce = (cn->cap_edges == 0u) ? 4u : (uint16_t)(cn->cap_edges * 2u);
                uint8_t *ec = (uint8_t *)realloc(cn->edge_ch, nce);
                if (!ec) return -1;
                cn->edge_ch = ec;
                uint32_t *ed = (uint32_t *)realloc(cn->edge_dst, (size_t)nce * sizeof(uint32_t));
                if (!ed) return -1;
                cn->edge_dst = ed;
                cn->cap_edges = nce;
            }
            cn->edge_ch[cn->n_edges] = ch;
            cn->edge_dst[cn->n_edges] = nxt;
            cn->n_edges++;
            cur = nxt;
        }
    }
    if (tok->spm_trie[cur].token_id < 0 || score > tok->spm_trie[cur].score)
    {
        tok->spm_trie[cur].token_id = tid;
        tok->spm_trie[cur].score = score;
    }
    return 0;
}

static int tok_json_array_nonempty(const char *arr_open, const char *end)
{
    if (!arr_open || arr_open >= end || *arr_open != '[') return 0;
    const char *p = arr_open + 1;
    while (p < end && tok_json_ws(*p)) p++;
    return (p < end && *p != ']');
}

static int tok_json_key_is_true(const char *json, size_t json_len, const char *key_quoted)
{
    const char *v = tok_find_json_value(json, json_len, key_quoted, '\0');
    if (!v) return 0;
    size_t rem = (size_t)((json + json_len) - v);
    return (rem >= 4u && memcmp(v, "true", 4u) == 0);
}

static int tok_json_key_is_false(const char *json, size_t json_len, const char *key_quoted)
{
    const char *v = tok_find_json_value(json, json_len, key_quoted, '\0');
    if (!v) return 0;
    size_t rem = (size_t)((json + json_len) - v);
    return (rem >= 5u && memcmp(v, "false", 5u) == 0);
}

static int tok_json_key_is_spm_name(const char *json, size_t json_len, const char *key_quoted)
{
    const char *v = tok_find_json_value(json, json_len, key_quoted, '"');
    if (!v) return 0;
    char sbuf[64];
    uint32_t slen = 0u;
    if (!tok_parse_json_string(v, json + json_len, sbuf, sizeof(sbuf), &slen)) return 0;
    return tok_ascii_ieq(sbuf, slen, "spm") ||
           tok_ascii_ieq(sbuf, slen, "unigram") ||
           tok_ascii_ieq(sbuf, slen, "sentencepiece");
}

static int tok_hf_vocab_is_pair_array(const char *vocab_arr, const char *end)
{
    if (!vocab_arr || vocab_arr >= end || *vocab_arr != '[') return 0;
    const char *p = vocab_arr + 1;
    while (p < end && tok_json_ws(*p)) p++;
    return (p < end && *p == '[');
}

static void tok_spm_parse_added_tokens(LilaAsiTokenizer *tok, const char *json, size_t json_len, char *buf, size_t buf_cap)
{
    const char *end = json + json_len;
    const char *at_arr = tok_find_json_value(json, json_len, "\"added_tokens\"", '[');
    if (!at_arr) return;
    const char *p = at_arr + 1;
    int depth = 1;
    while (p < end && depth > 0)
    {
        if (*p == '[') { depth++; p++; continue; }
        if (*p == ']') { depth--; p++; continue; }
        if (*p == '"')
        {
            uint32_t dummy = 0u;
            p = tok_parse_json_string(p, end, buf, buf_cap, &dummy);
            if (!p) break;
            continue;
        }
        if (*p == '{')
        {
            const char *obj_start = p;
            int odepth = 1;
            p++;
            while (p < end && odepth > 0)
            {
                if (*p == '"')
                {
                    uint32_t dummy = 0u;
                    p = tok_parse_json_string(p, end, buf, buf_cap, &dummy);
                    if (!p) break;
                    continue;
                }
                if (*p == '{') odepth++;
                else if (*p == '}') odepth--;
                p++;
            }
            size_t olen = (size_t)(p - obj_start);
            const char *id_v = tok_find_json_value(obj_start, olen, "\"id\"", '\0');
            const char *ct_v = tok_find_json_value(obj_start, olen, "\"content\"", '"');
            if (id_v && ct_v && *id_v >= '0' && *id_v <= '9')
            {
                long long id64 = strtoll(id_v, NULL, 10);
                uint32_t clen = 0u;
                tok_parse_json_string(ct_v, obj_start + olen, buf, buf_cap, &clen);
                int is_sp = tok_json_key_is_true(obj_start, olen, "\"special\"");
                if (id64 >= 0 && id64 < 1000000LL)
                {
                    uint32_t tid = (uint32_t)id64;
                    if (tok_ensure_vocab_cap(tok, tid) == 0)
                    {
                        while (tok->vocab_size <= tid)
                        {
                            uint32_t cur = tok->vocab_size++;
                            uint32_t eoff = tok_arena_append(&tok->raw_arena, &tok->raw_arena_len, &tok->raw_arena_cap, "", 0u);
                            uint32_t doff = tok_arena_append(&tok->dec_arena, &tok->dec_arena_len, &tok->dec_arena_cap, "", 0u);
                            if (eoff != UINT32_MAX) { tok->raw_spans[cur].off = eoff; tok->raw_spans[cur].len = 0u; }
                            if (doff != UINT32_MAX) { tok->dec_spans[cur].off = doff; tok->dec_spans[cur].len = 0u; }
                            tok->token_type[cur] = 5u;
                            tok->spm_scores[cur] = -100.0f;
                        }
                        if (tok->raw_spans[tid].len == 0u || is_sp)
                        {
                            uint32_t roff = tok_arena_append(&tok->raw_arena, &tok->raw_arena_len, &tok->raw_arena_cap, buf, clen);
                            if (roff != UINT32_MAX)
                            {
                                tok->raw_spans[tid].off = roff;
                                tok->raw_spans[tid].len = clen;
                            }
                            char dec[4096];
                            uint32_t dlen = tok_decode_spm_piece(buf, clen, dec, sizeof(dec), is_sp);
                            uint32_t doff = tok_arena_append(&tok->dec_arena, &tok->dec_arena_len, &tok->dec_arena_cap, dec, dlen);
                            if (doff != UINT32_MAX)
                            {
                                tok->dec_spans[tid].off = doff;
                                tok->dec_spans[tid].len = dlen;
                            }
                            tok->token_type[tid] = is_sp ? 3u : 4u;
                        }
                    }
                }
            }
            continue;
        }
        p++;
    }
}

static LilaAsiTokenizer *tok_create_spm_from_json(const char *json, size_t json_len,
                                                  const char *tok_arr, const char *sc_arr,
                                                  const char *hf_vocab_arr)
{
    const char *end = json + json_len;
    LilaAsiTokenizer *tok = (LilaAsiTokenizer *)calloc(1, sizeof(LilaAsiTokenizer));
    if (!tok) return NULL;
    tok->is_spm = 1;
    tok->spm_add_bos = tok_json_key_is_true(json, json_len, "\"add_bos_token\"") ? 1 : 0;
    tok->spm_add_dummy_prefix = (tok_json_key_is_false(json, json_len, "\"add_prefix_space\"") ||
                                 tok_json_key_is_false(json, json_len, "\"add_dummy_prefix\"")) ? 0 : 1;
    for (int i = 0; i < 256; ++i) tok->byte_tok_id[i] = -1;
    tok->eos_id = -1;
    tok->bos_id = -1;
    tok->unk_id = -1;

    if (tok_ensure_vocab_cap(tok, 4095u) != 0)
    {
        lila_asi_tok_free(tok);
        return NULL;
    }

    char buf[4096];
    char dec[4096];
    int has_tt = 0;

    if (tok_arr)
    {
        const char *p = tok_arr + 1;
        uint32_t idx = 0u;
        while (p < end)
        {
            while (p < end && (tok_json_ws(*p) || *p == ',')) p++;
            if (p >= end || *p == ']') break;
            if (*p != '"') { p++; continue; }
            uint32_t rlen = 0u;
            p = tok_parse_json_string(p, end, buf, sizeof(buf), &rlen);
            if (!p) break;

            if (tok_ensure_vocab_cap(tok, idx) != 0) { lila_asi_tok_free(tok); return NULL; }
            uint32_t roff = tok_arena_append(&tok->raw_arena, &tok->raw_arena_len, &tok->raw_arena_cap, buf, rlen);
            if (roff == UINT32_MAX) { lila_asi_tok_free(tok); return NULL; }
            tok->raw_spans[idx].off = roff;
            tok->raw_spans[idx].len = rlen;
            tok->spm_scores[idx] = -10.0f;
            idx++;
        }
        tok->vocab_size = idx;

        if (sc_arr)
        {
            const char *sp = sc_arr + 1;
            uint32_t si = 0u;
            while (sp < end && si < tok->vocab_size)
            {
                while (sp < end && (tok_json_ws(*sp) || *sp == ',')) sp++;
                if (sp >= end || *sp == ']') break;
                char *nxt = NULL;
                float val = strtof(sp, &nxt);
                if (nxt == sp) { sp++; continue; }
                tok->spm_scores[si++] = val;
                sp = nxt;
            }
        }
    }
    else if (hf_vocab_arr)
    {
        const char *p = hf_vocab_arr + 1;
        uint32_t idx = 0u;
        while (p < end)
        {
            while (p < end && (tok_json_ws(*p) || *p == ',')) p++;
            if (p >= end || *p == ']') break;
            if (*p != '[') { p++; continue; }
            p++;
            while (p < end && tok_json_ws(*p)) p++;
            if (p >= end || *p != '"') { while (p < end && *p != ']') p++; if (p < end) p++; continue; }
            uint32_t rlen = 0u;
            p = tok_parse_json_string(p, end, buf, sizeof(buf), &rlen);
            if (!p) break;
            while (p < end && (tok_json_ws(*p) || *p == ',')) p++;
            float sc = -10.0f;
            if (p < end && *p != ']')
            {
                char *nxt = NULL;
                float parsed = strtof(p, &nxt);
                if (nxt != p) { sc = parsed; p = nxt; }
            }
            while (p < end && *p != ']') p++;
            if (p < end && *p == ']') p++;

            if (tok_ensure_vocab_cap(tok, idx) != 0) { lila_asi_tok_free(tok); return NULL; }
            uint32_t roff = tok_arena_append(&tok->raw_arena, &tok->raw_arena_len, &tok->raw_arena_cap, buf, rlen);
            if (roff == UINT32_MAX) { lila_asi_tok_free(tok); return NULL; }
            tok->raw_spans[idx].off = roff;
            tok->raw_spans[idx].len = rlen;
            tok->spm_scores[idx] = sc;
            idx++;
        }
        tok->vocab_size = idx;
    }
    else
    {
        lila_asi_tok_free(tok);
        return NULL;
    }

    const char *tt_arr = tok_find_json_value(json, json_len, "\"token_type\"", '[');
    if (tt_arr)
    {
        has_tt = 1;
        const char *tp = tt_arr + 1;
        uint32_t ti = 0u;
        while (tp < end && ti < tok->vocab_size)
        {
            while (tp < end && (tok_json_ws(*tp) || *tp == ',')) tp++;
            if (tp >= end || *tp == ']') break;
            int v = atoi(tp);
            tok->token_type[ti] = (uint8_t)v;
            while (tp < end && (*tp >= '0' && *tp <= '9')) tp++;
            ti++;
        }
    }

    if (hf_vocab_arr)
    {
        tok_spm_parse_added_tokens(tok, json, json_len, buf, sizeof(buf));
        has_tt = 1;
    }

    /* Decode spans and map byte fallback tokens <0xNN> */
    for (uint32_t i = 0u; i < tok->vocab_size; ++i)
    {
        uint32_t rlen = tok->raw_spans[i].len;
        const char *rptr = tok->raw_arena + tok->raw_spans[i].off;
        uint8_t bv = 0u;
        if (tok_parse_byte_token(rptr, rlen, &bv))
        {
            tok->byte_tok_id[bv] = (int32_t)i;
            if (!has_tt || tok->token_type[i] == 1u) tok->token_type[i] = 6u;
        }
        int is_sp = (tok->token_type[i] == 2u || tok->token_type[i] == 3u || tok->token_type[i] == 5u);
        if (tok->dec_spans[i].len == 0u && (rlen > 0u || i == 0u))
        {
            uint32_t dlen = tok_decode_spm_piece(rptr, rlen, dec, sizeof(dec), is_sp);
            uint32_t doff = tok_arena_append(&tok->dec_arena, &tok->dec_arena_len, &tok->dec_arena_cap, dec, dlen);
            if (doff == UINT32_MAX) { lila_asi_tok_free(tok); return NULL; }
            tok->dec_spans[i].off = doff;
            tok->dec_spans[i].len = dlen;
        }
    }

    /* Build raw token string lookup table */
    uint32_t str_cap = 1024u;
    while (str_cap < tok->vocab_size * 2u + 64u) str_cap *= 2u;
    tok->str_mask = str_cap - 1u;
    tok->str_tab = (TokStrSlot *)malloc((size_t)str_cap * sizeof(TokStrSlot));
    if (!tok->str_tab) { lila_asi_tok_free(tok); return NULL; }
    for (uint32_t i = 0u; i < str_cap; ++i) tok->str_tab[i].id = -1;
    for (uint32_t i = 0u; i < tok->vocab_size; ++i) tok_str_insert_overwrite(tok, (int32_t)i);

    /* Resolve unk/bos/eos IDs */
    const char *unk_val = tok_find_json_value(json, json_len, "\"unk_token_id\"", '0');
    if (!unk_val) unk_val = tok_find_json_value(json, json_len, "\"unk_id\"", '0');
    if (unk_val)
    {
        long long uv = strtoll(unk_val, NULL, 10);
        if (uv >= 0 && uv < (long long)tok->vocab_size) tok->unk_id = (int32_t)uv;
    }
    if (tok->unk_id < 0) tok->unk_id = tok_str_lookup(tok, "<unk>", 5u);

    const char *bos_val = tok_find_json_value(json, json_len, "\"bos_token_id\"", '0');
    if (bos_val)
    {
        long long bv = strtoll(bos_val, NULL, 10);
        if (bv >= 0 && bv < (long long)tok->vocab_size) tok->bos_id = (int32_t)bv;
    }
    if (tok->bos_id < 0) tok->bos_id = tok_str_lookup(tok, "<s>", 3u);
    if (tok->bos_id < 0) tok->bos_id = tok_str_lookup(tok, "<bos>", 5u);

    const char *eos_val = tok_find_json_value(json, json_len, "\"eos_token_id\"", '0');
    if (eos_val)
    {
        long long ev = strtoll(eos_val, NULL, 10);
        if (ev >= 0 && ev < (long long)tok->vocab_size) tok->eos_id = (int32_t)ev;
    }
    if (tok->eos_id < 0) tok->eos_id = tok_str_lookup(tok, "</s>", 4u);
    if (tok->eos_id < 0) tok->eos_id = tok_str_lookup(tok, "<eos>", 5u);
    if (tok->eos_id < 0) tok->eos_id = tok_str_lookup(tok, "<|endoftext|>", 13u);

    /* Re-decode unk/bos/eos verbatim as special tokens if needed */
    int32_t special_core[3] = {tok->unk_id, tok->bos_id, tok->eos_id};
    for (int k = 0; k < 3; ++k)
    {
        int32_t sid = special_core[k];
        if (sid >= 0 && (uint32_t)sid < tok->vocab_size)
        {
            if (!has_tt) tok->token_type[sid] = (k == 0) ? 2u : 3u;
            uint32_t rlen = tok->raw_spans[sid].len;
            const char *rptr = tok->raw_arena + tok->raw_spans[sid].off;
            uint32_t doff = tok_arena_append(&tok->dec_arena, &tok->dec_arena_len, &tok->dec_arena_cap, rptr, rlen);
            if (doff != UINT32_MAX)
            {
                tok->dec_spans[sid].off = doff;
                tok->dec_spans[sid].len = rlen;
            }
        }
    }

    /* Populate Viterbi prefix trie with normal pieces and compute byte fallback penalty */
    float min_norm_score = 0.0f;
    int seen_norm = 0;
    for (uint32_t i = 0u; i < tok->vocab_size; ++i)
    {
        if ((int32_t)i == tok->unk_id || (int32_t)i == tok->bos_id || (int32_t)i == tok->eos_id)
            continue;
        uint8_t tt = tok->token_type[i];
        if (tt == 2u || tt == 3u || tt == 5u || tt == 6u)
            continue;
        uint32_t rlen = tok->raw_spans[i].len;
        const char *rptr = tok->raw_arena + tok->raw_spans[i].off;
        if (rlen == 0u) continue;
        float sc = tok->spm_scores[i];
        if (!seen_norm || sc < min_norm_score) { min_norm_score = sc; seen_norm = 1; }
        if (tok_spm_trie_add(tok, rptr, rlen, (int32_t)i, sc) != 0)
        {
            lila_asi_tok_free(tok);
            return NULL;
        }
    }
    tok->spm_byte_penalty = (seen_norm ? min_norm_score : -10.0f) - 10.0f;

    tok_collect_specials(tok, 1);
    return tok;
}

LilaAsiTokenizer *lila_asi_tok_create_from_json(const char *json, size_t json_len)
{
    if (!json || json_len == 0u) return NULL;
    const char *end = json + json_len;

    const char *tok_arr = tok_find_json_value(json, json_len, "\"tokens\"", '[');
    const char *sc_arr = tok_find_json_value(json, json_len, "\"scores\"", '[');
    const char *mg_arr_chk = tok_find_json_value(json, json_len, "\"merges\"", '[');
    const char *hf_vocab_arr = tok_find_json_value(json, json_len, "\"vocab\"", '[');
    int is_spm_name = tok_json_key_is_spm_name(json, json_len, "\"model_type\"") ||
                      tok_json_key_is_spm_name(json, json_len, "\"model\"") ||
                      tok_json_key_is_spm_name(json, json_len, "\"type\"");
    int has_nonempty_merges = (mg_arr_chk != NULL && tok_json_array_nonempty(mg_arr_chk, end));

    if (tok_arr && (is_spm_name || (sc_arr != NULL && !has_nonempty_merges)))
        return tok_create_spm_from_json(json, json_len, tok_arr, sc_arr, NULL);
    if (!tok_arr && hf_vocab_arr && (is_spm_name || tok_hf_vocab_is_pair_array(hf_vocab_arr, end)))
        return tok_create_spm_from_json(json, json_len, NULL, NULL, hf_vocab_arr);

    if (!tok_arr) return NULL;

    LilaAsiTokenizer *tok = (LilaAsiTokenizer *)calloc(1, sizeof(LilaAsiTokenizer));
    if (!tok) return NULL;
    tok_init_gpt2_tables(tok->b2u, tok->u2b);
    for (int i = 0; i < 256; ++i) tok->byte_tok_id[i] = -1;
    tok->eos_id = -1;

    if (tok_ensure_vocab_cap(tok, 4095u) != 0)
    {
        lila_asi_tok_free(tok);
        return NULL;
    }

    char buf[4096];
    char dec[4096];
    const char *p = tok_arr + 1;
    uint32_t idx = 0u;
    while (p < end)
    {
        while (p < end && (tok_json_ws(*p) || *p == ',')) p++;
        if (p >= end || *p == ']') break;
        if (*p != '"') { p++; continue; }
        uint32_t rlen = 0u;
        p = tok_parse_json_string(p, end, buf, sizeof(buf), &rlen);
        if (!p) break;

        if (tok_ensure_vocab_cap(tok, idx) != 0)
        {
            lila_asi_tok_free(tok);
            return NULL;
        }

        uint32_t roff = tok_arena_append(&tok->raw_arena, &tok->raw_arena_len, &tok->raw_arena_cap, buf, rlen);
        if (roff == UINT32_MAX) { lila_asi_tok_free(tok); return NULL; }
        tok->raw_spans[idx].off = roff;
        tok->raw_spans[idx].len = rlen;

        uint32_t dlen = tok_decode_gpt2_piece(tok->u2b, buf, rlen, dec, sizeof(dec));
        uint32_t doff = tok_arena_append(&tok->dec_arena, &tok->dec_arena_len, &tok->dec_arena_cap, dec, dlen);
        if (doff == UINT32_MAX) { lila_asi_tok_free(tok); return NULL; }
        tok->dec_spans[idx].off = doff;
        tok->dec_spans[idx].len = dlen;

        idx++;
    }
    tok->vocab_size = idx;

    /* Build raw token string lookup table sized >= 2 * vocab_size */
    uint32_t str_cap = 1024u;
    while (str_cap < tok->vocab_size * 2u + 64u) str_cap *= 2u;
    tok->str_mask = str_cap - 1u;
    tok->str_tab = (TokStrSlot *)malloc((size_t)str_cap * sizeof(TokStrSlot));
    if (!tok->str_tab) { lila_asi_tok_free(tok); return NULL; }
    for (uint32_t i = 0u; i < str_cap; ++i) tok->str_tab[i].id = -1;
    for (uint32_t i = 0u; i < tok->vocab_size; ++i) tok_str_insert_overwrite(tok, (int32_t)i);

    /* eos_token_id matching Python AsiBpeTokenizer */
    const char *eos_val = tok_find_json_value(json, json_len, "\"eos_token_id\"", '0');
    if (eos_val)
    {
        long long ev = strtoll(eos_val, NULL, 10);
        if (ev > 0 && ev < 100000000LL) tok->eos_id = (int32_t)ev;
    }
    if (tok->eos_id < 0)
    {
        int32_t eot = tok_str_lookup(tok, "<|endoftext|>", 13u);
        tok->eos_id = (eot >= 0) ? eot : 248046;
    }

    int has_tt = 0;
    const char *tt_arr = tok_find_json_value(json, json_len, "\"token_type\"", '[');
    if (tt_arr)
    {
        has_tt = 1;
        const char *tp = tt_arr + 1;
        uint32_t ti = 0u;
        while (tp < end && ti < tok->vocab_size)
        {
            while (tp < end && (tok_json_ws(*tp) || *tp == ',')) tp++;
            if (tp >= end || *tp == ']') break;
            int v = atoi(tp);
            tok->token_type[ti] = (uint8_t)v;
            while (tp < end && (*tp >= '0' && *tp <= '9')) tp++;
            ti++;
        }
    }

    for (int b = 0; b < 256; ++b)
    {
        char utf8[4];
        uint32_t ulen = tok_encode_gpt2_byte(tok->b2u, (uint8_t)b, utf8);
        tok->byte_tok_id[b] = tok_str_lookup(tok, utf8, ulen);
    }

    /* Count & parse merges */
    const char *mg_arr = tok_find_json_value(json, json_len, "\"merges\"", '[');
    if (mg_arr)
    {
        uint32_t est_merges = 0u;
        const char *scan = mg_arr + 1;
        while (scan < end && *scan != ']')
        {
            if (*scan == '"')
            {
                uint32_t ml = 0u;
                const char *nxt = tok_parse_json_string(scan, end, buf, sizeof(buf), &ml);
                if (!nxt) break;
                est_merges++;
                scan = nxt;
            }
            else scan++;
        }
        if (est_merges > 0u)
        {
            uint32_t mg_cap = 1024u;
            while (mg_cap < est_merges * 2u + 64u) mg_cap *= 2u;
            tok->merge_mask = mg_cap - 1u;
            tok->merge_tab = (TokMergeSlot *)malloc((size_t)mg_cap * sizeof(TokMergeSlot));
            if (!tok->merge_tab) { lila_asi_tok_free(tok); return NULL; }
            for (uint32_t i = 0u; i < mg_cap; ++i) tok->merge_tab[i].key = UINT64_MAX;

            const char *mp = mg_arr + 1;
            uint32_t rank = 0u;
            while (mp < end)
            {
                while (mp < end && (tok_json_ws(*mp) || *mp == ',')) mp++;
                if (mp >= end || *mp == ']') break;
                if (*mp != '"') { mp++; continue; }
                uint32_t mlen = 0u;
                mp = tok_parse_json_string(mp, end, buf, sizeof(buf), &mlen);
                if (!mp) break;
                char *sp = (char *)memchr(buf, ' ', mlen);
                if (sp)
                {
                    uint32_t l1 = (uint32_t)(sp - buf);
                    uint32_t l2 = mlen - l1 - 1u;
                    int32_t id1 = tok_str_lookup(tok, buf, l1);
                    int32_t id2 = tok_str_lookup(tok, sp + 1, l2);
                    if (id1 >= 0 && id2 >= 0 && (size_t)l1 + (size_t)l2 < sizeof(dec))
                    {
                        memcpy(dec, buf, l1);
                        memcpy(dec + l1, sp + 1, l2);
                        int32_t idm = tok_str_lookup(tok, dec, l1 + l2);
                        if (idm >= 0) tok_merge_insert(tok, id1, id2, rank, idm);
                    }
                }
                rank++;
            }
        }
    }

    tok_collect_specials(tok, has_tt);
    if (getenv("LILA_ASI_DEBUG_TOKENS"))
        fprintf(stderr, "[asi_tok] loaded %u tokens (%zu KiB raw+dec arenas)\n",
                tok->vocab_size, (tok->raw_arena_len + tok->dec_arena_len) / 1024u);
    return tok;
}

LilaAsiTokenizer *lila_asi_tok_create(const LilaAsiModel *model)
{
    if (!model) return NULL;
    const void *sec_ptr = NULL;
    size_t sec_sz = 0u;
    if (lila_asi_get_section(model, ASI_SEC_TOKENIZER, &sec_ptr, &sec_sz) != 0 || !sec_ptr || sec_sz == 0u)
        return NULL;
    return lila_asi_tok_create_from_json((const char *)sec_ptr, sec_sz);
}

void lila_asi_tok_free(LilaAsiTokenizer *tok)
{
    if (!tok) return;
    free(tok->raw_arena);
    free(tok->raw_spans);
    free(tok->dec_arena);
    free(tok->dec_spans);
    free(tok->token_type);
    free(tok->str_tab);
    free(tok->merge_tab);
    free(tok->specials);
    free(tok->spm_scores);
    if (tok->spm_trie)
    {
        for (uint32_t i = 0u; i < tok->spm_n_nodes; ++i)
        {
            free(tok->spm_trie[i].edge_ch);
            free(tok->spm_trie[i].edge_dst);
        }
        free(tok->spm_trie);
    }
    free(tok);
}

uint32_t lila_asi_tok_vocab_size(const LilaAsiTokenizer *tok)
{
    return tok ? tok->vocab_size : 0u;
}

int32_t lila_asi_tok_eos_id(const LilaAsiTokenizer *tok)
{
    return tok ? tok->eos_id : -1;
}

int32_t lila_asi_tok_find_id(const LilaAsiTokenizer *tok, const char *raw_tok, size_t len)
{
    if (!tok || !raw_tok || len > UINT32_MAX) return -1;
    return tok_str_lookup(tok, raw_tok, (uint32_t)len);
}

int lila_asi_tok_piece_raw(const LilaAsiTokenizer *tok, int32_t id, const char **out_ptr, uint32_t *out_len)
{
    const char *p = tok_raw_ptr(tok, id, out_len);
    if (!p) return -1;
    if (out_ptr) *out_ptr = p;
    return 0;
}

int lila_asi_tok_piece_bytes(const LilaAsiTokenizer *tok, int32_t id, const char **out_ptr, uint32_t *out_len)
{
    if (!tok || id < 0 || (uint32_t)id >= tok->vocab_size) return -1;
    const TokSpan *sp = &tok->dec_spans[id];
    if (out_ptr) *out_ptr = tok->dec_arena + sp->off;
    if (out_len) *out_len = sp->len;
    return 0;
}

static inline int tok_is_ascii_alpha(uint8_t c)
{
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static inline int tok_is_ascii_digit(uint8_t c)
{
    return (c >= '0' && c <= '9');
}

/* Match Python regex \s on UTF-8 stream; outputs byte width of matched char (or 0 if non-ws). */
static uint32_t tok_utf8_ws_len(const uint8_t *s, size_t pos, size_t len)
{
    uint8_t b0 = s[pos];
    if (b0 < 0x80u)
    {
        if (b0 == ' ' || b0 == '\t' || b0 == '\n' || b0 == '\r' || b0 == '\v' || b0 == '\f')
            return 1u;
        return 0u;
    }
    if (b0 == 0xC2u && pos + 1u < len && (s[pos + 1u] == 0xA0u || s[pos + 1u] == 0x85u))
        return 2u; /* U+00A0 NBSP, U+0085 NEL */
    if (b0 == 0xE2u && pos + 2u < len)
    {
        uint8_t b1 = s[pos + 1u], b2 = s[pos + 2u];
        if (b1 == 0x80u && (b2 <= 0x8Au || b2 == 0xA8u || b2 == 0xA9u || b2 == 0xAFu))
            return 3u; /* U+2000..200A, 2028, 2029, 202F */
        if (b1 == 0x81u && b2 == 0x9Fu) return 3u; /* U+205F */
    }
    if (b0 == 0xE3u && pos + 2u < len && s[pos + 1u] == 0x80u && s[pos + 2u] == 0x80u)
        return 3u; /* U+3000 IDEOGRAPHIC SPACE */
    if (b0 == 0xE1u && pos + 2u < len && s[pos + 1u] == 0x9Au && s[pos + 2u] == 0x80u)
        return 3u; /* U+1680 */
    return 0u;
}

static uint32_t tok_utf8_char_len(const uint8_t *s, size_t pos, size_t len)
{
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) return 1u;
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len) return 2u;
    if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len) return 3u;
    if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len) return 4u;
    return 1u;
}

static void tok_emit_id(int32_t id, int32_t *out_ids, uint32_t max_ids, uint32_t *total_count)
{
    uint32_t idx = *total_count;
    if (out_ids && idx < max_ids)
        out_ids[idx] = id;
    (*total_count)++;
}

static void tok_bpe_encode_piece(const LilaAsiTokenizer *tok,
                                 const uint8_t *chunk,
                                 size_t len,
                                 int32_t *out_ids,
                                 uint32_t max_ids,
                                 uint32_t *total_count)
{
    if (len == 0u) return;
    if (len == 1u)
    {
        if (tok->byte_tok_id[chunk[0]] >= 0)
            tok_emit_id(tok->byte_tok_id[chunk[0]], out_ids, max_ids, total_count);
        return;
    }

    TokBpeNode stack_nodes[512];
    TokBpeNode *nodes = (len <= 512u) ? stack_nodes : (TokBpeNode *)malloc(len * sizeof(TokBpeNode));
    if (!nodes) return;

    for (size_t i = 0u; i < len; ++i)
    {
        nodes[i].id = tok->byte_tok_id[chunk[i]];
        nodes[i].prev = (i > 0u) ? (int32_t)(i - 1u) : -1;
        nodes[i].next = (i + 1u < len) ? (int32_t)(i + 1u) : -1;
    }

    if (tok->merge_tab)
    {
        for (;;)
        {
            uint32_t best_rank = UINT32_MAX;
            int32_t best_a = -1, best_b = -1, best_merged = -1;
            int32_t cur = 0;
            while (cur >= 0)
            {
                int32_t nxt = nodes[cur].next;
                if (nxt < 0) break;
                uint32_t r = 0u;
                int32_t m = -1;
                if (nodes[cur].id >= 0 && nodes[nxt].id >= 0 &&
                    tok_merge_lookup(tok, nodes[cur].id, nodes[nxt].id, &r, &m) && r < best_rank)
                {
                    best_rank = r;
                    best_a = nodes[cur].id;
                    best_b = nodes[nxt].id;
                    best_merged = m;
                }
                cur = nxt;
            }
            if (best_rank == UINT32_MAX) break;

            int32_t c = 0;
            while (c >= 0)
            {
                int32_t nx = nodes[c].next;
                if (nx < 0) break;
                if (nodes[c].id == best_a && nodes[nx].id == best_b)
                {
                    nodes[c].id = best_merged;
                    int32_t nn = nodes[nx].next;
                    nodes[c].next = nn;
                    if (nn >= 0) nodes[nn].prev = c;
                }
                c = nodes[c].next;
            }
        }
    }

    int32_t cur = 0;
    while (cur >= 0)
    {
        if (nodes[cur].id >= 0)
            tok_emit_id(nodes[cur].id, out_ids, max_ids, total_count);
        cur = nodes[cur].next;
    }

    if (nodes != stack_nodes) free(nodes);
}

/* Match Python AsiBpeTokenizer._PRE_RE over a non-special UTF-8 span [span, span + len). */
static void tok_encode_raw_span(const LilaAsiTokenizer *tok,
                                const char *span,
                                size_t len,
                                int32_t *out_ids,
                                uint32_t max_ids,
                                uint32_t *total_count)
{
    const uint8_t *s = (const uint8_t *)span;
    size_t pos = 0u;
    while (pos < len)
    {
        /* 1. Contractions: '(?:[sdmt]|ll|ve|re) */
        if (s[pos] == '\'')
        {
            if (pos + 1u < len && (s[pos + 1u] == 's' || s[pos + 1u] == 'd' ||
                                   s[pos + 1u] == 'm' || s[pos + 1u] == 't'))
            {
                tok_bpe_encode_piece(tok, s + pos, 2u, out_ids, max_ids, total_count);
                pos += 2u;
                continue;
            }
            if (pos + 2u < len &&
                ((s[pos + 1u] == 'l' && s[pos + 2u] == 'l') ||
                 (s[pos + 1u] == 'v' && s[pos + 2u] == 'e') ||
                 (s[pos + 1u] == 'r' && s[pos + 2u] == 'e')))
            {
                tok_bpe_encode_piece(tok, s + pos, 3u, out_ids, max_ids, total_count);
                pos += 3u;
                continue;
            }
        }

        /* 2. ?[A-Za-z]+ */
        if (tok_is_ascii_alpha(s[pos]))
        {
            size_t p = pos + 1u;
            while (p < len && tok_is_ascii_alpha(s[p])) p++;
            tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
            pos = p;
            continue;
        }
        if (s[pos] == ' ' && pos + 1u < len && tok_is_ascii_alpha(s[pos + 1u]))
        {
            size_t p = pos + 2u;
            while (p < len && tok_is_ascii_alpha(s[p])) p++;
            tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
            pos = p;
            continue;
        }

        /* 3. ?[0-9]+ */
        if (tok_is_ascii_digit(s[pos]))
        {
            size_t p = pos + 1u;
            while (p < len && tok_is_ascii_digit(s[p])) p++;
            tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
            pos = p;
            continue;
        }
        if (s[pos] == ' ' && pos + 1u < len && tok_is_ascii_digit(s[pos + 1u]))
        {
            size_t p = pos + 2u;
            while (p < len && tok_is_ascii_digit(s[p])) p++;
            tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
            pos = p;
            continue;
        }

        /* 4. ?[^\sA-Za-z0-9]+ */
        uint32_t ws_here = tok_utf8_ws_len(s, pos, len);
        if (ws_here == 0u)
        {
            size_t p = pos;
            while (p < len && !tok_is_ascii_alpha(s[p]) && !tok_is_ascii_digit(s[p]) &&
                   tok_utf8_ws_len(s, p, len) == 0u)
            {
                p += tok_utf8_char_len(s, p, len);
            }
            tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
            pos = p;
            continue;
        }
        if (s[pos] == ' ' && pos + 1u < len &&
            !tok_is_ascii_alpha(s[pos + 1u]) && !tok_is_ascii_digit(s[pos + 1u]) &&
            tok_utf8_ws_len(s, pos + 1u, len) == 0u)
        {
            size_t p = pos + 1u;
            while (p < len && !tok_is_ascii_alpha(s[p]) && !tok_is_ascii_digit(s[p]) &&
                   tok_utf8_ws_len(s, p, len) == 0u)
            {
                p += tok_utf8_char_len(s, p, len);
            }
            tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
            pos = p;
            continue;
        }

        /* 5. \s+(?!\S) | \s+ */
        size_t p = pos;
        size_t ws_units = 0u;
        size_t prev_p = pos;
        while (p < len)
        {
            uint32_t wl = tok_utf8_ws_len(s, p, len);
            if (wl == 0u) break;
            prev_p = p;
            p += wl;
            ws_units++;
        }
        if (ws_units == 0u)
        {
            /* Safety advance for stray invalid byte */
            p = pos + 1u;
        }
        else if (p < len && ws_units > 1u)
        {
            /* \s+(?!\S) leaves final whitespace unit for next pre-token */
            p = prev_p;
        }
        tok_bpe_encode_piece(tok, s + pos, p - pos, out_ids, max_ids, total_count);
        pos = p;
    }
}

static void tok_spm_encode_span(const LilaAsiTokenizer *tok,
                                const char *span,
                                size_t len,
                                int32_t *out_ids,
                                uint32_t max_ids,
                                uint32_t *total_count)
{
    if (len == 0u) return;

    size_t norm_cap = len * 3u + 8u;
    char stack_norm[1024];
    char *norm = (norm_cap <= sizeof(stack_norm)) ? stack_norm : (char *)malloc(norm_cap);
    if (!norm) return;

    size_t nlen = 0u;
    if (tok->spm_add_dummy_prefix)
    {
        memcpy(norm + nlen, TOK_SP_SPACE, 3u);
        nlen += 3u;
    }
    for (size_t i = 0u; i < len; ++i)
    {
        if (span[i] == ' ')
        {
            memcpy(norm + nlen, TOK_SP_SPACE, 3u);
            nlen += 3u;
        }
        else
        {
            norm[nlen++] = span[i];
        }
    }

    float stack_dp[512];
    int32_t stack_bp_id[512];
    uint32_t stack_bp_len[512];
    int32_t stack_rev[512];

    size_t dp_n = nlen + 1u;
    float *dp = (dp_n <= 512u) ? stack_dp : (float *)malloc(dp_n * sizeof(float));
    int32_t *bp_id = (dp_n <= 512u) ? stack_bp_id : (int32_t *)malloc(dp_n * sizeof(int32_t));
    uint32_t *bp_len = (dp_n <= 512u) ? stack_bp_len : (uint32_t *)malloc(dp_n * sizeof(uint32_t));
    int32_t *rev = (dp_n <= 512u) ? stack_rev : (int32_t *)malloc(dp_n * sizeof(int32_t));
    if (!dp || !bp_id || !bp_len || !rev)
    {
        if (dp != stack_dp) free(dp);
        if (bp_id != stack_bp_id) free(bp_id);
        if (bp_len != stack_bp_len) free(bp_len);
        if (rev != stack_rev) free(rev);
        if (norm != stack_norm) free(norm);
        return;
    }

    for (size_t i = 0u; i < dp_n; ++i)
    {
        dp[i] = -1e30f;
        bp_id[i] = -1;
        bp_len[i] = 0u;
    }
    dp[0] = 0.0f;

    for (size_t i = 0u; i < nlen; ++i)
    {
        if (dp[i] <= -1e29f) continue;

        if (tok->spm_trie && tok->spm_n_nodes > 0u)
        {
            uint32_t cur = 0u;
            for (size_t j = i; j < nlen; ++j)
            {
                uint8_t ch = (uint8_t)norm[j];
                const TokSpTrieNode *cn = &tok->spm_trie[cur];
                int found = -1;
                for (uint16_t e = 0u; e < cn->n_edges; ++e)
                {
                    if (cn->edge_ch[e] == ch) { found = (int)e; break; }
                }
                if (found < 0) break;
                cur = cn->edge_dst[found];
                if (tok->spm_trie[cur].token_id >= 0)
                {
                    size_t nxt = j + 1u;
                    float cand = dp[i] + tok->spm_trie[cur].score;
                    if (cand > dp[nxt])
                    {
                        dp[nxt] = cand;
                        bp_id[nxt] = tok->spm_trie[cur].token_id;
                        bp_len[nxt] = (uint32_t)(nxt - i);
                    }
                }
            }
        }

        int32_t btid = tok->byte_tok_id[(uint8_t)norm[i]];
        if (btid >= 0)
        {
            float fb = dp[i] + tok->spm_byte_penalty;
            if (fb > dp[i + 1u])
            {
                dp[i + 1u] = fb;
                bp_id[i + 1u] = btid;
                bp_len[i + 1u] = 1u;
            }
        }
        else if (tok->unk_id >= 0)
        {
            uint32_t adv = tok_utf8_char_len((const uint8_t *)norm, i, nlen);
            float fb = dp[i] + tok->spm_byte_penalty - 10.0f;
            if (fb > dp[i + adv])
            {
                dp[i + adv] = fb;
                bp_id[i + adv] = tok->unk_id;
                bp_len[i + adv] = adv;
            }
        }
    }

    uint32_t rcnt = 0u;
    size_t pos = nlen;
    while (pos > 0u && bp_len[pos] > 0u)
    {
        if (bp_id[pos] >= 0) rev[rcnt++] = bp_id[pos];
        pos -= bp_len[pos];
    }
    for (uint32_t i = 0u; i < rcnt; ++i)
        tok_emit_id(rev[rcnt - 1u - i], out_ids, max_ids, total_count);

    if (dp != stack_dp) free(dp);
    if (bp_id != stack_bp_id) free(bp_id);
    if (bp_len != stack_bp_len) free(bp_len);
    if (rev != stack_rev) free(rev);
    if (norm != stack_norm) free(norm);
}

int32_t lila_asi_tok_encode(const LilaAsiTokenizer *tok,
                            const char *text,
                            size_t text_len,
                            uint32_t flags,
                            int32_t *out_ids,
                            uint32_t max_ids)
{
    if (!tok) return -1;
    if (text_len == 0u) return 0;
    if (!text) return -1;

    const TokSpecial *sp_list = NULL;
    uint32_t n_sp = 0u;
    if (flags == LILA_ASI_TOK_ENCODE_SPECIALS)
    {
        sp_list = tok->specials;
        n_sp = tok->n_specials;
    }
    else if (flags == LILA_ASI_TOK_ENCODE_ASSISTANT_SPECIALS)
    {
        sp_list = tok->assistant_specials;
        n_sp = tok->n_assistant_specials;
    }

    uint32_t total = 0u;
    if (tok->is_spm && tok->spm_add_bos && tok->bos_id >= 0 && flags != LILA_ASI_TOK_ENCODE_RAW)
    {
        uint32_t blen = tok->raw_spans[tok->bos_id].len;
        const char *bptr = tok->raw_arena + tok->raw_spans[tok->bos_id].off;
        if (!(blen > 0u && text_len >= blen && memcmp(text, bptr, blen) == 0))
            tok_emit_id(tok->bos_id, out_ids, max_ids, &total);
    }

    size_t pos = 0u;
    while (pos < text_len)
    {
        if (sp_list && n_sp > 0u)
        {
            size_t best_pos = text_len;
            uint32_t best_k = 0u;
            /* Emulate Python re.split("(" + "|".join(...) + ")", text) earliest-match longest-first */
            for (size_t i = pos; i < best_pos; ++i)
            {
                for (uint32_t k = 0u; k < n_sp; ++k)
                {
                    uint32_t sl = sp_list[k].len;
                    if (i + sl <= text_len && text[i] == sp_list[k].ptr[0] &&
                        memcmp(text + i, sp_list[k].ptr, sl) == 0)
                    {
                        best_pos = i;
                        best_k = k;
                        break;
                    }
                }
            }
            if (best_pos > pos)
            {
                if (tok->is_spm)
                    tok_spm_encode_span(tok, text + pos, best_pos - pos, out_ids, max_ids, &total);
                else
                    tok_encode_raw_span(tok, text + pos, best_pos - pos, out_ids, max_ids, &total);
            }
            if (best_pos < text_len)
            {
                tok_emit_id(sp_list[best_k].id, out_ids, max_ids, &total);
                pos = best_pos + sp_list[best_k].len;
            }
            else
            {
                pos = text_len;
            }
        }
        else
        {
            if (tok->is_spm)
                tok_spm_encode_span(tok, text + pos, text_len - pos, out_ids, max_ids, &total);
            else
                tok_encode_raw_span(tok, text + pos, text_len - pos, out_ids, max_ids, &total);
            pos = text_len;
        }
    }

    if (total > (uint32_t)INT32_MAX) return -1;
    return (int32_t)total;
}

int32_t lila_asi_tok_decode(const LilaAsiTokenizer *tok,
                            const int32_t *ids,
                            uint32_t n_ids,
                            char *out_buf,
                            size_t out_cap)
{
    if (!tok) return -1;
    if (n_ids > 0u && !ids) return -1;

    size_t total = 0u;
    int at_seg_start = 1;
    for (uint32_t i = 0u; i < n_ids; ++i)
    {
        int32_t tid = ids[i];
        if (tid < 0 || (uint32_t)tid >= tok->vocab_size) continue;
        const TokSpan *sp = &tok->dec_spans[tid];
        const char *dptr = tok->dec_arena + sp->off;
        uint32_t dlen = sp->len;
        if (tok->is_spm)
        {
            uint8_t tt = tok->token_type[tid];
            int is_sp = (tt == 2u || tt == 3u || tt == 5u ||
                         tid == tok->bos_id || tid == tok->eos_id || tid == tok->unk_id);
            if (!is_sp && at_seg_start && tok->spm_add_dummy_prefix)
            {
                const TokSpan *rsp = &tok->raw_spans[tid];
                const char *rptr = tok->raw_arena + rsp->off;
                if (rsp->len >= 3u && memcmp(rptr, TOK_SP_SPACE, 3u) == 0 && dlen > 0u && dptr[0] == ' ')
                {
                    dptr++;
                    dlen--;
                }
            }
            at_seg_start = is_sp ? 1 : 0;
        }
        if (out_buf && total < out_cap)
        {
            size_t avail = out_cap - total;
            size_t cp = (dlen < avail) ? (size_t)dlen : avail;
            if (cp > 0u) memcpy(out_buf + total, dptr, cp);
        }
        total += dlen;
    }
    if (out_buf && out_cap > 0u)
    {
        size_t nul_pos = (total < out_cap) ? total : (out_cap - 1u);
        out_buf[nul_pos] = '\0';
    }
    if (total > (size_t)INT32_MAX) return -1;
    return (int32_t)total;
}
