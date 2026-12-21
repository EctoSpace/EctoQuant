/* llama_ppl: exact-token WikiText-2 perplexity for a GGUF model through libllama, using the same token ids and
 * the same window math as upstream HS-OS v3 perplexity scoring: independent windows of
 * WINDOW tokens with stride WINDOW, every next token in a window scored (n_pred = len - 1), NLL summed in float64,
 * PPL = exp(sum / count). Each window runs in a fresh context so no KV or recurrent state carries over.
 * Stock llama-perplexity is not used because it tokenizes on its own and scores only the second half of each window.
 *
 *   llama_ppl MODEL.gguf IDS.txt WINDOW [TEXT.txt]
 *
 * IDS.txt: whitespace separated token ids. TEXT.txt (optional): the raw evaluation text; it is tokenized with the
 * GGUF's own tokenizer (no special tokens) and compared with IDS.txt, to prove both vocabularies agree.
 * Prints one JSON object to stdout.
 *
 * Build: make -C benchmarks
 */
#include <llama.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void quiet(enum ggml_log_level level, const char* text, void* user) {
    (void)user;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static char* slurp(const char* path, long* len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(b);
        return NULL;
    }
    fclose(f);
    b[n] = 0;
    if (len) *len = n;
    return b;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: llama_ppl MODEL.gguf IDS.txt WINDOW [TEXT.txt]\n");
        return 2;
    }
    const int window = atoi(argv[3]);
    char* raw = slurp(argv[2], NULL);
    if (!raw || window < 2) {
        fprintf(stderr, "cannot read %s or bad window\n", argv[2]);
        return 2;
    }
    int cap = 1024, n = 0;
    llama_token* ids = malloc(sizeof(llama_token) * (size_t)cap);
    for (char* tok = strtok(raw, " \t\r\n,"); tok; tok = strtok(NULL, " \t\r\n,")) {
        if (n == cap) ids = realloc(ids, sizeof(llama_token) * (size_t)(cap *= 2));
        ids[n++] = (llama_token)atol(tok);
    }

    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    struct llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const struct llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab) {
            fprintf(stderr, "token id %d out of range for n_vocab %d\n", ids[i], n_vocab);
            return 1;
        }
    }

    printf("{\"n_vocab\":%d,\"n_ids\":%d,\"window\":%d", n_vocab, n, window);
    if (argc > 4) {
        long tl = 0;
        char* text = slurp(argv[4], &tl);
        if (!text) {
            fprintf(stderr, "cannot read %s\n", argv[4]);
            return 2;
        }
        int tcap = (int)tl + 16;
        llama_token* t = malloc(sizeof(llama_token) * (size_t)tcap);
        int tn = llama_tokenize(vocab, text, (int32_t)tl, t, tcap, false, false);
        int same = 0;
        while (same < n && same < tn && t[same] == ids[same]) ++same;
        printf(",\"gguf_tokenizer_ids\":%d,\"gguf_tokenizer_matching_prefix\":%d,\"gguf_tokenizer_matches_ids\":%s", tn, same,
               same == n ? "true" : "false");
        free(t);
        free(text);
    }

    double nll_total = 0.0;
    long count = 0;
    printf(",\"windows\":[");
    int first = 1;
    for (int begin = 0; begin < n - 1; begin += window) {
        const int end = begin + window < n ? begin + window : n;
        const int len = end - begin;
        if (len < 2) continue;
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t)window;
        cp.n_batch = (uint32_t)window;
        cp.n_ubatch = (uint32_t)window;
        cp.n_seq_max = 1;
        struct llama_context* ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            fprintf(stderr, "cannot create context\n");
            return 1;
        }
        struct llama_batch b = llama_batch_init(len, 0, 1);
        for (int i = 0; i < len; ++i) {
            b.token[i] = ids[begin + i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        b.n_tokens = len;
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "llama_decode failed\n");
            return 1;
        }
        double nll = 0.0;
        for (int i = 0; i < len - 1; ++i) {
            const float* l = llama_get_logits_ith(ctx, i);
            double mx = l[0], se = 0.0;
            for (int v = 1; v < n_vocab; ++v) mx = l[v] > mx ? l[v] : mx;
            for (int v = 0; v < n_vocab; ++v) se += exp((double)l[v] - mx);
            nll -= (double)l[ids[begin + i + 1]] - mx - log(se);
        }
        llama_batch_free(b);
        llama_free(ctx);
        printf("%s{\"begin\":%d,\"n_pred\":%d,\"nll_sum\":%.10f}", first ? "" : ",", begin, len - 1, nll);
        first = 0;
        nll_total += nll;
        count += len - 1;
        if (end == n) break;
    }
    const double avg = nll_total / (double)(count > 0 ? count : 1);
    printf("],\"n_pred\":%ld,\"nll_sum\":%.10f,\"ppl\":%.6f}\n", count, nll_total, exp(avg < 20.0 ? avg : 20.0));
    llama_model_free(model);
    llama_backend_free();
    free(ids);
    free(raw);
    return 0;
}
