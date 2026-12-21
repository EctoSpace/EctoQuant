/* ectoquant: command-line host for libectoquant (native Metal runner).
 *
 *   ectoquant run      --model M [--ecpl E ...] [--mtp H] [--tokenizer-dir D] [--max-ctx N] [--fast-prefill]
 *                      (--prompt TEXT | --prompt-file F | --ids-file F) [--max-tokens N] [--raw] [--json OUT]
 *   ectoquant score    --model M --ids-file F --json OUT [--ecpl E ...] [--fast-prefill]
 *   ectoquant tokenize --model M (--prompt TEXT | --prompt-file F) [--raw] --out F
 */
#include "ectoquant.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char* slurp(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* b = malloc((size_t)n + 1);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    b[n] = 0;
    fclose(f);
    return b;
}

static void usage(void) {
    fprintf(stderr,
            "usage:\n"
            "  ectoquant run      --model M [--ecpl E [--ecpl E2 ...]] [--mtp H] [--tokenizer-dir D] [--max-ctx N] [--fast-prefill]\n"
            "                     (--prompt TEXT | --prompt-file F | --ids-file F) [--max-tokens N] [--raw] [--json OUT]\n"
            "  ectoquant score    --model M --ids-file F --json OUT [--ecpl E [--ecpl E2 ...]] [--fast-prefill]\n"
            "  (several --ecpl stack in the order given: the second rotates the output of the first)\n"
            "  ectoquant tokenize --model M (--prompt TEXT | --prompt-file F) [--raw] --out F\n");
    exit(2);
}

int main(int argc, char** argv) {
    if (argc < 2) usage();
    const char* cmd = argv[1];
    const char *model = NULL, *ecpl[8] = {0}, *mtp = NULL, *tokdir = NULL, *prompt = NULL, *ids_file = NULL, *json = NULL, *out = NULL;
    char* prompt_buf = NULL;
    long max_tokens = 256, max_ctx = 4096, raw = 0, fast = 0, n_ecpl = 0;
    for (int i = 2; i < argc; ++i) {
        const char* a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--raw")) { raw = 1; continue; }
        if (!strcmp(a, "--fast-prefill")) { fast = 1; continue; }
        if (!v) usage();
        if (!strcmp(a, "--model")) model = v;
        else if (!strcmp(a, "--ecpl")) {
            if (n_ecpl == 8) usage();
            ecpl[n_ecpl++] = v;
        }
        else if (!strcmp(a, "--mtp")) mtp = v;
        else if (!strcmp(a, "--tokenizer-dir")) tokdir = v;
        else if (!strcmp(a, "--prompt")) prompt = v;
        else if (!strcmp(a, "--prompt-file")) prompt = prompt_buf = slurp(v);
        else if (!strcmp(a, "--ids-file")) ids_file = v;
        else if (!strcmp(a, "--json")) json = v;
        else if (!strcmp(a, "--out")) out = v;
        else if (!strcmp(a, "--max-tokens")) max_tokens = atol(v);
        else if (!strcmp(a, "--max-ctx")) max_ctx = atol(v);
        else usage();
        ++i;
    }
    if (!model) usage();
    long h = ecq_open(model, NULL, tokdir, max_ctx);
    if (h < 0) {
        fprintf(stderr, "ecq_open: %s\n", ecq_last_error());
        return 1;
    }
    if (fast) ecq_set_fast_prefill(h, 1);
    for (long c = 0; c < n_ecpl; ++c) {
        long n = c == 0 ? ecq_load_cartridge(h, ecpl[c]) : ecq_add_cartridge(h, ecpl[c]);
        if (n < 0) {
            fprintf(stderr, "%s: %s\n", c == 0 ? "ecq_load_cartridge" : "ecq_add_cartridge", ecq_last_error());
            return 1;
        }
        fprintf(stderr, "cartridge %s: %ld plates applied%s\n", ecpl[c], n, c ? " (stacked on the ones before)" : "");
    }
    if (mtp) {
        if (ecq_load_mtp(h, mtp) < 0) {
            fprintf(stderr, "ecq_load_mtp: %s\n", ecq_last_error());
            return 1;
        }
        fprintf(stderr, "MTP head %s: speculative decoding on\n", mtp);
    }
    long r = -1;
    if (!strcmp(cmd, "run")) {
        if (ids_file) {
            char* ids = slurp(ids_file);
            r = ecq_generate_ids(h, ids, max_tokens, 1, json);
            free(ids);
        } else if (prompt) {
            r = ecq_generate(h, prompt, max_tokens, !raw, 1, json);
        } else {
            usage();
        }
        if (r >= 0)
            fprintf(stderr, "[ectoquant] %ld new tokens, decode %.2f tok/s, peak RSS %.2f GiB\n", r,
                    ecq_last_decode_tok_per_s(h), ecq_last_peak_rss_gib(h));
    } else if (!strcmp(cmd, "score")) {
        if (!ids_file || !json) usage();
        char* ids = slurp(ids_file);
        r = ecq_score_ids(h, ids, json);
        free(ids);
    } else if (!strcmp(cmd, "tokenize")) {
        if (!prompt || !out) usage();
        r = ecq_tokenize(h, prompt, !raw, out);
    } else {
        usage();
    }
    if (r < 0) {
        fprintf(stderr, "%s: %s\n", cmd, ecq_last_error());
        return 1;
    }
    free(prompt_buf);
    ecq_close(h);
    return 0;
}
