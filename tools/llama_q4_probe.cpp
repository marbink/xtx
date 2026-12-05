// Reference oracle for the Qwen4 (qwen4exp) port: links the libllama of the upstream llama.cpp image that supports
// qwen4exp (tools/llama_q4_ref.sh builds and runs it inside that image). Same modes as tools/llama_ref_probe.cpp
// (Qwen3.6), plus a PLE shard and backend selection:
//   env NGL=N        layers offloaded to the GPU (default 0 = CPU only; the container gets no GPU device unless NGL is set)
//   env THREADS=N    CPU threads (default 8)
//   env SHARDS=a,b   extra GGUF shards appended after the splits (llama.cpp --shard / --ple; a PLE-only shard replaces
//                    the model's per_layer_token_embd table, e.g. an all-zero table = PLE contribution switched off)
//   env CTX=N        context size (default: prompt + generation rounded up)
//
// usage: llama_q4_probe MODEL.gguf tok "text"                     token ids of the text (special tokens parsed, no BOS)
//        llama_q4_probe MODEL.gguf run OUTDIR names id0 id1 ...    decode one token at a time (batch 1), per token write
//                                                                  OUTDIR/t<i>/logits.f32 and the named f32 graph tensors
//                                                                  (names: comma list, "all", "list" = print node names, "-")
//        llama_q4_probe MODEL.gguf eval OUTDIR id0 id1 ...         whole prompt in one ubatch, logits of every position
//                                                                  -> OUTDIR/logits.f32 [n_tokens, n_vocab]
//        llama_q4_probe MODEL.gguf evald OUTDIR names id0 id1 ...  as eval, plus the named f32 graph tensors of the ubatch
//                                                                  (all positions) -> OUTDIR/<name>.f32; a name without the
//                                                                  "-<layer>" suffix selects every layer (e.g. l_last)
//        llama_q4_probe MODEL.gguf gen N id0 id1 ...               greedy: prompt, then N tokens; top-1/top-2 per step
//        llama_q4_probe MODEL.gguf tokf TEXTFILE OUTFILE [MAX]     token ids of a text file (no BOS, special tokens as text)
//        llama_q4_probe MODEL.gguf evaltail OUTDIR NLAST IDFILE     long prompt (ids in a text file, whitespace separated) in
//                                                                  ubatches of 512 (env UB), logits of the last NLAST only
//                                                                  -> OUTDIR/logits.f32 [NLAST, n_vocab]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#include <sys/stat.h>

struct Dump { std::string dir; std::set<std::string> names; bool all = false; bool list = false; std::set<std::string> seen; };

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    Dump * d = (Dump *) ud;
    const std::string n = t->name;
    // a name without a layer suffix selects every layer: "l_last" matches "l_last-0" .. "l_last-39"
    const size_t dash = n.rfind('-');
    const bool named = d->names.count(n) || (dash != std::string::npos && d->names.count(n.substr(0, dash)));
    const bool want = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) && (d->all || named) && ggml_is_contiguous(t);
    if (ask) return want || d->list;
    if (d->list && !d->seen.count(n)) {
        d->seen.insert(n);
        std::fprintf(stderr, "node %s %s [%lld,%lld,%lld,%lld]\n", n.c_str(), ggml_type_name(t->type),
                     (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    }
    if (!want || d->dir.empty()) return true;
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::string fn = d->dir + "/" + n + ".f32";
    for (auto & c : fn) if (c == ' ' || c == '(' || c == ')') c = '_';
    FILE * f = std::fopen(fn.c_str(), "wb");
    if (f) { std::fwrite(buf.data(), 1, buf.size(), f); std::fclose(f); }
    return true;
}

static std::vector<std::string> split_csv(const char * s) {
    std::vector<std::string> v;
    if (!s || !*s) return v;
    std::string x = s; size_t p = 0;
    while (p <= x.size()) { size_t q = x.find(',', p); if (q == std::string::npos) q = x.size(); if (q > p) v.push_back(x.substr(p, q - p)); p = q + 1; }
    return v;
}

static void top2(const float * lg, int nv, int & b1, int & b2, double & p1, double & p2) {
    b1 = 0; b2 = 1; if (lg[1] > lg[0]) { b1 = 1; b2 = 0; }
    for (int j = 2; j < nv; ++j) { if (lg[j] > lg[b1]) { b2 = b1; b1 = j; } else if (lg[j] > lg[b2]) b2 = j; }
    double z = 0; for (int j = 0; j < nv; ++j) z += std::exp((double) lg[j] - lg[b1]);
    p1 = 1.0 / z; p2 = std::exp((double) lg[b2] - lg[b1]) / z;
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: see source\n"); return 2; }
    // the upstream build loads its backends (CPU variants, HIP) dynamically from the directory of the libraries
    if (std::getenv("GGML_BACKEND_DIR")) ggml_backend_load_all_from_path(std::getenv("GGML_BACKEND_DIR")); else ggml_backend_load_all();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = std::getenv("NGL") ? std::atoi(std::getenv("NGL")) : 0;
    mp.use_extra_bufts = false;   // no CPU weight repacking: it would copy the weights into the 15 GB of host RAM
    // the 10.7 GiB PLE table stays in (mmapped) host memory with NGL > 0, as llama.cpp -ot per_layer_token_embd=CPU
    static llama_model_tensor_buft_override ot[2] = {{"per_layer_token_embd", nullptr}, {nullptr, nullptr}};
    if (mp.n_gpu_layers > 0) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ot[0].buft = ggml_backend_dev_buffer_type(cpu);
        mp.tensor_buft_overrides = ot;
    }
    const int nthr = std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : 8;
    std::vector<std::string> paths = {argv[1]};
    for (auto & s : split_csv(std::getenv("SHARDS"))) paths.push_back(s);
    llama_model * model;
    if (paths.size() == 1) {
        model = llama_model_load_from_file(argv[1], mp);
    } else {
        std::vector<const char *> pp; for (auto & p : paths) pp.push_back(p.c_str());
        model = llama_model_load_from_splits(pp.data(), pp.size(), mp);
    }
    if (!model) return 3;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);
    const std::string mode = argv[2];
    if (mode == "tokf") {   // tokf TEXTFILE OUTFILE [MAXTOK]: token ids of a text file (no BOS), whitespace separated
        std::string text;
        { FILE * fi = std::fopen(argv[3], "rb"); if (!fi) return 6; char buf[65536]; size_t r; while ((r = std::fread(buf, 1, sizeof buf, fi)) > 0) text.append(buf, r); std::fclose(fi); }
        std::vector<llama_token> ids(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), ids.data(), (int) ids.size(), false, false);
        if (n < 0) return 7;
        if (argc > 5) n = std::min(n, std::atoi(argv[5]));
        FILE * fo = std::fopen(argv[4], "w");
        for (int i = 0; i < n; ++i) std::fprintf(fo, "%d\n", ids[i]);
        std::fclose(fo);
        std::printf("%d tokens\n", n);
        return 0;
    }
    if (mode == "tok") {
        std::vector<llama_token> ids(65536);
        const int n = llama_tokenize(vocab, argv[3], (int) std::strlen(argv[3]), ids.data(), (int) ids.size(), false, true);
        for (int i = 0; i < n; ++i) std::printf("%d ", ids[i]);
        std::printf("\n");
        return 0;
    }
    auto make_ctx = [&](int n_ctx, int n_ub, Dump * d) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = std::getenv("CTX") && *std::getenv("CTX") ? std::atoi(std::getenv("CTX")) : n_ctx;   // empty = unset (0 would mean the 1M training context)
        cp.n_batch = n_ub; cp.n_ubatch = n_ub; cp.n_seq_max = 1;
        cp.n_threads = nthr; cp.n_threads_batch = nthr;
        cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (d) { cp.cb_eval = cb; cp.cb_eval_user_data = d; }
        return llama_init_from_model(model, cp);
    };
    if (mode == "gen") {
        const int n = std::atoi(argv[3]);
        std::vector<llama_token> toks;
        for (int i = 4; i < argc; ++i) toks.push_back(std::atoi(argv[i]));
        llama_context * ctx = make_ctx(((toks.size() + n + 256) / 256 + 1) * 256, 512, nullptr);
        if (!ctx) return 4;
        for (size_t i = 0; i < toks.size(); i += 512) {
            const int m = (int) std::min<size_t>(512, toks.size() - i);
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, m)) != 0) { std::fprintf(stderr, "prompt decode failed\n"); return 5; }
        }
        std::vector<int> out;
        for (int k = 0; k < n; ++k) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int b1, b2; double p1, p2; top2(lg, nv, b1, b2, p1, p2);
            std::printf("step %d: top1 %d (%.3f, p %.3f) top2 %d (%.3f, p %.3f) gap %.3f\n", k, b1, lg[b1], p1, b2, lg[b2], p2, lg[b1] - lg[b2]);
            std::fflush(stdout);
            out.push_back(b1);
            if (llama_vocab_is_eog(vocab, b1)) break;
            llama_token t = b1;
            if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0) { std::fprintf(stderr, "decode failed\n"); return 5; }
        }
        std::printf("generated ids:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
        return 0;
    }
    if (mode == "eval" || mode == "evald") {
        const std::string outdir = argv[3];
        const bool dumps = mode == "evald";
        Dump dd;
        if (dumps) {
            const std::string names = argv[4];
            if (names == "all") dd.all = true; else for (auto & s : split_csv(names.c_str())) dd.names.insert(s);
            dd.dir = outdir;
        }
        std::vector<llama_token> toks;
        for (int i = dumps ? 5 : 4; i < argc; ++i) toks.push_back(std::atoi(argv[i]));
        const int n = (int) toks.size();
        mkdir(outdir.c_str(), 0755);
        llama_context * ctx = make_ctx(((n + 255) / 256 + 1) * 256, n, dumps ? &dd : nullptr);
        if (!ctx) return 4;
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) { b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return 5; }
        mkdir(outdir.c_str(), 0755);
        FILE * f = std::fopen((outdir + "/logits.f32").c_str(), "wb");
        for (int i = 0; i < n; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            std::fwrite(lg, sizeof(float), nv, f);
            int b1, b2; double p1, p2; top2(lg, nv, b1, b2, p1, p2);
            std::printf("pos %d id %d -> top1 %d (p %.3f) top2 %d (p %.3f)\n", i, toks[i], b1, p1, b2, p2);
        }
        std::fclose(f);
        llama_batch_free(b);
        return 0;
    }
    if (mode == "evaltail") {
        const std::string outdir = argv[3];
        const int nlast = std::atoi(argv[4]);
        std::vector<llama_token> toks;
        { FILE * fi = std::fopen(argv[5], "r"); if (!fi) return 6; int v; while (std::fscanf(fi, "%d", &v) == 1) toks.push_back(v); std::fclose(fi); }
        const int n = (int) toks.size();
        if (nlast < 1 || nlast > n) return 7;
        mkdir(outdir.c_str(), 0755);
        const int ub = std::getenv("UB") && *std::getenv("UB") ? std::atoi(std::getenv("UB")) : 512;
        llama_context * ctx = make_ctx(((n + 255) / 256 + 1) * 256, ub, nullptr);
        if (!ctx) return 4;
        llama_batch b = llama_batch_init(ub, 0, 1);
        FILE * f = std::fopen((outdir + "/logits.f32").c_str(), "wb");
        for (int i0 = 0; i0 < n; i0 += ub) {
            const int m = std::min(ub, n - i0);
            for (int i = 0; i < m; ++i) {
                b.token[i] = toks[i0 + i]; b.pos[i] = i0 + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i0 + i >= n - nlast;
            }
            b.n_tokens = m;
            if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed at %d\n", i0); return 5; }
            for (int i = 0; i < m; ++i) {
                if (i0 + i < n - nlast) continue;
                const float * lg = llama_get_logits_ith(ctx, i);
                std::fwrite(lg, sizeof(float), nv, f);
                int b1, b2; double p1, p2; top2(lg, nv, b1, b2, p1, p2);
                std::printf("pos %d id %d -> top1 %d (p %.3f) top2 %d (p %.3f)\n", i0 + i, toks[i0 + i], b1, p1, b2, p2);
            }
            std::fflush(stdout);
        }
        std::fclose(f);
        llama_batch_free(b);
        return 0;
    }
    if (mode != "run" || argc < 6) return 2;
    Dump d;
    const std::string outdir = argv[3];
    const std::string names = argv[4];
    if (names == "all") d.all = true;
    else if (names == "list") d.list = true;
    else if (names != "-") for (auto & s : split_csv(names.c_str())) d.names.insert(s);
    std::vector<llama_token> toks;
    for (int i = 5; i < argc; ++i) toks.push_back(std::atoi(argv[i]));
    llama_context * ctx = make_ctx(512, 512, &d);
    if (!ctx) return 4;
    mkdir(outdir.c_str(), 0755);
    for (size_t i = 0; i < toks.size(); ++i) {
        d.dir = outdir + "/t" + std::to_string(i);
        mkdir(d.dir.c_str(), 0755);
        llama_token tk = toks[i];
        if (llama_decode(ctx, llama_batch_get_one(&tk, 1)) != 0) { std::fprintf(stderr, "decode failed at %zu\n", i); return 5; }
        d.list = false;
        const float * lg = llama_get_logits_ith(ctx, -1);
        FILE * f = std::fopen((d.dir + "/logits.f32").c_str(), "wb");
        std::fwrite(lg, sizeof(float), nv, f); std::fclose(f);
        int b1, b2; double p1, p2; top2(lg, nv, b1, b2, p1, p2);
        std::printf("token %zu id %d -> top1 %d (p %.3f) top2 %d (p %.3f)\n", i, tk, b1, p1, b2, p2);
        std::fflush(stdout);
    }
    return 0;
}
