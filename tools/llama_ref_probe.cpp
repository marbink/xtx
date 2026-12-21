// Reference oracle for `xtx forward`: runs the reference llama.cpp build (libllama from LLAMA_BIN) on the CPU only
// (the container gets no GPU device, so no VRAM is used), decodes the given token ids one at a time
// (batch 1, like decode) and dumps, per token, the logits and selected intermediate f32 tensors via the graph eval
// callback. Build/run: tools/llama_ref.sh.
//
// usage: llama_ref_probe MODEL.gguf tok "text"                   print token ids of the text (no BOS added)
//        llama_ref_probe MODEL.gguf run OUTDIR names id0 id1 ...  names: comma list of graph tensor names to dump
//                                                                  ("all" = every f32 contiguous node, "-" = none);
//                                                                  writes OUTDIR/t<i>/<name>.f32 and logits.f32
//        llama_ref_probe MODEL.gguf gen N id0 id1 ...             greedy: prompt in ubatches of 512, then N tokens; prints
//                                                                  per step top-1/top-2 ids, logits and probabilities
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <set>
#include <string>
#include <vector>
#include <sys/stat.h>

struct Dump { std::string dir; std::set<std::string> names; bool all = false; bool list = false; std::set<std::string> seen; };

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    Dump * d = (Dump *) ud;
    const std::string n = t->name;
    const bool want = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32) && (d->all || d->names.count(n)) && ggml_is_contiguous(t);
    if (ask) return want || d->list;
    if (d->list && !d->seen.count(n)) { d->seen.insert(n); std::fprintf(stderr, "node %s %s [%lld,%lld,%lld,%lld]\n", n.c_str(), ggml_type_name(t->type),
        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]); }
    if (!want || d->dir.empty()) return true;
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    std::string fn = d->dir + "/" + n + ".f32";
    for (auto & c : fn) if (c == ' ' || c == '(' || c == ')') c = '_';
    FILE * f = std::fopen(fn.c_str(), "wb");
    if (f) { std::fwrite(buf.data(), 1, buf.size(), f); std::fclose(f); }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: see source\n"); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = std::getenv("NGL") ? std::atoi(std::getenv("NGL")) : 0; // NGL=99: GPU oracle (needs the GPU free)
    // XTX_REF_NO_REPACK=1: no CPU weight repacking (extra buffer types): the weights stay in the mmap of the GGUF and are
    // not copied to anonymous memory (a model of almost the host RAM size: no second copy)
    if (std::getenv("XTX_REF_NO_REPACK")) mp.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string mode = argv[2];
    if (mode == "tok") {
        std::vector<llama_token> ids(4096);
        const int n = llama_tokenize(vocab, argv[3], (int) std::strlen(argv[3]), ids.data(), (int) ids.size(), false, true);
        for (int i = 0; i < n; ++i) std::printf("%d ", ids[i]);
        std::printf("\n");
        return 0;
    }
    if (mode == "gen") {
        const int n = std::atoi(argv[3]);
        std::vector<llama_token> toks;
        for (int i = 4; i < argc; ++i) toks.push_back(std::atoi(argv[i]));
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = ((toks.size() + n + 256) / 256 + 1) * 256; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1;
        cp.n_threads = 8; cp.n_threads_batch = 8;
        cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) return 4;
        const int nv = llama_vocab_n_tokens(vocab);
        for (size_t i = 0; i < toks.size(); i += 512) {
            const int m = (int) std::min<size_t>(512, toks.size() - i);
            if (llama_decode(ctx, llama_batch_get_one(toks.data() + i, m)) != 0) { std::fprintf(stderr, "prompt decode failed\n"); return 5; }
        }
        std::vector<int> out;
        for (int k = 0; k < n; ++k) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int b1 = 0, b2 = 1; if (lg[1] > lg[0]) { b1 = 1; b2 = 0; }
            for (int j = 2; j < nv; ++j) { if (lg[j] > lg[b1]) { b2 = b1; b1 = j; } else if (lg[j] > lg[b2]) b2 = j; }
            double z = 0; for (int j = 0; j < nv; ++j) z += std::exp((double) lg[j] - lg[b1]);
            std::printf("step %d: top1 %d (%.3f, p %.3f) top2 %d (%.3f, p %.3f) gap %.3f\n", k, b1, lg[b1], 1.0 / z, b2, lg[b2],
                        std::exp((double) lg[b2] - lg[b1]) / z, lg[b1] - lg[b2]);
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
    if (argc < 6) return 2;
    Dump d;
    const std::string outdir = argv[3];
    const std::string names = argv[4];
    if (names == "all") d.all = true;
    else if (names == "list") d.list = true;
    else if (names != "-") { size_t p = 0; while (p <= names.size()) { size_t q = names.find(',', p); if (q == std::string::npos) q = names.size(); d.names.insert(names.substr(p, q - p)); p = q + 1; } }
    std::vector<llama_token> toks;
    for (int i = 5; i < argc; ++i) toks.push_back(std::atoi(argv[i]));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 1;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
    cp.cb_eval = cb; cp.cb_eval_user_data = &d;
    cp.op_offload = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    const int nv = llama_vocab_n_tokens(vocab);
    mkdir(outdir.c_str(), 0755);
    for (size_t i = 0; i < toks.size(); ++i) {
        d.dir = outdir + "/t" + std::to_string(i);
        mkdir(d.dir.c_str(), 0755);
        llama_token tk = toks[i];
        llama_batch b = llama_batch_get_one(&tk, 1);
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed at %zu\n", i); return 5; }
        d.list = false;
        const float * lg = llama_get_logits_ith(ctx, -1);
        FILE * f = std::fopen((d.dir + "/logits.f32").c_str(), "wb");
        std::fwrite(lg, sizeof(float), nv, f); std::fclose(f);
        int best = 0; for (int j = 1; j < nv; ++j) if (lg[j] > lg[best]) best = j;
        std::printf("token %zu id %d -> argmax %d logit %.4f\n", i, tk, best, lg[best]);
        std::fflush(stdout);
    }
    return 0;
}
