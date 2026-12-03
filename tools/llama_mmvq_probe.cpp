// Times llama.cpp's own batch-1 mat-vec kernels (mul_mat_vec_q + quantize_q8_1) on a real GGUF tensor, with the same
// cold-cache protocol as `xtx bench-gemv`: several device copies of the weight tensor and, for 3-D expert tensors,
// rotating disjoint expert sets, so the working set is far larger than the 96 MB Infinity Cache.
// Derived from ../mmvq-probe.cpp. Build/run: tools/llama_probe.sh. Kernel durations come from rocprofv3 --kernel-trace;
// the wall-clock per node printed here includes launch gaps.
//
// usage: llama_mmvq_probe MODEL.gguf TENSOR [experts_per_call=8] [cold_mb=512 | 0 = hot] [graph_runs=20] [shared_x=0]
// shared_x=1: all nodes use the same x tensor, so ggml quantises x once per graph (like xtx bench-gemv); for 3-D expert
// tensors this keeps one kernel per node, for 2-D tensors ggml then concatenates rows of several nodes into one launch.
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s MODEL.gguf TENSOR [experts] [cold_mb] [runs]\n", argv[0]); return 2; }
    const int n_used = argc > 3 ? std::stoi(argv[3]) : 8;
    const long cold_mb = argc > 4 ? std::stol(argv[4]) : 512;
    const int runs = argc > 5 ? std::stoi(argv[5]) : 20;
    const bool shared_x = argc > 6 && std::stoi(argv[6]) != 0;
    ggml_context * meta = nullptr;
    gguf_context * file = gguf_init_from_file(argv[1], {true, &meta});
    if (!file) return 2;
    const int64_t index = gguf_find_tensor(file, argv[2]);
    ggml_tensor * src = ggml_get_tensor(meta, argv[2]);
    if (index < 0 || !src) return 2;
    const bool moe = ggml_n_dims(src) == 3;
    const int64_t k = src->ne[0], m = src->ne[1], n_exp = moe ? src->ne[2] : 1;
    const size_t bytes = ggml_nbytes(src);
    std::vector<char> weights(bytes);
    std::ifstream in(argv[1], std::ios::binary);
    in.seekg(gguf_get_data_offset(file) + gguf_get_tensor_offset(file, index));
    if (!in.read(weights.data(), bytes)) return 2;

    const int copies = cold_mb == 0 ? 1 : (int) std::max<long>(1, ((cold_mb << 20) + bytes - 1) / bytes);
    const int nsets = cold_mb == 0 || !moe ? 1 : (int)(n_exp / n_used);
    // at least 64 nodes per graph (the rotation is repeated), so per-graph launch/sync overhead is amortised
    const int reps = (64 + copies * nsets - 1) / (copies * nsets);
    const int nodes = copies * nsets * reps;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) return 2;
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);

    ggml_init_params params = {ggml_tensor_overhead() * (4 * nodes + 16) + ggml_graph_overhead_custom(4 * nodes + 16, false), nullptr, true};
    ggml_context * ctx = ggml_init(params);
    std::vector<ggml_tensor *> ws, idss;
    for (int c = 0; c < copies; ++c) {
        ws.push_back(moe ? ggml_new_tensor_3d(ctx, src->type, k, m, n_exp) : ggml_new_tensor_2d(ctx, src->type, k, m));
    }
    // one x per node: identical values, but distinct src1 tensors keep ggml-cuda from concatenating the rows of several
    // nodes into one launch, so each kernel is exactly one matrix (as for output.weight / single projections in decode)
    std::vector<ggml_tensor *> xs;
    for (int i = 0; i < (shared_x ? 1 : nodes); ++i) xs.push_back(moe ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, 1) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1));
    for (int p = 0; p < nsets && moe; ++p) idss.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1));
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 4 * nodes + 16, false);
    for (int r = 0; r < reps; ++r) for (int c = 0; c < copies; ++c) {
        for (int p = 0; p < nsets; ++p) {
            ggml_tensor * x = xs[shared_x ? 0 : (r * copies + c) * nsets + p];
            ggml_tensor * y = moe ? ggml_mul_mat_id(ctx, ws[c], x, idss[p]) : ggml_mul_mat(ctx, ws[c], x);
            ggml_build_forward_expand(graph, y);
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) { std::fprintf(stderr, "GPU allocation failed\n"); return 3; }
    for (auto * w : ws) ggml_backend_tensor_set(w, weights.data(), 0, bytes);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<float> xv(k);
    for (float & v : xv) v = dist(rng);
    for (auto * x : xs) ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
    for (int p = 0; p < nsets && moe; ++p) {
        std::vector<int32_t> ids(n_used);
        for (int j = 0; j < n_used; ++j) ids[j] = p + nsets * j; // same expert sets as xtx bench-gemv
        ggml_backend_tensor_set(idss[p], ids.data(), 0, ids.size() * sizeof(int32_t));
    }
    // warmup ~300 ms so the clocks leave the idle state (same as xtx bench-gemv)
    const auto w0 = std::chrono::steady_clock::now();
    int warm = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.3 || warm < 3) {
        ggml_backend_graph_compute(gpu, graph); ++warm;
    }
    ggml_backend_synchronize(gpu);
    // host enqueue time (graph_compute_async returns once every node is launched) vs completion time: if they are
    // close, the per-node wall time is bounded by host launch overhead rather than by the GPU
    double enq = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i) {
        const auto a = std::chrono::steady_clock::now();
        ggml_backend_graph_compute_async(gpu, graph);
        enq += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    }
    ggml_backend_synchronize(gpu);
    const double us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / (runs * (double) nodes);
    std::printf("host enqueue %.2f us/node\n", enq * 1e6 / (runs * (double) nodes));
    const size_t call_bytes = moe ? bytes / n_exp * n_used : bytes;
    std::printf("llama %s %s K=%lld M=%lld experts/call=%d copies=%d sets=%d nodes=%d shared_x=%d warmup_graphs=%d: wall %.2f us/node (%.1f GB/s incl. launch gaps)\n",
                argv[2], ggml_type_name(src->type), (long long) k, (long long) m, moe ? n_used : 0, copies, nsets, nodes, (int) shared_x, warm, us,
                call_bytes / us / 1e3);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    gguf_free(file);
    ggml_free(meta);
    return 0;
}
