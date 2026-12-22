#include "parakeet-subsample.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// Make one worker late enough for the others to sleep at a barrier. Each
// step reads a neighbour's previous result, including the late worker's.
static bool check_barriers(ggml_backend_t cpu) {
    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, false });
    const int width = 17;
    const int steps = 8;
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    for (int i = 0; i < width; ++i) {
        ggml_get_data_f32(x)[i] = (float) i;
    }

    auto shift = [](ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void *) {
        if (ith == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        for (int64_t i = ith; i < dst->ne[0]; i += nth) {
            ggml_get_data_f32(dst)[i] = ggml_get_data_f32(src)[(i + 1) % src->ne[0]] + 1.0f;
        }
    };
    for (int i = 0; i < steps; ++i) {
        x = ggml_map_custom1(ctx, x, shift, GGML_N_TASKS_MAX, nullptr);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, x);
    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
    for (int i = 0; ok && i < width; ++i) {
        ok = ggml_get_data_f32(x)[i] == (float) ((i + steps) % width + steps);
    }
    if (!ok) {
        fprintf(stderr, "Incorrect result after delayed worker at CPU barrier\n");
    }
    ggml_free(ctx);
    return ok;
}

static bool compare_subsample(ggml_backend_t cpu, int freq, int frames, int channels) {
    ggml_context * ctx = ggml_init({ 32 * 1024 * 1024, nullptr, false });
    ggml_tensor * col = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 9, freq, frames);
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9, channels);
    ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    ggml_tensor * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, channels, 3, 3);
    std::mt19937 rng(123);
    for (auto * t : { col, weights, bias, kernel }) {
        float * data = ggml_get_data_f32(t);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) {
            data[i] = (int(rng() % 201) - 100) * 0.01f;
        }
    }

    kernel = ggml_permute(ctx, kernel, 2, 3, 0, 1);
    ggml_tensor * full = parakeet_subsample(ctx, col, weights, bias, kernel, false);
    ggml_tensor * sliced = parakeet_subsample(ctx, col, weights, bias, kernel, true);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, full);
    ggml_build_forward_expand(graph, sliced);
    const bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS &&
                    ggml_are_same_shape(full, sliced) && ggml_are_same_stride(full, sliced) &&
                    memcmp(full->data, sliced->data, ggml_nbytes(full)) == 0;
    if (!ok) {
        fprintf(stderr, "Subsampling mismatch for %d frequencies, %d frames, %d channels\n", freq, frames, channels);
    }
    ggml_free(ctx);
    return ok;
}

// Set the extrema of each block so the q4 and q8 scales are both 1.
// The scalar reference and all SIMD reduction orders are then exact.
static bool compare_q4(ggml_backend_t cpu, int blocks, int frames) {
    const int rows = 7;
    const int k = blocks * 32;
    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, false });
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, rows);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, frames);
    std::mt19937 rng(456);
    std::vector<float> weights(rows * k);
    float * samples = ggml_get_data_f32(x);
    for (int i = 0; i < rows * k; ++i) {
        weights[i] = (i < k || i % 32 == 0) ? -8 : int(rng() % 16) - 8;
    }
    for (int i = 0; i < frames * k; ++i) {
        samples[i] = (i < k || i % 32 == 0) ? -127 : int(rng() % 255) - 127;
    }
    ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), w->data, 0, rows, k, nullptr);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
    for (int f = 0; ok && f < frames; ++f) {
        for (int r = 0; r < rows; ++r) {
            float sum = 0;
            for (int i = 0; i < k; ++i) {
                sum += weights[r * k + i] * samples[f * k + i];
            }
            if (ggml_get_data_f32(y)[f * rows + r] != sum) {
                fprintf(stderr, "Q4 mismatch for %d blocks at frame %d, row %d\n", blocks, f, r);
                ok = false;
                break;
            }
        }
    }
    ggml_free(ctx);
    return ok;
}

// The same products with the weights in the CPU backend's repacking buffer, as
// the engine's large matrices are. The AVX2 kernel takes the rows in groups of
// eight, three groups or two at a time, the blocks in slabs of twelve and the
// columns in tiles of 128; columns beyond a multiple of four go one by one.
static bool compare_q4_repacked(ggml_backend_t cpu, int rows, int blocks, int frames) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t * bufts = get_extra_bufts ? get_extra_bufts(dev) : nullptr;
    if (!bufts || !*bufts) {
        return true;
    }

    const int k = blocks * 32;
    ggml_context * wctx = ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_0, k, rows);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, *bufts);
    if (!wbuf || !w->extra) {
        // this CPU has no repacked layout for the shape
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
        return true;
    }

    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, false });
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, frames);
    std::mt19937 rng(789);
    std::vector<float> weights((size_t) rows * k);
    float * samples = ggml_get_data_f32(x);
    for (int i = 0; i < rows * k; ++i) {
        weights[i] = i % 32 == 0 ? -8 : int(rng() % 16) - 8;
    }
    for (int i = 0; i < frames * k; ++i) {
        samples[i] = i % 32 == 0 ? -127 : int(rng() % 255) - 127;
    }
    // The largest sums the kernel's 16-bit halves can meet, in both directions.
    for (int i = 0; i < 32 && rows > 1 && frames > 1; ++i) {
        weights[i] = -8;
        weights[k + i] = i ? 7 : -8;
        samples[i] = i ? 127 : -127;
        samples[k + i] = -127;
    }
    // A scale per row and per frame, powers of two so that the sums stay
    // exact. Rows eight apart get different ones.
    for (int i = 0; i < rows * k; ++i) {
        weights[i] *= float(1 << (i / k) % 3);
    }
    for (int i = 0; i < frames * k; ++i) {
        samples[i] *= 0.5f * float(1 << (i / k) % 3);
    }
    std::vector<uint8_t> packed(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, weights.data(), packed.data(), 0, rows, k, nullptr);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());

    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
    for (int f = 0; ok && f < frames; ++f) {
        for (int r = 0; r < rows; ++r) {
            float sum = 0;
            for (int i = 0; i < k; ++i) {
                sum += weights[(size_t) r * k + i] * samples[(size_t) f * k + i];
            }
            if (ggml_get_data_f32(y)[(size_t) f * rows + r] != sum) {
                fprintf(stderr, "Repacked Q4 mismatch for %d rows, %d blocks, %d frames at frame %d, row %d\n", rows, blocks, frames, f, r);
                ok = false;
                break;
            }
        }
    }
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return ok;
}

// The way the engine sets the thread count, which also works when the CPU
// backend is a library loaded at run time.
static void set_threads(ggml_backend_t cpu, int n) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_n_threads) {
        set_n_threads(cpu, n);
    }
}

int main() {
    // repacking logs a line per tensor
    ggml_log_set([](ggml_log_level level, const char * text, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
            fputs(text, stderr);
        }
    }, nullptr);
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        return 1;
    }
    bool ok = check_barriers(cpu);
    // Both sides of the first slice boundary, a final single row, the
    // switch to larger slices, and the full length of a 32 s batch.
    ok &= compare_subsample(cpu, 64, 65, 256);
    for (int frames : { 1, 63, 64, 65, 66, 127, 128, 129, 1024, 1025, 1600, 1601 }) {
        ok &= compare_subsample(cpu, 5, frames, 16);
    }
    for (int blocks : { 1, 2, 3, 32, 128 }) {
        for (int frames : { 1, 2, 3, 4, 5, 8 }) {
            ok &= compare_q4(cpu, blocks, frames);
        }
    }
    // One thread takes all rows in one piece: one to ten groups of eight rows,
    // blocks on both sides of a slab and columns on both sides of a tile.
    set_threads(cpu, 1);
    for (int rows = 8; rows <= 80; rows += 8) {
        for (int blocks : { 1, 11, 12, 13, 25 }) {
            for (int frames : { 3, 4, 7, 124, 128, 133 }) {
                ok &= compare_q4_repacked(cpu, rows, blocks, frames);
            }
        }
    }
    // The columns that go one by one take 128 blocks at a time.
    ok &= compare_q4_repacked(cpu, 24, 130, 7);
    // The engine's shapes, with the rows shared out between threads.
    set_threads(cpu, 6);
    ok &= compare_q4_repacked(cpu, 1024, 32, 163);
    ok &= compare_q4_repacked(cpu, 1024, 128, 163);
    ok &= compare_q4_repacked(cpu, 4096, 32, 163);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
