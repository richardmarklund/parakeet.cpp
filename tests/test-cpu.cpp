#include "parakeet-subsample.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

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

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        return 1;
    }
    // Both sides of the first slice boundary, a final single row, the
    // switch to larger slices, and the full length of a 32 s batch.
    bool ok = compare_subsample(cpu, 64, 65, 256);
    for (int frames : { 1, 63, 64, 65, 66, 127, 128, 129, 1024, 1025, 1600, 1601 }) {
        ok &= compare_subsample(cpu, 5, frames, 16);
    }
    for (int blocks : { 1, 2, 3, 32, 128 }) {
        for (int frames : { 1, 2, 3, 4, 5, 8 }) {
            ok &= compare_q4(cpu, blocks, frames);
        }
    }
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
