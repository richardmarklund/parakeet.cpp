#pragma once

#include "ggml.h"

#include <algorithm>

// col is the first convolution's im2col output [kernel, frequency, time].
// Its projection to 256 channels would take 100 MiB for 32 s of audio.
// On CPU, produce a slice at a time and keep only the depthwise output.
static inline ggml_tensor * parakeet_subsample(
        ggml_context * ctx, ggml_tensor * col, ggml_tensor * weights,
        ggml_tensor * bias, ggml_tensor * kernel, bool slice) {
    const int64_t channels = weights->ne[1];
    const int64_t freq = col->ne[1];

    auto convolve = [&](ggml_tensor * input) {
        const int64_t len = input->ne[2];
        ggml_tensor * x = ggml_mul_mat(ctx, weights, ggml_reshape_2d(ctx, input, input->ne[0], freq * len));
        x = ggml_reshape_3d(ctx, x, channels, freq, len);
        x = ggml_add(ctx, x, bias);
        ggml_set_name(x, "pre_conv_0");
        x = ggml_relu(ctx, x);
        ggml_set_name(x, "pre_conv_0_relu");

        // [channels, freq, time] as a [freq, time, channels] view and back.
        x = ggml_conv_2d_dw_direct(ctx, kernel, ggml_permute(ctx, x, 2, 0, 1, 3), 2, 2, 1, 1, 1, 1);
        return ggml_permute(ctx, x, 1, 2, 0, 3);
    };

    const int64_t out_freq = (freq + 1) / 2;
    const int64_t rows = (col->ne[2] + 1) / 2;
    // At most 16 slices to bound graph size. ggml_set requires offsets below 1 GiB.
    const int64_t step = std::max<int64_t>(32, (rows + 15) / 16);
    if (!slice || step >= rows || rows * out_freq * channels * sizeof(float) >= (1u << 30)) {
        return convolve(col);
    }

    ggml_tensor * out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, out_freq, rows);
    for (int64_t start = 0; start < rows; start += step) {
        // Output t needs input 2t-1..2t+1. Include one preceding output
        // to keep stride alignment, then drop it after the convolution.
        const int64_t skip = start > 0 ? 1 : 0;
        const int64_t first = 2 * (start - skip);
        const int64_t count = std::min(step, rows - start);
        const int64_t len = std::min(col->ne[2] - first, 2 * (count + skip));
        ggml_tensor * input = ggml_view_3d(ctx, col, col->ne[0], freq, len, col->nb[1], col->nb[2], first * col->nb[2]);
        ggml_tensor * x = convolve(input);
        x = ggml_view_3d(ctx, x, channels, out_freq, count, x->nb[1], x->nb[2], skip * x->nb[2]);
        out = ggml_set_1d_inplace(ctx, out, x, start * out->nb[2]);
    }
    return out;
}
