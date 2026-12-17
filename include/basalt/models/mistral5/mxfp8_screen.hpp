// include/basalt/models/mistral5/mxfp8_screen.hpp - 2-bit screened top-1 + probability for an MXFP8 head
// (type 46: 4 UE8M0 scales + 128 E4M3 codes per 128 values), built on basalt/kernels/head_proxy.cuh.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

/// True when `n_in` is supported by the MXFP8 2-bit head screen (currently 3072).
bool mxfp8_screen_supported(int n_in) noexcept;
/// Device bytes for the 2-bit proxy copy of `n_rows` rows of `n_in` values.
size_t mxfp8_screen_bytes(int n_in, int64_t n_rows);
/// Device scratch bytes for one `mxfp8_screen_top1` call.
size_t mxfp8_screen_scratch_bytes(int64_t n_rows);

/// Packs the 2-bit proxy copy (`screen`, `mxfp8_screen_bytes`) from an MXFP8 head (`head_mxfp8`).
void mxfp8_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream);

/// Exact argmax token `out_id` and calibrated softmax probability `out_prob` (when non-null) of `head_mxfp8`
/// against one q8_1 activation `x_q8_1`, screened through the 2-bit proxy `screen` (CUDA-graph capturable).
void mxfp8_screen_top1(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                       void* scratch, int32_t* out_id, float* out_prob, void* stream);

}  // namespace basalt::models::mistral5
