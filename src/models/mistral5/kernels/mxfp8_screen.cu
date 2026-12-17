// src/models/mistral5/kernels/mxfp8_screen.cu - 2-bit screened top-1 + softmax probability for an MXFP8 head.
#include "basalt/models/mistral5/mxfp8_screen.hpp"

#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace px = basalt::kernels::px;
constexpr int kMxBlock = 132;   // 4 UE8M0 scales + 128 E4M3 codes

void check(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + name + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = u == 0u ? 0x00400000u : bits;
    bits = u == 0xFFu ? 0u : bits;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

template <int N_IN>
__global__ void mxfp8_screen_pack_kernel(const uint8_t* __restrict__ head, int64_t n_rows, uint4* __restrict__ wq,
                                         uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    constexpr size_t kRowBytes = (size_t) (N_IN / 128) * kMxBlock;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    const uint8_t* sb = head + (size_t) row * kRowBytes + (size_t) (g >> 2) * kMxBlock;
    const float d = ue8m0_f32(sb[g & 3]);
    const uint8_t* q = sb + 4 + 32 * (g & 3);
    float w[32];
#pragma unroll
    for (int l = 0; l < 32; l += 2) {
        const uint16_t pair = (uint16_t) q[l] | ((uint16_t) q[l + 1] << 8);
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) pair, __NV_E4M3);
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
        w[l] = d * f.x;
        w[l + 1] = d * f.y;
    }
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN>
__global__ void __launch_bounds__(128) mxfp8_screen_score_kernel(const uint4* __restrict__ wq,
                                                                 const uint32_t* __restrict__ sc,
                                                                 const px::X81* __restrict__ x, int n_rows,
                                                                 float2* __restrict__ cand, float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, nullptr, cand, part);
}

// Rescore one MXFP8 row on one warp (32 lanes covering NB = N_IN / 32 blocks of 32 values).
template <int N_IN>
__device__ __forceinline__ float mxfp8_row_dot_warp(const uint8_t* __restrict__ head, int row,
                                                    const int* __restrict__ sh_xi, const float* __restrict__ sh_xd,
                                                    int lane) {
    constexpr int NB = N_IN / 32;
    constexpr size_t kRowBytes = (size_t) (N_IN / 128) * kMxBlock;
    const uint8_t* rbase = head + (size_t) row * kRowBytes;
    float acc = 0.0f;
#pragma unroll
    for (int g = lane; g < NB; g += 32) {
        const uint8_t* sb = rbase + (size_t) (g >> 2) * kMxBlock;
        const float dw = ue8m0_f32(__ldg(sb + (g & 3)));
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(sb + 4 + 32 * (g & 3));
        const int* xw = sh_xi + g * 8;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w4 = __ldg(qw + i);
            const int x4 = xw[i];
            const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w4 & 0xFFFFu), __NV_E4M3);
            const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w4 >> 16), __NV_E4M3);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            dot += f0.x * (float) (int8_t) (x4 & 0xFF)
                 + f0.y * (float) (int8_t) ((x4 >> 8) & 0xFF)
                 + f1.x * (float) (int8_t) ((x4 >> 16) & 0xFF)
                 + f1.y * (float) (int8_t) ((x4 >> 24) & 0xFF);
        }
        acc += dw * sh_xd[g] * dot;
    }
    return warp_sum(acc);
}

template <int N_IN, bool PROB>
__global__ void __launch_bounds__(512) mxfp8_screen_final_kernel(const uint8_t* __restrict__ head,
                                                                 const px::X81* __restrict__ x, int n_tiles,
                                                                 const float2* __restrict__ cand,
                                                                 const float2* __restrict__ part,
                                                                 int32_t* __restrict__ out_id,
                                                                 float* __restrict__ out_prob) {
    constexpr int NB = N_IN / 32;
    __shared__ int sh_xi[N_IN / 4];
    __shared__ float sh_xd[NB];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    basalt::kernels::pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < N_IN / 4; i += blockDim.x) {
        sh_xi[i] = __ldg(reinterpret_cast<const int*>(x[i / 8].qs) + (i & 7));
    }
    if (tid < NB) {
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&x[tid].ds));
        sh_xd[tid] = __low2float(*reinterpret_cast<const half2*>(&dsb));
    }
    const int n = px::collect<false, PROB>(f, n_tiles, nullptr, cand, out_id, out_prob);
    if (n == 0) return;
    for (int c = warp; c < n; c += 16) {
        const float y = mxfp8_row_dot_warp<N_IN>(head, f.list[c], sh_xi, sh_xd, lane);
        if (lane == 0) f.ex[c] = y;
    }
    __syncthreads();
    if constexpr (PROB) {
        px::pick_block<false>(f, n, n_tiles, nullptr, part, out_id, out_prob);
    } else {
        if (warp == 0) px::pick<false, false>(f, n, n_tiles, nullptr, part, out_id, nullptr);
    }
}

}  // namespace

bool mxfp8_screen_supported(int n_in) noexcept { return n_in == 3072; }

size_t mxfp8_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t mxfp8_screen_scratch_bytes(int64_t n_rows) { return px::scratch_bytes(n_rows); }

void mxfp8_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream) {
    if (!mxfp8_screen_supported(n_in)) throw std::runtime_error("mistral5 mxfp8_screen_pack: unsupported width");
    constexpr int kN = 3072;
    const int64_t total = n_rows * (kN / 32);
    const unsigned grid = (unsigned) ((total + 255) / 256);
    uint16_t* sc = px::scales(screen, n_rows, kN);
    mxfp8_screen_pack_kernel<kN><<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(head_mxfp8), n_rows, static_cast<uint4*>(screen), sc);
    check("mxfp8_screen_pack");
}

void mxfp8_screen_top1(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                       void* scratch, int32_t* out_id, float* out_prob, void* stream) {
    if (!mxfp8_screen_supported(n_in)) throw std::runtime_error("mistral5 mxfp8_screen_top1: unsupported width");
    constexpr int kN = 3072;
    const int n_tiles = (int) px::tiles(n_rows);
    const auto* wq = static_cast<const uint4*>(screen);
    const auto* sc = reinterpret_cast<const uint32_t*>(px::scales(const_cast<void*>(screen), n_rows, kN));
    const auto* x = static_cast<const px::X81*>(x_q8_1);
    auto* cand = static_cast<float2*>(scratch);
    auto* part = cand + (size_t) n_tiles * px::kPer;
    const cudaStream_t st = (cudaStream_t) stream;
    basalt::kernels::launch_pdl(mxfp8_screen_score_kernel<kN>, dim3((unsigned) n_tiles), dim3(128), 0, st,
                                wq, sc, x, (int) n_rows, cand, part);
    check("mxfp8_screen_score");
    if (out_prob) {
        basalt::kernels::launch_pdl(mxfp8_screen_final_kernel<kN, true>, dim3(1), dim3(512), 0, st,
                                    static_cast<const uint8_t*>(head_mxfp8), x, n_tiles, cand, part, out_id, out_prob);
    } else {
        basalt::kernels::launch_pdl(mxfp8_screen_final_kernel<kN, false>, dim3(1), dim3(512), 0, st,
                                    static_cast<const uint8_t*>(head_mxfp8), x, n_tiles, cand, part, out_id, nullptr);
    }
    check("mxfp8_screen_final");
}

}  // namespace basalt::models::mistral5
