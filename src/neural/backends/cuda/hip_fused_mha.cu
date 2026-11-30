/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

#if defined(USE_HIP) && defined(USE_HIP_FUSED_MHA)

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "neural/backends/cuda/cuda_common.h"
#include "neural/backends/cuda/kernels.h"
#include "utils/exception.h"

namespace lczero {
namespace NS_BACKEND {
namespace {

constexpr int kSeqLen = 64;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;  // 128 threads = 4 Wave32
constexpr float kTwiceHalfMax = 131008.0f;

template <typename T>
__device__ __forceinline__ float ToFloat(T v);

template <>
__device__ __forceinline__ float ToFloat<half>(half v) {
  return __half2float(v);
}

template <>
__device__ __forceinline__ float ToFloat<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T FromFloat(float v);

template <>
__device__ __forceinline__ half FromFloat<half>(float v) {
  return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 FromFloat<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

#if defined(__GFX12__)
using Float8 = float __attribute__((ext_vector_type(8)));
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Short8 = short __attribute__((ext_vector_type(8)));

template <typename T>
struct WmmaTraits;

template <>
struct WmmaTraits<half> {
  using Frag = Half8;
  __device__ __forceinline__ static Float8 Mma(Frag a, Frag b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
  }
};

template <>
struct WmmaTraits<__nv_bfloat16> {
  using Frag = Short8;
  __device__ __forceinline__ static Float8 Mma(Frag a, Frag b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
  }
};

template <typename Frag>
__device__ __forceinline__ Frag LoadFrag8(const void* ptr) {
  uint4 raw = *reinterpret_cast<const uint4*>(ptr);
  Frag frag;
  __builtin_memcpy(&frag, &raw, sizeof(Frag));
  return frag;
}
#endif  // defined(__GFX12__)

// Native RDNA 4 (gfx12) Wave32 WMMA fused multi-head attention for chess
// transformers (fixed sequence length S = 64).
//
// Grid:  (num_heads, batch_size) -> one workgroup per (batch, head).
// Block: 128 threads (4 Wave32 warps); each warp computes 16 query rows.
//
// Input/Output layouts:
//   Q, K, V, O: [batch_size, 64, num_heads, kDepth] (stride d_model = H*D)
//   bias (opt): [batch_size, num_heads, 64, 64]
//
// Because S = 64, the entire K and V tiles fit in LDS and each warp holds its
// 16x64 attention scores completely in registers across softmax, eliminating
// all intermediate 64x64 global memory traffic and separate softmax launches.
template <typename T, int kDepth, bool kHasBias>
__global__ __launch_bounds__(kThreadsPerBlock) void HipFusedMhaGfx12Kernel(
    T* __restrict__ output, const T* __restrict__ q_ptr,
    const T* __restrict__ k_ptr, const T* __restrict__ v_ptr,
    const T* __restrict__ bias_ptr, int num_heads, float scale) {
#if defined(__GFX12__)
  static_assert(kDepth % 16 == 0, "kDepth must be a multiple of 16");
  constexpr int kDTiles = kDepth / 16;
  constexpr int kKStride = kDepth + 8;  // +8 padding avoids LDS bank conflicts
  constexpr int kVStride = kSeqLen + 8;
  constexpr int kPStride = kSeqLen + 8;

  using Traits = WmmaTraits<T>;
  using Frag = typename Traits::Frag;

  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane_id = lane & 15;     // 0..15: m in A, n in B and C/D
  const int lane_half = lane >> 4;   // 0..1: k-half in A/B, m-half in C/D
  const int d_model = num_heads * kDepth;
  const size_t head_base =
      static_cast<size_t>(b) * kSeqLen * d_model + static_cast<size_t>(h) * kDepth;

  __shared__ T sK[kSeqLen][kKStride];
  __shared__ T sV[kDepth][kVStride];
  __shared__ T sP[kWarpsPerBlock][16][kPStride];

  // 1. Cooperatively load K[64, kDepth] -> sK[64][kKStride] and
  //    V[64, kDepth] -> sV[kDepth][kVStride] (transposed for contiguous k loads).
  constexpr int kVecsPerRow = kDepth / 8;
  constexpr int kTotalVecs = kSeqLen * kVecsPerRow;
#pragma unroll
  for (int idx = tid; idx < kTotalVecs; idx += kThreadsPerBlock) {
    const int row = idx / kVecsPerRow;
    const int col = (idx % kVecsPerRow) * 8;
    const size_t g_off = head_base + static_cast<size_t>(row) * d_model + col;

    *reinterpret_cast<uint4*>(&sK[row][col]) =
        *reinterpret_cast<const uint4*>(&k_ptr[g_off]);

    uint4 v_raw = *reinterpret_cast<const uint4*>(&v_ptr[g_off]);
    T v_elems[8];
    __builtin_memcpy(v_elems, &v_raw, sizeof(v_elems));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sV[col + i][row] = v_elems[i];
    }
  }

  // Each warp loads its 16 rows of Q directly into WMMA A-fragments in VGPRs.
  Frag q_frag[kDTiles];
  const int q_load_row = warp_id * 16 + lane_id;
  const size_t q_row_off = head_base + static_cast<size_t>(q_load_row) * d_model;
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    q_frag[dt] = LoadFrag8<Frag>(&q_ptr[q_row_off + dt * 16 + lane_half * 8]);
  }

  __syncthreads();

  // 2. Phase 1: S = Q * K^T (16x64 per warp -> four 16x16 WMMA accumulators).
  Float8 acc[4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }

#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    const int k_col = dt * 16 + lane_half * 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      Frag k_frag = LoadFrag8<Frag>(&sK[nt * 16 + lane_id][k_col]);
      acc[nt] = Traits::Mma(q_frag[dt], k_frag, acc[nt]);
    }
  }

  // 3. Phase 2: Scale + optional smolgen bias + row-wise Softmax (in registers).
  // In gfx12 w32 WMMA, acc[nt][i] holds row m = lane_half * 8 + i and
  // column n = nt * 16 + lane_id. Lanes 0..15 hold all 64 keys for rows 0..7
  // (4 keys per lane), and lanes 16..31 hold all 64 keys for rows 8..15.
  const int m_local_base = lane_half * 8;
  const int q_row_base = warp_id * 16 + m_local_base;
  const T* bias_head =
      kHasBias ? (bias_ptr + (static_cast<size_t>(b) * num_heads + h) *
                                 (kSeqLen * kSeqLen))
               : nullptr;

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float s0 = acc[0][i] * scale;
    float s1 = acc[1][i] * scale;
    float s2 = acc[2][i] * scale;
    float s3 = acc[3][i] * scale;

    if constexpr (kHasBias) {
      const size_t b_off =
          static_cast<size_t>(q_row_base + i) * kSeqLen + lane_id;
      s0 += ToFloat(bias_head[b_off + 0]);
      s1 += ToFloat(bias_head[b_off + 16]);
      s2 += ToFloat(bias_head[b_off + 32]);
      s3 += ToFloat(bias_head[b_off + 48]);
    }

    if constexpr (std::is_same_v<T, half>) {
      s0 = fminf(fmaxf(s0, -kTwiceHalfMax), kTwiceHalfMax);
      s1 = fminf(fmaxf(s1, -kTwiceHalfMax), kTwiceHalfMax);
      s2 = fminf(fmaxf(s2, -kTwiceHalfMax), kTwiceHalfMax);
      s3 = fminf(fmaxf(s3, -kTwiceHalfMax), kTwiceHalfMax);
    }

    float row_max = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 8, 32));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 4, 32));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 2, 32));
    row_max = fmaxf(row_max, __shfl_xor(row_max, 1, 32));

    float e0 = __expf(s0 - row_max);
    float e1 = __expf(s1 - row_max);
    float e2 = __expf(s2 - row_max);
    float e3 = __expf(s3 - row_max);

    float row_sum = (e0 + e1) + (e2 + e3);
    row_sum += __shfl_xor(row_sum, 8, 32);
    row_sum += __shfl_xor(row_sum, 4, 32);
    row_sum += __shfl_xor(row_sum, 2, 32);
    row_sum += __shfl_xor(row_sum, 1, 32);

    const float inv_sum = __frcp_rn(row_sum);
    const int m_local = m_local_base + i;
    sP[warp_id][m_local][0 + lane_id] = FromFloat<T>(e0 * inv_sum);
    sP[warp_id][m_local][16 + lane_id] = FromFloat<T>(e1 * inv_sum);
    sP[warp_id][m_local][32 + lane_id] = FromFloat<T>(e2 * inv_sum);
    sP[warp_id][m_local][48 + lane_id] = FromFloat<T>(e3 * inv_sum);
  }

  // Warp-only fence so sP writes complete before this warp reads sP below.
  __builtin_amdgcn_wave_barrier();

  // 4. Phase 3: O = P * V (16x64 * 64xD -> 16xD per warp) and store to global.
#pragma unroll
  for (int dt = 0; dt < kDTiles; ++dt) {
    Float8 o_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int v_d = dt * 16 + lane_id;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int k_off = kt * 16 + lane_half * 8;
      Frag p_frag = LoadFrag8<Frag>(&sP[warp_id][lane_id][k_off]);
      Frag v_frag = LoadFrag8<Frag>(&sV[v_d][k_off]);
      o_acc = Traits::Mma(p_frag, v_frag, o_acc);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const size_t o_off = head_base +
                           static_cast<size_t>(q_row_base + i) * d_model + v_d;
      output[o_off] = FromFloat<T>(o_acc[i]);
    }
  }
#else
  (void)output;
  (void)q_ptr;
  (void)k_ptr;
  (void)v_ptr;
  (void)bias_ptr;
  (void)num_heads;
  (void)scale;
#endif  // defined(__GFX12__)
}

template <typename T, int kDepth>
void LaunchFusedMhaDepth(T* output, const T* q, const T* k, const T* v,
                         const T* bias, int batch_size, int num_heads,
                         float scale, cudaStream_t stream) {
  dim3 grid(num_heads, batch_size, 1);
  if (bias != nullptr) {
    HipFusedMhaGfx12Kernel<T, kDepth, true>
        <<<grid, kThreadsPerBlock, 0, stream>>>(output, q, k, v, bias,
                                                num_heads, scale);
  } else {
    HipFusedMhaGfx12Kernel<T, kDepth, false>
        <<<grid, kThreadsPerBlock, 0, stream>>>(output, q, k, v, nullptr,
                                                num_heads, scale);
  }
  ReportCUDAErrors(cudaGetLastError());
}

template <typename T>
void DispatchFusedMha(T* output, const T* q, const T* k, const T* v,
                      const T* bias, int batch_size, int num_heads, int depth,
                      cudaStream_t stream) {
  const float scale = 1.0f / sqrtf(static_cast<float>(depth));
  switch (depth) {
    case 16:
      LaunchFusedMhaDepth<T, 16>(output, q, k, v, bias, batch_size, num_heads,
                                 scale, stream);
      break;
    case 32:
      LaunchFusedMhaDepth<T, 32>(output, q, k, v, bias, batch_size, num_heads,
                                 scale, stream);
      break;
    case 48:
      LaunchFusedMhaDepth<T, 48>(output, q, k, v, bias, batch_size, num_heads,
                                 scale, stream);
      break;
    case 64:
      LaunchFusedMhaDepth<T, 64>(output, q, k, v, bias, batch_size, num_heads,
                                 scale, stream);
      break;
    case 80:
      LaunchFusedMhaDepth<T, 80>(output, q, k, v, bias, batch_size, num_heads,
                                 scale, stream);
      break;
    case 96:
      LaunchFusedMhaDepth<T, 96>(output, q, k, v, bias, batch_size, num_heads,
                                 scale, stream);
      break;
    case 128:
      LaunchFusedMhaDepth<T, 128>(output, q, k, v, bias, batch_size, num_heads,
                                  scale, stream);
      break;
    default:
      throw Exception("Unsupported head depth for HIP Fused MHA.");
  }
}

}  // namespace

bool hipFusedMHASupported(int depth) {
  switch (depth) {
    case 16:
    case 32:
    case 48:
    case 64:
    case 80:
    case 96:
    case 128:
      return true;
    default:
      return false;
  }
}

template <typename DataType>
void fusedMHA(void* output, void* mha_q, void* mha_k, void* mha_v, void* skip,
              int batch_size, int num_heads, int depth, cudaStream_t stream) {
  if constexpr (std::is_same_v<DataType, half>) {
    DispatchFusedMha<half>(static_cast<half*>(output),
                           static_cast<const half*>(mha_q),
                           static_cast<const half*>(mha_k),
                           static_cast<const half*>(mha_v),
                           static_cast<const half*>(skip), batch_size,
                           num_heads, depth, stream);
  }
#if LC0_CUDA_BF16_SUPPORTED
  else if constexpr (std::is_same_v<DataType, __nv_bfloat16>) {
    DispatchFusedMha<__nv_bfloat16>(static_cast<__nv_bfloat16*>(output),
                                    static_cast<const __nv_bfloat16*>(mha_q),
                                    static_cast<const __nv_bfloat16*>(mha_k),
                                    static_cast<const __nv_bfloat16*>(mha_v),
                                    static_cast<const __nv_bfloat16*>(skip),
                                    batch_size, num_heads, depth, stream);
  }
#endif
  else {
    throw Exception("HIP Fused MHA is only supported for FP16 and BF16.");
  }
}

template void fusedMHA<half>(void* output, void* mha_q, void* mha_k,
                             void* mha_v, void* skip, int batch_size,
                             int num_heads, int depth, cudaStream_t stream);

#if LC0_CUDA_BF16_SUPPORTED
template void fusedMHA<__nv_bfloat16>(void* output, void* mha_q, void* mha_k,
                                      void* mha_v, void* skip, int batch_size,
                                      int num_heads, int depth,
                                      cudaStream_t stream);
#endif

template void fusedMHA<float>(void* output, void* mha_q, void* mha_k,
                              void* mha_v, void* skip, int batch_size,
                              int num_heads, int depth, cudaStream_t stream);

}  // namespace NS_BACKEND
}  // namespace lczero

#endif  // defined(USE_HIP) && defined(USE_HIP_FUSED_MHA)
