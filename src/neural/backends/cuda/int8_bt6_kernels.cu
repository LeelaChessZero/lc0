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

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

// The kernels of the INT8 path for BT6 networks and their launchers.

#include "neural/backends/cuda/int8_bt6.cuh"
#include "neural/backends/cuda/int8_bt6_edge.cuh"
#include "neural/backends/cuda/int8_bt6_gemm.cuh"
#include "neural/backends/cuda/int8_launch.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

// The list of the pairs with channels (Bt6PairList) from the channels of every
// pair, bits [N, 64, 64], and the pair stream z [N, 64, 64, 16]; z0 [225, 16]
// is that of a pair without channels. One thread block per position, one thread
// per square i.
__global__ void bt6_pairs_kernel(const uint64_t* __restrict__ bits,
                                 const half* __restrict__ z,
                                 const half* __restrict__ z0,
                                 const Bt6PairList list) {
  __shared__ int count[64];
  // The numbers of a square's pairs with 8 or more, 7, ..., 1 channels, 16 bits
  // each.
  __shared__ uint4 classes[64];
  const int i = threadIdx.x;
  const size_t n = blockIdx.x;
  bits += (n * 64 + i) * 64;
  z += (n * 64 + i) * 64 * 16;
  uint64_t squares = 0;  // the j with a channel
  uint32_t own[4] = {};
  for (int j = 0; j < 64; j += 8) {
    uint64_t b[8];
#pragma unroll
    for (int k = 0; k < 8; k += 2) copyAs<uint4>(&b[k], bits + j + k);
    uint32_t any = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (b[k] == 0) continue;
      any |= 1u << k;
      const int c = 8 - min(__popcll(b[k]), 8);
      own[c / 2] += 1u << c % 2 * 16;
    }
    squares |= static_cast<uint64_t>(any) << j;
  }
  count[i] = __popcll(squares);
  copyAs<uint4>(&classes[i], own);
  __syncthreads();
  int at = 0;
  // Where the square's pairs with 8 - k channels go.
  uint32_t before[4] = {}, all[4] = {};
#pragma unroll 8
  for (int s = 0; s < 64; ++s) {
    at += s < i ? count[s] : 0;
    uint32_t c[4];
    copyAs<uint4>(c, &classes[s]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      before[k] += s < i ? c[k] : 0;
      all[k] += c[k];
    }
  }
  int to[8];
  int sum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    to[k] = sum + (before[k / 2] >> k % 2 * 16 & 0xffffu);
    sum += all[k / 2] >> k % 2 * 16 & 0xffffu;
  }
  if (i % 8 == 7) list.end[n * 8 + i / 8] = min(at + count[i], kBt6MaxPairs);
  for (; squares != 0; squares &= squares - 1, ++at) {
    const int j = __ffsll(static_cast<long long>(squares)) - 1;
    const uint64_t b = bits[j];
    const int place = to[8 - min(__popcll(b), 8)]++;
    const bool fits = at < kBt6MaxPairs;
    if (place < kBt6MaxPairs) {
      // A pair too many has no channels in the list and an existing number.
      const uint64_t c = fits ? b : 0;
      list.pairs[n * kBt6MaxPairs + place] =
          make_uint2(static_cast<uint32_t>(c),
                     static_cast<uint32_t>(c >> 32) | i << 2 | j << 8 |
                         min(at, kBt6MaxPairs - 1) << 14);
    }
    if (!fits) continue;
    const int offset = 15 * (i / 8 - j / 8 + 7) + (i % 8 - j % 8 + 7);
    half2 x[8], y[8];
    copyAs<uint4>(&x[0], z + j * 16);
    copyAs<uint4>(&x[4], z + j * 16 + 8);
    copyAs<uint4>(&y[0], z0 + offset * 16);
    copyAs<uint4>(&y[4], z0 + offset * 16 + 8);
    // The channels 2 q, 2 q + 1 (+ 8) of a pair are with lane 4 (row % 8) + q.
    const int row = at % 16;
    half2* dst = reinterpret_cast<half2*>(list.deltas + n * kBt6MaxPairs * 2 +
                                          at / 16 * 32 + row % 8 * 4) +
                 row / 8;
#pragma unroll
    for (int c = 0; c < 8; ++c)
      dst[c % 4 * 4 + c / 4 * 2] = __hsub2(x[c], y[c]);
  }
}

// The edge state e [N, 64, 64, 16] as INT8 with a scale per position and
// channel, in the order that bt6_attention_kernel loads. Thread t of a block
// (one position) has the pairs t, t + 256, ...
__global__ __launch_bounds__(256) void bt6_edge_codes_kernel(
    const half* __restrict__ e, uint32_t* __restrict__ codes,
    float* __restrict__ scale) {
  __shared__ float top[8][16];
  constexpr int kPairs = 16;
  const size_t n = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  e += n * 4096 * 16;
  uint4 raw[kPairs][2];
#pragma unroll
  for (int p = 0; p < kPairs; ++p) {
    int i, j;
    edge_pair(p * 256 + threadIdx.x, i, j);
    copyAs<uint4>(&raw[p][0], e + (i * 64 + j) * 16);
    copyAs<uint4>(&raw[p][1], e + (i * 64 + j) * 16 + 8);
  }
  float inv[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    float x = 0.0f;
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
      x = fmaxf(x,
                fabsf(__half2float(reinterpret_cast<const half*>(raw[p])[c])));
    }
    x = warpMax(x);
    if (lane == c) top[warp][c] = x;
  }
  __syncthreads();
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    float x = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) x = fmaxf(x, top[w][c]);
    const float s = fmaxf(x, 1e-6f) * (1.0f / 127.0f);
    if (threadIdx.x == c) scale[n * 16 + c] = s;
    inv[c] = 1.0f / s;
  }
#pragma unroll
  for (int p = 0; p < kPairs; ++p) {
    store_edge_codes(reinterpret_cast<const half*>(raw[p]), inv,
                     p * 256 + threadIdx.x, codes + n * 4096 * 4);
  }
}

// The norms of the pre-norm blocks, for rows of 1024 channels:
//   x = LayerNorm(r) * gammas + betas
// as row-scaled INT8, codes [M, 1024] and scale [8, M], or if codes is null as
// FP16. betas has the mu of the reading layer subtracted. A warp has a row at a
// time and keeps the weights in registers from row to row.
__global__ void bt6_norm_kernel(int N, const half* r,
                                const float* __restrict__ gammas,
                                const float* __restrict__ betas, float eps,
                                half* x, int8_t* __restrict__ codes,
                                float* __restrict__ scale, int M) {
  constexpr int C = 1024;
  constexpr int E = C / 32;
  constexpr int V = E / 8;
  const int lane = threadIdx.x & 31;
  float4 g[V][2], b[V][2];
#pragma unroll
  for (int j = 0; j < V; ++j) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int at = (j * 32 + lane) * 8 + k * 4;
      g[j][k] = *reinterpret_cast<const float4*>(gammas + at);
      b[j][k] = *reinterpret_cast<const float4*>(betas + at);
    }
  }
  const int step = gridDim.x * blockDim.x / 32;
#pragma nounroll
  for (int n = (blockIdx.x * blockDim.x + threadIdx.x) / 32; n < N; n += step) {
    const LaneRow<V> in(r + static_cast<size_t>(n) * C);
    // The values reach 20,000 with a common part per row: the squares are taken
    // of the differences from the mean.
    float v[E];
    float sum = 0.0f, squares = 0.0f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
      v[i] = in[i];
      sum += v[i];
    }
    const float mean = warpReduce(sum) * (1.0f / C);
#pragma unroll
    for (int i = 0; i < E; ++i) {
      v[i] -= mean;
      squares = __fmaf_rn(v[i], v[i], squares);
    }
    const float rs = rsqrtf(warpReduce(squares) * (1.0f / C) + eps);
    float top = 0.0f;
#pragma unroll
    for (int j = 0; j < V; ++j) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float& y = v[8 * j + i];
        y = __fmaf_rn(y * rs, reinterpret_cast<const float*>(g[j])[i],
                      reinterpret_cast<const float*>(b[j])[i]);
        top = fmaxf(top, fabsf(y));
      }
    }
    if (codes == nullptr) {
#pragma unroll
      for (int j = 0; j < V; ++j) {
        half h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = __float2half_rn(v[8 * j + i]);
        copyAs<uint4>(x + static_cast<size_t>(n) * C + (j * 32 + lane) * 8, h);
      }
      continue;
    }
    const float s = fmaxf(warpMax(top), 1e-20f) * (1.0f / 127.0f);
    const float inv = fast_rcp(s);
    if (lane < C / kChunk) scale[static_cast<size_t>(lane) * M + n] = s;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      const float* y = &v[8 * j];
      const uint2 q =
          make_uint2(pack4(code_bits(y[0], inv), code_bits(y[1], inv),
                           code_bits(y[2], inv), code_bits(y[3], inv)),
                     pack4(code_bits(y[4], inv), code_bits(y[5], inv),
                           code_bits(y[6], inv), code_bits(y[7], inv)));
      copyAs<uint2>(codes + static_cast<size_t>(n) * C + (j * 32 + lane) * 8,
                    &q);
    }
  }
}

// See Bt6Embedding(). One warp per row.
__global__ void bt6_embedding_kernel(int N, half* x,
                                     const Bt6EmbeddingWeights w, float eps,
                                     const half* __restrict__ mu,
                                     int8_t* __restrict__ codes,
                                     float* __restrict__ scale, int M) {
  constexpr int C = 1024;
  constexpr int E = C / 32;
  constexpr int V = E / 8;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kLayerNormRows + threadIdx.x / 32;
  if (n >= N) return;
  x += static_cast<size_t>(n) * C;
  const LaneRow<V> in(x), bias(w.bias), gammas(w.gammas), betas(w.betas),
      mult(w.mult + n % kTokens * C), add(w.add + n % kTokens * C), mean(mu);
  float v[E];
  float sum = 0.0f, squares = 0.0f;
#pragma unroll
  for (int i = 0; i < E; ++i) {
    v[i] = activate(in[i] + bias[i], ACTIVATION_MISH);
    sum += v[i];
  }
  const float center = warpReduce(sum) * (1.0f / C);
#pragma unroll
  for (int i = 0; i < E; ++i) {
    v[i] -= center;
    squares = __fmaf_rn(v[i], v[i], squares);
  }
  const float rs = rsqrtf(warpReduce(squares) * (1.0f / C) + eps);
  float top = 0.0f;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    half h[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = j * 8 + k;
      v[i] =
          __fmaf_rn(__fmaf_rn(v[i] * rs, gammas[i], betas[i]), mult[i], add[i]);
      h[k] = __float2half_rn(v[i]);
      v[i] -= mean[i];
      top = fmaxf(top, fabsf(v[i]));
    }
    copyAs<uint4>(x + (j * 32 + lane) * 8, h);
  }
  const float s = warpMax(top) * (1.0f / 127.0f);
  if (lane < C / kChunk) scale[static_cast<size_t>(lane) * M + n] = s;
#pragma unroll
  for (int j = 0; j < V; ++j) {
    store_codes(codes + static_cast<size_t>(n) * C + (j * 32 + lane) * 8,
                &v[8 * j], s);
  }
}

// Calibration: sum[c] += the sum over the rows of x [rows, C].
__global__ void bt6_column_sum_kernel(const half* x, int rows, int C,
                                      float* sum) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  double s = 0.0;
  for (int r = 0; r < rows; ++r) {
    s += __half2float(x[static_cast<size_t>(r) * C + c]);
  }
  sum[c] += static_cast<float>(s);
}

}  // namespace int8

using namespace int8;

size_t Bt6EdgeScratchBytes(int N) {
  // v and t [32 channels], three matrices for each of four heads; peaks.
  return static_cast<size_t>(N) *
         (4096 * (2 * 32 + 3 * 4) * sizeof(half) + 32 * sizeof(float));
}

void Bt6EdgeUpdate(int N, half* e, const half* logits, const Bt6EdgeWeights& w,
                   const Bt6Edge& out, void* scratch, cudaStream_t stream) {
  const size_t pairs = static_cast<size_t>(N) * 4096;
  half* v = static_cast<half*>(scratch);
  half* t = v + pairs * 32;
  half* a_in = t + pairs * 32;
  half* a_out = a_in + pairs * 4;
  half* gate_out = a_out + pairs * 4;
  float* peak = reinterpret_cast<float*>(gate_out + pairs * 4);
  bt6_edge_in_kernel<<<N * 8, 256, 0, stream>>>(e, logits, w, v, a_in, a_out,
                                                gate_out);
  const int triplet_smem = sizeof(Bt6TripletSmem);
  ReportCUDAErrors(cudaFuncSetAttribute(
      bt6_triplet_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      triplet_smem));
  bt6_triplet_kernel<<<N * 4, 128, triplet_smem, stream>>>(v, a_in, a_out,
                                                           gate_out, t);
  ReportCUDAErrors(cudaFuncSetAttribute(
      bt6_edge_out_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
      kEdgeOutSmem));
  bt6_edge_out_kernel<<<N * 2, 256, kEdgeOutSmem, stream>>>(t, w, e, peak);
  bt6_edge_quantize_kernel<<<N * 4, 256, 0, stream>>>(e, peak, out.codes,
                                                      out.scale);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6ColumnSum(const half* x, int rows, int C, float* sum,
                  cudaStream_t stream) {
  bt6_column_sum_kernel<<<C / 128, 128, 0, stream>>>(x, rows, C, sum);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6Pairs(int N, const uint64_t* bits, const half* z, const half* z0,
              const Bt6PairList& list, cudaStream_t stream) {
  bt6_pairs_kernel<<<N, 64, 0, stream>>>(bits, z, z0, list);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6EdgeCodes(int N, const half* e, const Bt6Edge& out,
                  cudaStream_t stream) {
  bt6_edge_codes_kernel<<<N, 256, 0, stream>>>(e, out.codes, out.scale);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6Embedding(int rows, half* x, const Bt6EmbeddingWeights& w, float eps,
                  const Int8Dense& next, const Int8Tensor& q,
                  cudaStream_t stream) {
  bt6_embedding_kernel<<<DivUp(rows, kLayerNormRows), kLayerNormRows * 32, 0,
                         stream>>>(rows, x, w, eps, next.mu.get(), q.codes,
                                   q.scale, PadRows(rows));
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6Norm(const Int8Device& device, int rows, const half* r,
             const Bt6NormWeights& w, float eps, half* x, const Int8Tensor& q,
             cudaStream_t stream) {
  // One block per SM, each warp with as many rows as that needs.
  const int blocks = DivUp(rows, kLayerNormRows);
  bt6_norm_kernel<<<DivUp(blocks, DivUp(blocks, device.sms)),
                    kLayerNormRows * 32, 0, stream>>>(
      rows, r, w.gammas, w.betas, eps, x, q.codes, q.scale, PadRows(rows));
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6GemmResidual(const Int8Device& device, const Int8Tensor& a,
                     const Int8Dense& layer, half* r, int rows,
                     cudaStream_t stream) {
  LaunchGemm(gemm_residual_kernel<128>, gemm_residual_kernel<64>, device, a,
             layer, 1, rows, stream, r);
}

void Bt6Attention(int N, const Bt6Heads& heads, const Bt6PairList& pairs,
                  const Bt6Edge& edge, const Bt6AttentionWeights& w,
                  const Int8Dense& next, const Int8Tensor& out, half* logits,
                  cudaStream_t stream) {
  const auto kernel = logits != nullptr ? bt6_attention_kernel<true>
                                        : bt6_attention_kernel<false>;
  const int bytes = sizeof(Bt6Smem);
  ReportCUDAErrors(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  kernel<<<N * (32 / kBt6Heads), kBt6Warps * 32, bytes, stream>>>(
      heads, pairs, edge.codes, edge.scale, w, next.mu.get(),
      PadRows(N * kTokens), out.codes, out.scale, logits);
  ReportCUDAErrors(cudaGetLastError());
}

namespace {
// Launches a kernel with large tiles, of `rows` rows and cols of the layer's
// outputs, in as many blocks as finish in the rounds that one per SM needs.
template <class... Params, class... Args>
void LaunchLarge(void (*kernel)(Params...), const Int8Device& device,
                 const Int8Tensor& a, const Int8Dense& layer, int tiles,
                 int rows, cudaStream_t stream, Args... args) {
  ReportCUDAErrors(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kLargeSmemBytes));
  kernel<<<DivUp(tiles, DivUp(tiles, device.sms)), 256, kLargeSmemBytes,
           stream>>>(a.codes, layer.weight.get(), a.scale,
                     layer.weight_scale.get(), layer.bias.get(), PadRows(rows),
                     layer.n, layer.k, args...);
  ReportCUDAErrors(cudaGetLastError());
}
}  // namespace

void Bt6GemmHeads(const Int8Device& device, const Int8Tensor& a,
                  const Int8Dense& layer, const Bt6Heads& out, int rows,
                  cudaStream_t stream) {
  const int tiles = DivUp(rows, 256) * (layer.n / 128);
  // With fewer tiles than SMs, smaller ones end sooner.
  if (tiles < device.sms) {
    LaunchGemm(gemm_heads_kernel<128>, gemm_heads_kernel<64>, device, a, layer,
               1, rows, stream, out);
  } else {
    LaunchLarge(gemm_heads_large_kernel, device, a, layer, tiles, rows, stream,
                out);
  }
}

void Bt6GemmGated(const Int8Device& device, const Int8Tensor& a,
                  const Int8Dense& layer, const Int8Dense& next,
                  const Int8Tensor& out, int rows, cudaStream_t stream) {
  LaunchLarge(gemm_gated_int8_kernel, device, a, layer,
              PadRows(rows) / 128 * (layer.n / 256), rows, stream,
              next.mu.get(), out.codes, out.scale);
}

}  // namespace NS_BACKEND
}  // namespace lczero
