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

// INT8 tensor-core GEMM (see INT8.md):
//
//   out[m, n] = sum_k x[m, k] * w[n, k]
//   x[m, k] ~ A[m, k] * scale_A[k / 128, m]    A [M, K] int8
//   w[n, k] ~ B[n, k] * scale_B[n]             B [N, K] int8
//
// M, N and K are multiples of 128. scale_A holds one scale per (row, 128
// channels) ("block scale") or one per row, repeated for every 128 channels
// ("row scale").
//
// A thread block of eight warps computes 128 x 128 tiles of the output, or one
// of four warps a tile of 64 x 128: the kernels are templates of the rows,
// kRows. The operands come 128 channels at a time from an OperandStream, the
// one part that differs between GPUs. The integer MMAs accumulate exactly; the
// sums are converted to FP32 and scaled after every 128 channels with block
// scales, once after the last with row scales. An epilogue applies scale_B and
// the bias and writes the tile.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "neural/backends/cuda/int8.h"
#include "utils/exception.h"
// Needs the above: activate(), warpReduce(), copyAs(), ...
#include "winograd_helper.inc"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr bool kCpAsync = false;
#else
constexpr bool kCpAsync = true;
#endif

constexpr int kTile = 128;   // columns of a tile
constexpr int kChunk = 128;  // channels that a thread block takes at once
// Each warp of a block has a part of its tile, 64 rows and 32 columns, as 4 x 4
// MMAs of 16 rows and 8 columns. Warp w has the columns from 32 (w % 4).
constexpr int kPartRows = 64;
constexpr int kPartCols = 32;

// What a lane holds of its warp's part of a tile: v[m][n][0] and [1] are row
// 16 m + lane / 4, columns 8 n + 2 (lane % 4) and the next; v[m][n][2] and
// [3] the same columns of the row 8 below.
using Part = float[4][4][4];
using IntPart = int[4][4][4];

// Shared memory of a thread block: the row maxima of store_int8(); a tile of
// FP16 or INT8 values on their way to or from global memory; with cp.async the
// stages of the operands. This is for 128 rows, 64 need less.
constexpr int kStagingOffset = 8 * kPartRows * 4;
constexpr int SmemBytes(bool cp_async) {
  return kStagingOffset + kTile * kTile * 2 +
         (cp_async ? 2 * (kTile + kTile) * kChunk : 0);
}

// ---- PTX wrappers ----------------------------------------------------------

// c += a b^T for 16 rows, 8 columns and 32 channels, on the fragments of
// m16n8k32. sm_75 computes it as four m8n8k16 on the same registers.
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4],
                                       const uint32_t (&b)[2]) {
  if constexpr (kCpAsync) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      asm volatile(
          "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
          "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
          : "+r"(c[i % 2 * 2]), "+r"(c[i % 2 * 2 + 1])
          : "r"(a[i]), "r"(b[i / 2]));
    }
  }
}

__device__ __forceinline__ unsigned shared_address(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// Four (two) 8 x 8 matrices of 16-bit elements from shared memory; lane i
// gives the address of row i % 8 of matrix i / 8.
__device__ __forceinline__ void ldmatrix_x4(uint32_t* d, const void* p) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(shared_address(p))
      : "memory");
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t* d, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(shared_address(p))
               : "memory");
}

// ---- operand stream --------------------------------------------------------

// The operands of one MMA step of 32 channels for a warp's part of a tile:
// a[m] for its rows 16 m .. + 15, b[n] for its columns 8 n .. + 7.
struct Fragments {
  alignas(16) uint32_t a[4][4];
  alignas(8) uint32_t b[4][2];
};

// The operands of a thread block are a stream of chunks: chunk g is 128
// channels of kRows rows of A and of 128 rows of B, those that
// where(g, k, a_row, b_row) names. Every thread of the block runs
//   ops.start();
//   for g = 0, 1, ..., total - 1:
//     ops.wait(g);
//     for step = 0 .. 3:  ops.fragments(g, step, f), and the MMAs on f
// Behind the last chunk of a K it may call ops.rest(), before code that needs
// many registers: the stream then holds none.
//
// With cp.async every thread copies its share of a chunk to a stage in shared
// memory while the MMAs of the chunk before run. The MMAs for 64 rows take less
// time than that needs, so these copies are two chunks ahead.
template <int kRows, class Where, bool = kCpAsync>
struct OperandStream {
  const int8_t* A;
  const int8_t* B;
  int M, N, K;
  const Where& where;
  uint8_t* smem;
  int total;
  // The chunk that fetch() copies next: its number, the channels from it to
  // the end of K, and this thread's first vector of it in A and in B.
  int next = 0;
  int left = 0;
  const int8_t* a_src;
  const int8_t* b_src;
  static constexpr int kStages = kRows == 64 ? 3 : 2;
  static constexpr int kStageBytes = (kRows + kTile) * kChunk;
  static constexpr int kStagesOffset = kStagingOffset + kRows * kTile * 2;
  static_assert(kStagesOffset + kStages * kStageBytes <= SmemBytes(true));

  // Byte i of a stage, which holds the rows of A, then those of B, as rows of
  // 128 bytes. Swizzled: in plain order the rows that an ldmatrix reads would
  // share two groups of memory banks.
  __device__ __forceinline__ uint8_t* stage(int g, int i) const {
    return smem + kStagesOffset + g % kStages * kStageBytes +
           (i ^ ((i & 896) >> 3));
  }
  // A row has eight 16-byte vectors; the 2 kRows threads take kRows / 4 rows at
  // a time. Addresses are kept from chunk to chunk instead of being computed:
  // what a warp executes between its MMAs is time without MMAs.
  __device__ __forceinline__ void fetch() {
    if (next < total) {
      if (left == 0) {
        int k, a_row, b_row;
        where(next, k, a_row, b_row);
        const size_t first =
            static_cast<size_t>(threadIdx.x / 8) * K + k + threadIdx.x % 8 * 16;
        a_src = A + static_cast<size_t>(a_row) * K + first;
        b_src = B + static_cast<size_t>(b_row) * K + first;
        left = K - k;
      }
      uint8_t* dst = stage(next, threadIdx.x * 16);
      const auto copy = [](uint8_t* dst, const int8_t* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :
                     : "l"(__cvta_generic_to_shared(dst)), "l"(src)
                     : "memory");
      };
#pragma unroll
      for (int row = 0; row < kTile; row += kRows / 4) {
        const size_t src = static_cast<size_t>(row) * K;
        if (row < kRows) copy(dst + row * kChunk, a_src + src);
        copy(dst + (kRows + row) * kChunk, b_src + src);
      }
      a_src += kChunk;
      b_src += kChunk;
      left -= kChunk;
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
    ++next;
  }
  __device__ __forceinline__ void start() {
#pragma unroll
    for (int i = 1; i < kStages; ++i) fetch();
  }
  __device__ __forceinline__ void wait(int) const {
    // Every thread's part of the chunk has arrived, and every warp is done
    // with the chunk before it, whose stage the next copy takes.
    asm volatile("cp.async.wait_group %0;" : : "n"(kStages - 2) : "memory");
    __syncthreads();
  }
  __device__ __forceinline__ void fragments(int g, int step, Fragments& f) {
    // Behind the first MMAs, so that the tensor cores start at once.
    if (step == 1) fetch();
    const int lane = threadIdx.x & 31;
    const int a_row = threadIdx.x / 128 * kPartRows + lane % 16;
    const int b_row = kRows + threadIdx.x / 32 % 4 * kPartCols + lane % 8;
    const uint8_t* a = stage(g, a_row * kChunk + step * 32 + lane / 16 * 16);
    const uint8_t* b = stage(g, b_row * kChunk + step * 32 + lane / 8 % 2 * 16);
#pragma unroll
    for (int m = 0; m < 4; ++m) ldmatrix_x4(f.a[m], a + m * 16 * kChunk);
#pragma unroll
    for (int n = 0; n < 4; ++n) ldmatrix_x2(f.b[n], b + n * 8 * kChunk);
  }
  __device__ __forceinline__ void rest() const {}
};

// Without cp.async the operands go from global memory straight to registers.
// Lane 4 r + t loads the 16 bytes from 16 t of a piece of 64 channels
// (Int8Offset()) of row r of each group of eight rows. Its four words are its
// fragments for two MMA steps; the steps then cover the piece in another
// partition than consecutive channels, the same one for A and B, on which the
// integer sum does not depend. A piece is requested when the MMAs of the piece
// before it begin, so there are two sets of registers.
template <int kRows, class Where>
struct OperandStream<kRows, Where, false> {
  const int8_t* A;
  const int8_t* B;
  int M, N, K;
  const Where& where;
  uint8_t* smem;
  int total;
  // The piece that request() takes next: its number, the pieces from it to
  // the end of K, and this lane's bytes of it in the warp's first row group.
  int next = 0;
  int left = 0;
  const int8_t* a_src;
  const int8_t* b_src;
  uint4 a_held[2][8];
  uint4 b_held[2][4];

  __device__ __forceinline__ void request(int set) {
    if (left == 0) {
      int k, a_row, b_row;
      where(next / 2, k, a_row, b_row);
      a_row += threadIdx.x / 128 * kPartRows;
      b_row += threadIdx.x / 32 % 4 * kPartCols;
      a_src = A + Int8Offset(false, a_row, k, M, K) + threadIdx.x % 32 * 16;
      b_src = B + Int8Offset(false, b_row, k, N, K) + threadIdx.x % 32 * 16;
      left = (K - k) / 64;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a_held[set][i] = __ldg(reinterpret_cast<const uint4*>(a_src + i * 512));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      b_held[set][i] = __ldg(reinterpret_cast<const uint4*>(b_src + i * 512));
    }
    a_src += static_cast<size_t>(M) * 64;
    b_src += static_cast<size_t>(N) * 64;
    --left;
    ++next;
  }
  __device__ __forceinline__ void start() const {}
  __device__ __forceinline__ void wait(int) const {}
  __device__ __forceinline__ void fragments(int g, int step, Fragments& f) {
    const int set = step / 2;  // the piece of the chunk, and its registers
    if (step % 2 == 0) {
      // Nothing is requested across the end of K: what follows it needs the
      // registers. So the first piece of a K is requested when it is due.
      if (next == g * 2 + set) request(set);
      if (left > 0) request(1 - set);
    }
    const auto word = [step](const uint4& v, int i) {
      return step % 2 == 0 ? (i == 0 ? v.x : v.y) : (i == 0 ? v.z : v.w);
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        f.a[i][2 * j] = word(a_held[set][2 * i], j);
        f.a[i][2 * j + 1] = word(a_held[set][2 * i + 1], j);
        f.b[i][j] = word(b_held[set][i], j);
      }
    }
  }
  // The compiler cannot see that neither set is needed any more at the end of
  // K; so they get a value that costs no register.
  __device__ __forceinline__ void rest() {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      a_held[0][i] = a_held[1][i] = b_held[0][i / 2] = b_held[1][i / 2] =
          make_uint4(0, 0, 0, 0);
    }
  }
};

// ---- the values of a tile --------------------------------------------------

// sum += the MMAs of chunk g.
template <class Stream>
__device__ __forceinline__ void mma_chunk(Stream& ops, int g, IntPart& sum) {
  Fragments f;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    ops.fragments(g, step, f);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int n = 0; n < 4; ++n) mma_s8(sum[m][n], f.a[m], f.b[n]);
    }
  }
}

// The scales of a lane's rows, from that of its warp's first row: s[m][0] for
// row 16 m + lane / 4, s[m][1] for the row 8 below.
__device__ __forceinline__ void load_row_scales(const float* scale, int lane,
                                                float (&s)[4][2]) {
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    s[m][0] = __ldg(scale + m * 16 + lane / 4);
    s[m][1] = __ldg(scale + m * 16 + lane / 4 + 8);
  }
}

// v += float(sum) * scale of the row, sum = 0.
__device__ __forceinline__ void fold(IntPart& sum, const float (&s)[4][2],
                                     Part& v) {
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[m][n][e] = __fmaf_rn(static_cast<float>(sum[m][n][e]), s[m][e / 2],
                               v[m][n][e]);
        sum[m][n][e] = 0;
      }
    }
  }
}

// v = v * scale_B + bias, both from the part's first column.
__device__ __forceinline__ void apply_bias(const float* scale_B,
                                           const half* bias, int lane,
                                           Part& v) {
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int col = n * 8 + lane % 4 * 2;
    const float2 b =
        __half22float2(*reinterpret_cast<const half2*>(bias + col));
    const float2 s = *reinterpret_cast<const float2*>(scale_B + col);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        v[m][n][e] = __fmaf_rn(v[m][n][e], s.x, b.x);
        v[m][n][e + 1] = __fmaf_rn(v[m][n][e + 1], s.y, b.y);
      }
    }
  }
}

// Where element (row, col) of a warp's part of an FP16 tile lies in shared
// memory. The four 16-byte pieces of a row are rotated by row / 2, so that the
// same piece of eight rows, which a warp reads or writes at once, is spread
// over the memory banks.
__device__ __forceinline__ int staged_offset(int row, int col) {
  return row * kPartCols + (col ^ ((row & 6) << 2));
}

// The part as FP16 into shared memory.
__device__ __forceinline__ void stage_fp16(const Part& v, int lane, half* dst) {
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
      for (int e = 0; e < 4; e += 2) {
        const int at =
            staged_offset(m * 16 + lane / 4 + e * 4, n * 8 + lane % 4 * 2);
        *reinterpret_cast<half2*>(dst + at) =
            __float22half2_rn(make_float2(v[m][n][e], v[m][n][e + 1]));
      }
    }
  }
}

// v -= mu, from the part's first column.
__device__ __forceinline__ void center(const half* mu, int lane, Part& v) {
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const float2 c = __half22float2(
        *reinterpret_cast<const half2*>(mu + n * 8 + lane % 4 * 2));
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int e = 0; e < 4; ++e) v[m][n][e] -= e % 2 == 0 ? c.x : c.y;
    }
  }
}

// Writes a tile as block-scaled INT8, the input of the next GEMM: codes [M, N]
// and scale [N / 128, M], with the maximum of a row's 128 values as 127. (row0,
// col0) is the first element of the warp's part. The four warps that share a
// row exchange its maximum through shared memory; the codes are staged there,
// so that they are written with 16-byte stores.
__device__ __forceinline__ void store_int8(const Part& v, int row0, int col0,
                                           uint8_t* smem, int8_t* codes,
                                           float* scale, int M, int N) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  float* row_max = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      float top = 0.0f;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        top = fmaxf(top, fmaxf(fabsf(v[m][n][e]), fabsf(v[m][n][e + 1])));
      }
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
      top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
      if (lane % 4 == 0) {
        row_max[warp * kPartRows + m * 16 + lane / 4 + e * 4] = top;
      }
    }
  }
  __syncthreads();
  row_max += warp / 4 * 4 * kPartRows;
  uint8_t* st = smem + kStagingOffset + warp * kPartRows * kPartCols;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      const int r = m * 16 + lane / 4 + e * 4;
      float top = 0.0f;
#pragma unroll
      for (int w = 0; w < 4; ++w) top = fmaxf(top, row_max[w * kPartRows + r]);
      const float s = top * (1.0f / 127.0f);
      const float inv = s > 0.0f ? 1.0f / s : 0.0f;
      if (warp % 4 == 0 && lane % 4 == 0) {
        scale[static_cast<size_t>(col0 / kTile) * M + row0 + r] = s;
      }
      // No clamp: the scale comes from the maximum of these very values.
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int at = r * kPartCols + n * 8 + lane % 4 * 2;
        int8_t q[2];
        q[0] = __float2int_rn(v[m][n][e] * inv);
        q[1] = __float2int_rn(v[m][n][e + 1] * inv);
        copyAs<uint16_t>(&st[at], q);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = i * 16 + lane / 2;
    const int c = lane % 2 * 16;
    copyAs<uint4>(codes + Int8Offset(kCpAsync, row0 + r, col0 + c, M, N),
                  &st[r * kPartCols + c]);
  }
}

// ---- the kernels -----------------------------------------------------------

// The output is M / kRows x N / 128 tiles, numbered row by row. Thread block b
// computes the tiles b, b + grid, b + 2 grid, ... one after the other, as one
// operand stream: the first operands of a tile arrive during the epilogue of
// the tile before.
template <int kRows, bool kRowScale, class Epilogue>
__device__ __forceinline__ void gemm(const int8_t* A, const int8_t* B,
                                     const float* scale_A, int M, int N, int K,
                                     const Epilogue& epilogue) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int chunks = K / kChunk;
  const int grid = gridDim.x;
  const int tiles = (N / kTile * (M / kRows) - 1 - blockIdx.x) / grid + 1;
  const int lane = threadIdx.x & 31;

  const auto origin = [&](int j, int& row, int& col) {
    const int tile = blockIdx.x + j * grid;
    row = tile / (N / kTile) * kRows;
    col = tile % (N / kTile) * kTile;
  };
  const auto where = [&](int g, int& k, int& a_row, int& b_row) {
    k = g % chunks * kChunk;
    origin(g / chunks, a_row, b_row);
  };
  OperandStream<kRows, decltype(where)> ops{A, B,     M,    N,
                                            K, where, smem, tiles * chunks};
  ops.start();
  for (int j = 0, g = 0; j < tiles; ++j) {
    int row0, col0;
    origin(j, row0, col0);
    row0 += threadIdx.x / 128 * kPartRows;
    col0 += threadIdx.x / 32 % 4 * kPartCols;
    Part v = {};
    IntPart sum = {};
    float s[4][2];
    for (int i = 0; i < chunks; ++i, ++g) {
      if (!kRowScale || i == 0) {
        load_row_scales(scale_A + static_cast<size_t>(i) * M + row0, lane, s);
      }
      ops.wait(g);
      mma_chunk(ops, g, sum);
      if (!kRowScale || i == chunks - 1) fold(sum, s, v);
    }
    epilogue(v, row0, col0, lane, smem);
  }
}

// out = x @ w^T + bias in FP16. The epilogue is bound by the bytes it stores,
// so the part goes out through shared memory, with 16-byte stores.
template <int kRows, bool kRowScale>
__global__ __launch_bounds__(2 * kRows, 1) void gemm_fp16_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K,
    half* __restrict__ out) {
  gemm<kRows, kRowScale>(
      A, B, scale_A, M, N, K,
      [=](Part& v, int row0, int col0, int lane, uint8_t* smem) {
        half* st = reinterpret_cast<half*>(smem + kStagingOffset) +
                   threadIdx.x / 32 * kPartRows * kPartCols;
        apply_bias(scale_B + col0, bias + col0, lane, v);
        stage_fp16(v, lane, st);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = i * 8 + lane / 4;
          const int c = lane % 4 * 8;
          copyAs<uint4>(&out[static_cast<size_t>(row0 + r) * N + col0 + c],
                        &st[staged_offset(r, c)]);
        }
      });
}

// codes, scale = INT8 form of mish(x @ w^T + bias) - mu
template <int kRows>
__global__ __launch_bounds__(2 * kRows, 1) void gemm_mish_int8_kernel(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ scale_A, const float* __restrict__ scale_B,
    const half* __restrict__ bias, int M, int N, int K,
    const half* __restrict__ mu, int8_t* __restrict__ codes,
    float* __restrict__ scale) {
  gemm<kRows, false>(A, B, scale_A, M, N, K,
                     [=](Part& v, int row0, int col0, int lane, uint8_t* smem) {
                       apply_bias(scale_B + col0, bias + col0, lane, v);
#pragma unroll
                       for (int i = 0; i < 64; ++i) {
                         float& x = v[i / 16][i / 4 % 4][i % 4];
                         x = mishActivate(x);
                       }
                       center(mu + col0, lane, v);
                       store_int8(v, row0, col0, smem, codes, scale, M, N);
                     });
}

}  // namespace int8
}  // namespace NS_BACKEND
}  // namespace lczero
