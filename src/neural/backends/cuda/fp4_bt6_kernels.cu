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

// The kernels of the BT6 blocks with NVFP4 operands and their launchers.
//
// An instruction of the tensor cores makes 16 x 8 sums of 64 products of codes
// and applies the scales of both operands to each 16 of them. It costs a little
// more energy than an INT8 one of 32 products, and the operands are 0.56 of the
// bytes.

#include "neural/backends/cuda/fp4_bt6.h"
#include "neural/backends/cuda/int8_bt6.cuh"
#include "neural/backends/cuda/int8_bt6_gemm.cuh"
#include "neural/backends/cuda/int8_launch.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace fp4 {

using namespace int8;

// c += a b^T for 16 rows, 8 columns and 64 channels. sa, sb: the scales of the
// four blocks: of a's row lane / 4 and that 8 below it in two lanes of a quad,
// 2 lane_a and the next, of b's row lane / 4 in its lane lane_b.
__device__ __forceinline__ void mma_nvfp4(float (&c)[4], const uint32_t (&a)[4],
                                          const uint32_t (&b)[2], uint32_t sa,
                                          uint32_t sb, uint16_t lane_a,
                                          uint16_t lane_b) {
  constexpr uint16_t kFirst = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::"
      "4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, "
      "%9}, {%0, %1, %2, %3}, {%10}, {%12, %13}, {%11}, {%12, %14};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(sa), "r"(sb), "h"(kFirst), "h"(lane_a), "h"(lane_b));
}

// 16 bytes from global to shared memory if yes, without a branch.
__device__ __forceinline__ void async_copy16_if(bool yes, void* dst,
                                                const void* src) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.s32 p, %2, 0;\n"
      "@p cp.async.cg.shared.global [%0], [%1], 16;\n}"
      :
      : "r"(shared_address(dst)), "l"(src), "r"(static_cast<int>(yes))
      : "memory");
}
// The same for 4 bytes, which come through the L1 cache.
__device__ __forceinline__ void async_copy4_if(bool yes, void* dst,
                                               const void* src) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.s32 p, %2, 0;\n"
      "@p cp.async.ca.shared.global [%0], [%1], 4;\n}"
      :
      : "r"(shared_address(dst)), "l"(src), "r"(static_cast<int>(yes))
      : "memory");
}

struct Operand {
  const uint8_t* codes;
  const uint8_t* scales;
};

constexpr int kStageValues = 128;  // channels in a stage of shared memory
constexpr int kRowBytes = kStageValues / 2;
constexpr int kScaleBytes = kStageValues / 16;
constexpr int kSmem = 101376;
// What is before the stages is for the epilogues: 2 KB for each warp, then what
// belongs to the rows and to the columns of a tile (RowNorm, Columns). All that
// they need of the memory is asked for ahead, while the products are computed.
constexpr int kStagesAt = 18432;
constexpr int kRowsAt = 8 * 2048;
constexpr int kColumnsAt = kRowsAt + 1024;
static_assert(kStagesAt == kColumnsAt + 1024);

template <int kM>
using Sum = float[kM][8][4];  // of a lane, for kM * 16 rows and 64 columns

// Tiles of kRows x kCols outputs; each of the eight warps has kM * 16 x 64 of
// it: 256 x 128 or 128 x 256 with kM = 4. A small batch does not have such a
// tile for every SM; with kM = 2 (128 x 128) and kM = 1 (128 x 64, 64 x 128) it
// takes less time for more traffic.
template <int kRows, int kCols, int kM>
struct Tiles {
  static_assert(kRows * kCols == 8 * kM * 16 * 64);
  static constexpr int kColParts = kCols / 64;
  static constexpr int kLines = kRows + kCols;  // rows of a and of b
  static constexpr int kStageBytes = kLines * (kRowBytes + kScaleBytes);
  static constexpr int kStages = kM == 4 ? 3 : kM == 2 ? 4 : 5;
  static_assert(kStagesAt + kStages * kStageBytes <= kSmem);
  // Where the thread's pieces of the operands begin for a tile.
  struct Source {
    const uint8_t *a, *b, *scales;
  };
  struct Fragments {
    alignas(16) uint32_t a[kM][4];
    alignas(16) uint32_t b[8][2];
  };
  // The lane's scales of a chunk, for both steps, see Fp4ScalePlaceA().
  struct Scales {
    alignas(16) uint32_t a[4];
    alignas(16) uint32_t b[4];
  };
  const Operand a, b;
  const int M, N, K;
  uint8_t* const smem;
  const int first;  // the block with the first tile
  const int chunks, tiles;
  int g = 0;
  Source next;

  __device__ __forceinline__ Tiles(const Operand& a, const Operand& b, int M,
                                   int N, int K, uint8_t* smem, int first = 0)
      : a(a),
        b(b),
        M(M),
        N(N),
        K(K),
        smem(smem),
        first(first),
        chunks(K / kStageValues),
        tiles((N / kCols * ((M + kRows - 1) / kRows) + gridDim.x - 1 -
               blockIdx.x) /
              (gridDim.x - first)),
        next(source(0)) {
    fetch(0, next, 0);
    fetch(1, next, 1);
    arrived<1>();
#pragma unroll
    for (int i = 2; i < kStages; ++i) fetch(i, next, i);
  }
  // The first row and column of the block's tile j, and of the warp's part.
  __device__ __forceinline__ void tile(int j, int& row, int& col) const {
    const int t = blockIdx.x - first + j * (gridDim.x - first);
    row = t / (N / kCols) * kRows;
    col = t % (N / kCols) * kCols;
  }
  __device__ __forceinline__ void part(int j, int& row, int& col) const {
    tile(j, row, col);
    row += threadIdx.x / 32 / kColParts * (kM * 16);
    col += threadIdx.x / 32 % kColParts * 64;
  }
  __device__ __forceinline__ uint8_t* stage(int g) const {
    return smem + kStagesAt + g % kStages * kStageBytes;
  }
  // Piece c of 16 bytes of a row: in other memory banks for the eight rows that
  // an ldmatrix reads together.
  __device__ static __forceinline__ int piece(int row, int c) {
    return (row * 4 + (c ^ row >> 1 & 3)) * 16;
  }
  __device__ __forceinline__ Source source(int j) const {
    int row, col;
    tile(j, row, col);
    const int t = threadIdx.x / 4, c = threadIdx.x % 4 * 16;
    const int line = threadIdx.x * 2;
    return {a.codes + (row + t) * kRowBytes + c,
            b.codes + (col + t) * kRowBytes + c,
            line < kRows ? a.scales + (row + line) * kScaleBytes
                         : b.scales + (col + line - kRows) * kScaleBytes};
  }
  // Stage g becomes chunk k of the tile at s: every thread copies a piece of
  // every 64th row, and the first ones the scales of two rows.
  __device__ __forceinline__ void fetch(int g, const Source& s, int k) const {
    const bool yes = g < tiles * chunks;
    const int line = threadIdx.x * 2;
    const size_t row_a = static_cast<size_t>(k) * M;
    const size_t row_b = static_cast<size_t>(k) * N;
    uint8_t* const to = stage(g);
    uint8_t* const dst = to + piece(threadIdx.x / 4, threadIdx.x % 4);
#pragma unroll
    for (int i = 0; i < kRows / 64; ++i) {
      async_copy16_if(yes, dst + i * 64 * kRowBytes,
                      s.a + (row_a + i * 64) * kRowBytes);
    }
#pragma unroll
    for (int i = 0; i < kCols / 64; ++i) {
      async_copy16_if(yes, dst + (kRows + i * 64) * kRowBytes,
                      s.b + (row_b + i * 64) * kRowBytes);
    }
    async_copy16_if(yes && line < kLines,
                    to + kLines * kRowBytes + line * kScaleBytes,
                    s.scales + (line < kRows ? row_a : row_b) * kScaleBytes);
    async_commit();
  }
  // Until all but the last kOpen stages that were asked for are there.
  template <int kOpen>
  __device__ static __forceinline__ void arrived() {
    asm volatile("cp.async.wait_group %0;" : : "n"(kOpen) : "memory");
    __syncthreads();
  }
  template <int kStep>
  __device__ __forceinline__ void load(Fragments& f) const {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int a0 = warp / kColParts * (kM * 16);
    const int b0 = kRows + warp % kColParts * 64;
    const uint8_t* const from = stage(g);
    const uint8_t* a = from + piece(a0 + lane % 16, kStep * 2 + lane / 16);
    const uint8_t* b =
        from + piece(b0 + lane % 8 + lane / 16 * 8, kStep * 2 + lane / 8 % 2);
#pragma unroll
    for (int m = 0; m < kM; ++m) ldmatrix_x4(f.a[m], a + m * 16 * kRowBytes);
    // Two times eight rows of b with an instruction.
#pragma unroll
    for (int n = 0; n < 8; n += 2) {
      ldmatrix_x4(f.b[n], b + n * 8 * kRowBytes);
    }
  }
  __device__ __forceinline__ void load(Scales& s) const {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int a0 = warp / kColParts * (kM * 16);
    const int b0 = kRows + warp % kColParts * 64;
    const uint8_t* const scales = stage(g) + kLines * kRowBytes;
    // Of the warp's four times 16 rows of a the first that a pair of lanes is
    // for; with kM = 1 both are for the same.
    const int m = a0 % 64 / 16 + (kM == 1 ? 0 : lane / 2 % 2);
    const uint8_t* const a =
        scales + a0 / 64 * 64 * kScaleBytes +
        Fp4ScalePlaceA(m * 16 + lane / 4 + lane % 2 * 8, 0);
    if constexpr (kM == 4) {
      copyAs<uint4>(s.a, a);
    } else {
      copyAs<uint32_t>(&s.a[0], a);
      copyAs<uint32_t>(&s.a[1], a + 8);
    }
    copyAs<uint4>(s.b, scales + b0 * kScaleBytes + lane * 16);
  }
  // A piece of b stays while a changes: the instructions can keep it, but not
  // one of a.
  template <int kStep>
  __device__ static __forceinline__ void add(const Fragments& f,
                                             const Scales& s, Sum<kM>& sum) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        mma_nvfp4(sum[m][n], f.a[m], f.b[n],
                  s.a[kM == 4 ? kStep * 2 + m / 2 : kStep],
                  s.b[kStep * 2 + n / 4], kM == 1 ? 0 : m % 2, n % 4);
      }
    }
  }
  // The products of the next tile, for the warp's part. A warp takes the
  // operands of a step before the products of the step before. A chunk is one
  // basic block: at the end of one a warp waits for its last product, and what
  // stands before the first product of the next is not hidden behind any.
  // request: asks for what the epilogue needs, when all warps have left that of
  // the tile before. It is there at the end.
  template <class Request>
  __device__ __forceinline__ void multiply(Sum<kM>& sum,
                                           const Request& request) {
    const Source now = next;
    next = source(g / chunks + 1);
    Fragments f[2];
    Scales s;
    if (g > 0) __syncthreads();
    request();
    load<0>(f[0]);
#pragma unroll 1
    for (int i = 0; i < chunks; ++i) {
      load(s);
      load<1>(f[1]);
      add<0>(f[0], s, sum);
      ++g;
      arrived<kStages - 2>();
      load<0>(f[0]);  // in the last round for nothing
      const int k = i + kStages;
      const bool over = k >= chunks;
      fetch(g + kStages - 1,
            {over ? next.a : now.a, over ? next.b : now.b,
             over ? next.scales : now.scales},
            over ? k - chunks : k);
      add<1>(f[1], s, sum);
    }
  }
};

__device__ __forceinline__ Fp4RowOffsets row_offsets(float mean, float sd,
                                                     float unit) {
  return {__float2half_rn(-mean * unit), __float2half_rn(-sd * unit)};
}

// The constants of the kCols columns of a tile: factors, biases and what else a
// kernel needs of them (other), and kMu means of the layer that reads the
// output.
template <int kCols, int kMu>
struct Columns {
  float factor[kCols];
  half bias[kCols], other[kCols];
  half mu[kMu == 0 ? 1 : kMu];
  // Asks for them, for the tile's first column. other and mu may be null.
  __device__ __forceinline__ void fetch(const float* f, const half* b,
                                        const half* o, const half* m) {
    constexpr int kBias = kCols / 4, kOther = kBias + kCols / 8;
    constexpr int kNext = kOther + kCols / 8, kEnd = kNext + kMu / 8;
    const int t = threadIdx.x;
    const void* from = f + t * 4;
    if (t >= kBias) from = b + (t - kBias) * 8;
    if (t >= kOther) from = o + (t - kOther) * 8;
    if (t >= kNext) from = m + (t - kNext) * 8;
    const bool yes =
        t < kOther || (t < kNext ? o != nullptr : t < kEnd && m != nullptr);
    async_copy16_if(yes, reinterpret_cast<uint8_t*>(this) + t * 16, from);
  }
  __device__ __forceinline__ float2 factors(int col) const {
    return *reinterpret_cast<const float2*>(factor + col);
  }
  __device__ static __forceinline__ float2 two(const half* p) {
    return __half22float2(*reinterpret_cast<const half2*>(p));
  }
};

// Finishes a row for the product behind a norm.
__device__ __forceinline__ half2 finish_row(const Fp4RowNorm& n, int M,
                                            size_t row) {
  float sum = 0.0f, squares = 0.0f;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float2 part =
        __half22float2(n.parts[static_cast<size_t>(p) * M + row]);
    sum += part.x;
    squares += part.y;
  }
  const float mean = sum * (1.0f / 1024.0f);
  const float variance = __fmaf_rn(
      -mean, mean, __fmaf_rn(squares, 1.0f / 1024.0f, n.eps * n.unit * n.unit));
  const float inv = fast_rsqrt(variance);
  const Fp4RowOffsets of = n.offsets[row];
  const float to_r = 1.0f / n.unit;
  const float s = variance * inv * to_r;
  const float m = (mean - __half2float(of.mean)) * to_r;
  n.next_offsets[row] =
      row_offsets(__fmaf_rn(n.next.step, s, m), n.next.ratio * s, n.next.unit);
  return __floats2half2_rn(inv, __fmaf_rn(-__half2float(of.sd), inv, -1.0f));
}
__device__ __forceinline__ bool is_zero(half2 x) {
  return *reinterpret_cast<const uint32_t*>(&x) == 0;
}

// The rest of a norm (Fp4RowNorm) for the products of a tile of kRows rows.
template <int kRows>
struct RowNorm {
  const Fp4RowNorm n;
  const int M;
  uint8_t* const smem;
  // The blocks in front of the tiles, one for 256 rows. They are through before
  // a tile's first operands are there.
  __device__ static __forceinline__ int blocks(int M) {
    return (M + 255) / 256;
  }
  // Returns whether this is one of them.
  __device__ __forceinline__ bool finish_rows() const {
    if (static_cast<int>(blockIdx.x) >= blocks(M)) return false;
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row < M) n.rows[row] = finish_row(n, M, row);
    return true;
  }
  __device__ __forceinline__ half2* rows() const {
    return reinterpret_cast<half2*>(smem + kRowsAt);
  }
  __device__ __forceinline__ void fetch(int row0) const {
    const int t = threadIdx.x;
    async_copy4_if(t < kRows && row0 + t < M, rows() + t, n.rows + row0 + t);
  }
  // Behind the products, for the warp's kWarpRows rows from row0 on: a warp
  // does not wait for a row that was not there yet, but finishes it for itself.
  template <int kWarpRows>
  __device__ __forceinline__ void check(int row0) const {
    const int lane = threadIdx.x & 31;
    half2* const own = rows() + row0 % kRows + lane;
    bool missing = false;
#pragma unroll
    for (int i = 0; i < kWarpRows; i += 32) {
      missing |= lane < kWarpRows && is_zero(own[i]);
    }
    if (!__any_sync(0xffffffffu, missing)) return;
#pragma unroll 1
    for (int i = lane; i < kWarpRows; i += 32) {
      rows()[row0 % kRows + i] = finish_row(n, M, row0 + i);
    }
    __syncwarp();
  }
  // For the warp's row of a tile and that 8 below it.
  __device__ __forceinline__ void get(int row, float2 (&v)[2]) const {
    const half2* const from = rows() + row;
    v[0] = __half22float2(from[0]);
    v[1] = __half22float2(from[8]);
  }
  // The output of the layer from the sum of products. shift: W mu.
  __device__ static __forceinline__ float output(float sum, float factor,
                                                 float shift, float bias,
                                                 const float2& row) {
    return __fmaf_rn(sum * factor, row.x, __fmaf_rn(row.y, shift, bias));
  }
};

// The heads = x @ w^T + bias, in INT8 as the attention takes them.
__global__ __launch_bounds__(256, 1) void fp4_heads_kernel(
    const Operand a, const Operand b, const float* __restrict__ factor,
    const half* __restrict__ bias, int M, int N, int K, const Bt6Heads out,
    const Fp4RowNorm norm) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31;
  const RowNorm<256> rest{norm, M, smem};
  if (rest.finish_rows()) return;
  Tiles<256, 128, 4> tiles(a, b, M, N, K, smem, rest.blocks(M));
  auto& columns = *reinterpret_cast<Columns<128, 0>*>(smem + kColumnsAt);
  for (int j = 0; j < tiles.tiles; ++j) {
    int row0, col0;
    tiles.tile(j, row0, col0);
    Sum<4> sum = {};
    tiles.multiply(sum, [&] {
      rest.fetch(row0);
      columns.fetch(factor + col0, bias + col0, norm.shift + col0, nullptr);
    });
    tiles.part(j, row0, col0);
    if (row0 >= M) continue;
    rest.check<64>(row0);
    float2 rows[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      rest.get(row0 % 256 + m * 16 + lane / 4, rows[m]);
    }
    uint8_t* st = smem + threadIdx.x / 32 * kBt6HeadBytes;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      Part v;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int col = col0 % 128 + h * kDepth + n * 8 + lane % 4 * 2;
        const float2 sw = columns.factors(col);
        const float2 bw = columns.two(columns.bias + col);
        const float2 mw = columns.two(columns.other + col);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            v[m][n][e] =
                rest.output(sum[m][h * 4 + n][e], e % 2 == 0 ? sw.x : sw.y,
                            e % 2 == 0 ? mw.x : mw.y, e % 2 == 0 ? bw.x : bw.y,
                            rows[m][e / 2]);
          }
        }
      }
      store_head(v, row0, col0 + h * kDepth, st, out);
      __syncwarp();
    }
  }
}

// Packs eight neighbouring channels of a row of the residual stream (Fp4Pack),
// half of a block of which lane ^ 1 has the other half. mu: of these channels.
// Returns the sums over them of z and z^2.
__device__ __forceinline__ half2 pack_half_block(const half2 (&r)[4],
                                                 const half2 (&mu)[4],
                                                 const Fp4RowOffsets row,
                                                 half2 unit, uint8_t* codes,
                                                 uint8_t* scale) {
  half2 z[4], y[4], squares, top;
  const half2 mean = {row.mean, row.mean}, sd = {row.sd, row.sd};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    z[k] = __hfma2(r[k], unit, mean);
    squares = k == 0 ? __hmul2(z[k], z[k]) : __hfma2(z[k], z[k], squares);
    y[k] = __hfma2(mu[k], sd, z[k]);
    top = k == 0 ? __habs2(y[k]) : __hmax2(top, __habs2(y[k]));
  }
  const float2 tops = __half22float2(top);
  float largest = fmaxf(tops.x, tops.y);
  largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
  const float s = round_scale(largest * (1.0f / 6.0f));
  const half2 inv = __float2half2_rn(fast_rcp(s));
#pragma unroll
  for (int k = 0; k < 4; ++k) y[k] = __hmul2(y[k], inv);
  const uint32_t word = code_word(y);
  copyAs<uint32_t>(codes, &word);
  if (threadIdx.x % 2 == 0) *scale = static_cast<uint8_t>(scale_pair(s, s));
  // The two halves of both sums.
  const half2 sum = __hadd2(__hadd2(z[0], z[1]), __hadd2(z[2], z[3]));
  const uint32_t a = *reinterpret_cast<const uint32_t*>(&sum);
  const uint32_t b = *reinterpret_cast<const uint32_t*>(&squares);
  const uint32_t low = __byte_perm(a, b, 0x5410);
  const uint32_t high = __byte_perm(a, b, 0x7632);
  return __hadd2(*reinterpret_cast<const half2*>(&low),
                 *reinterpret_cast<const half2*>(&high));
}
__device__ __forceinline__ half2 shuffle_xor(half2 x, int d) {
  const uint32_t y =
      __shfl_xor_sync(0xffffffffu, *reinterpret_cast<const uint32_t*>(&x), d);
  return *reinterpret_cast<const half2*>(&y);
}

// r += x @ w^T + bias in FP16, for the 1024 channels of r. The scales are
// inside the products: so this can have the large tile, which INT8 with a scale
// for each row and 128 channels cannot. A warp's values go through 2 KB of
// shared memory, 16 rows at a time. kPack: and packs r for the next product.
template <int kM, bool kPack>
__global__ __launch_bounds__(256, 1) void fp4_residual_kernel(
    const Operand a, const Operand b, const float* __restrict__ factor,
    const half* __restrict__ bias, int M, int N, int K, half* residual,
    const Fp4Pack pack) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int C = 1024;
  constexpr int kRows = kM * 64;
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  Tiles<kRows, 128, kM> tiles(a, b, M, C, K, smem);
  auto& columns = *reinterpret_cast<Columns<128, 0>*>(smem + kColumnsAt);
  for (int j = 0; j < tiles.tiles; ++j) {
    int row0, col0;
    tiles.tile(j, row0, col0);
    Sum<kM> sum = {};
    tiles.multiply(sum, [&] {
      columns.fetch(factor + col0, bias + col0,
                    kPack ? pack.mu + col0 : nullptr, nullptr);
      if constexpr (kPack) {
        const int row = row0 + threadIdx.x;
        const bool yes = threadIdx.x < kRows && row < M;
        async_copy4_if(yes, smem + kRowsAt + threadIdx.x * 4,
                       pack.offsets + row);
        if (yes && col0 == 0) pack.rows[row] = __float2half2_rn(0.0f);
      }
    });
    tiles.part(j, row0, col0);
    const bool yes = row0 < M;
    half2 total[kM];
    if (yes) {
      // A lane takes the vectors of eight channels lane + 32 i of 16 rows: the
      // rows lane / 8 + 4 i, the channels from lane % 8 * 8.
      const int col = col0 + lane % 8 * 8;
      half* const own =
          residual + static_cast<size_t>(row0 + lane / 8) * C + col;
      half2 r[kM][4][4];
      const auto load = [&](int m) {
        if (m >= kM) return;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          copyAs<uint4>(r[m][i], own + (m * 16 + i * 4) * C);
        }
      };
      // Ahead of their use, so that no warp waits for them more than once.
      load(0);
      load(1);
      uint8_t* const st = smem + warp * 2048;
      float2 sw[8], bw[8];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int at = col0 % 128 + n * 8 + lane % 4 * 2;
        sw[n] = columns.factors(at);
        bw[n] = columns.two(columns.bias + at);
      }
      half2 mu[4];
      uint8_t *codes = nullptr, *scales = nullptr;
      const Fp4RowOffsets* offsets = nullptr;
      half2 unit;
      if constexpr (kPack) {
        unit = __float2half2_rn(pack.unit);
        copyAs<uint4>(mu, columns.other + col % 128);
        codes = pack.out.codes + Fp4CodePlace(M, row0 + lane / 8, col);
        scales = pack.out.scales + scale_place(M, row0 + lane / 8, col / 16);
        offsets = reinterpret_cast<const Fp4RowOffsets*>(smem + kRowsAt) +
                  row0 % kRows + lane / 8;
      }
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        load(m + 2);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
          for (int e = 0; e < 4; e += 2) {
            const uint32_t two =
                pack_h2(__fmaf_rn(sum[m][n][e], sw[n].x, bw[n].x),
                        __fmaf_rn(sum[m][n][e + 1], sw[n].y, bw[n].y));
            put_word(st, lane / 4, e, n, lane % 4, two);
          }
        }
        __syncwarp();
        half2 part[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          uint32_t add[4];
          take_vector(st, i, add);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            r[m][i][k] = __hadd2_rn(r[m][i][k],
                                    *reinterpret_cast<const half2*>(&add[k]));
          }
          const int row = m * 16 + i * 4;
          copyAs<uint4>(own + row * C, r[m][i]);
          if constexpr (kPack) {
            // Scales: see Fp4ScalePlaceA().
            part[i] = pack_half_block(r[m][i], mu, offsets[row], unit,
                                      codes + row * kRowBytes,
                                      scales + Fp4ScalePlaceA(row, 0));
          }
        }
        __syncwarp();
        if constexpr (kPack) {
          // Over the warp's 64 channels, for row lane / 2.
          half2* const to = reinterpret_cast<half2*>(st);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            to[(lane / 8 + i * 4) * 8 + lane % 8] = part[i];
          }
          __syncwarp();
          half2 x[4];
          copyAs<uint4>(x, to + lane * 4);
          const half2 s = __hadd2(__hadd2(x[0], x[1]), __hadd2(x[2], x[3]));
          total[m] = __hadd2(s, shuffle_xor(s, 1));
          __syncwarp();
        }
      }
    }
    if constexpr (kPack) {
      // The tile's other 64 channels of these rows are the next warp's.
      __syncthreads();
      half2* const other = reinterpret_cast<half2*>(smem + kRowsAt) +
                           warp / 2 * (kM * 16) + lane / 2;
      if (yes && warp % 2 == 1 && lane % 2 == 0) {
#pragma unroll
        for (int m = 0; m < kM; ++m) other[m * 16] = total[m];
      }
      __syncthreads();
      if (yes && warp % 2 == 0 && lane % 2 == 0) {
        half2* const to =
            pack.parts + static_cast<size_t>(col0 / 128) * M + row0 + lane / 2;
#pragma unroll
        for (int m = 0; m < kM; ++m) {
          to[m * 16] = __hadd2(total[m], other[m * 16]);
        }
      }
    }
  }
}

// See Bt6Pack().
__global__ void fp4_pack_kernel(int rows, int M, const half* r,
                                const Fp4Pack pack, float eps) {
  constexpr int C = 1024;
  constexpr int V = C / 32 / 8;
  const int lane = threadIdx.x & 31;
  half2 mu[V][4];
#pragma unroll
  for (int j = 0; j < V; ++j) {
    copyAs<uint4>(mu[j], pack.mu + (j * 32 + lane) * 8);
  }
  const int step = gridDim.x * blockDim.x / 32;
#pragma unroll 1
  for (int n = (blockIdx.x * blockDim.x + threadIdx.x) / 32; n < rows;
       n += step) {
    const LaneRow<V> in(r + static_cast<size_t>(n) * C);
    float sum = 0.0f, squares = 0.0f;
#pragma unroll
    for (int i = 0; i < V * 8; ++i) sum += in[i];
    const float mean = warpReduce(sum) * (1.0f / C);
#pragma unroll
    for (int i = 0; i < V * 8; ++i) {
      squares = __fmaf_rn(in[i] - mean, in[i] - mean, squares);
    }
    const Fp4RowOffsets row = row_offsets(
        mean, sqrtf(warpReduce(squares) * (1.0f / C) + eps), pack.unit);
    if (lane == 0) pack.offsets[n] = row;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      const int at = j * 32 + lane;  // of the vector of eight channels
      half2 s = pack_half_block(reinterpret_cast<const half2(&)[4]>(in.raw[j]),
                                mu[j], row, __float2half2_rn(pack.unit),
                                pack.out.codes + Fp4CodePlace(M, n, at * 8),
                                pack.out.scales + scale_place(M, n, at / 2));
#pragma unroll
      for (int d = 1; d < 16; d *= 2) s = __hadd2(s, shuffle_xor(s, d));
      if (lane % 16 == 0) {
        pack.parts[static_cast<size_t>(at / 16) * M + n] = s;
      }
    }
    if (lane == 0) pack.rows[n] = __float2half2_rn(0.0f);
  }
}

// The output of a gated layer, a warp's kM * 16 rows and 32 columns v, as
// NVFP4. st: 1 KB of shared memory.
template <int kM>
__device__ __forceinline__ void store_gated_fp4(const float (&v)[kM][4][4],
                                                int row0, int col0, uint8_t* st,
                                                uint8_t* codes, uint8_t* scales,
                                                int M) {
  const int lane = threadIdx.x & 31, r = lane / 4, q = lane % 4;
  scales += scale_place(M, row0 / 64 * 64, col0 / 16);
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      const int row = m * 16 + r + e * 4;
      float top[2];
#pragma unroll
      for (int t = 0; t < 2; ++t) {  // blocks of 16: n = 2 t and 2 t + 1
        const float(&x)[4] = v[m][2 * t];
        const float(&y)[4] = v[m][2 * t + 1];
        top[t] = fmaxf(fmaxf(fabsf(x[e]), fabsf(x[e + 1])),
                       fmaxf(fabsf(y[e]), fabsf(y[e + 1])));
        top[t] = scale_of_quad(top[t]);
      }
      const uint32_t two = scale_pair(top[0], top[1]);
      if (q == 0) {
        *reinterpret_cast<uint16_t*>(scales +
                                     Fp4ScalePlaceA(row0 % 64 + row, 0)) =
            static_cast<uint16_t>(two);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float inv = fast_rcp(scale_value(two >> n / 2 * 8 & 255u));
        st[row * 16 + n * 4 + q] = static_cast<uint8_t>(
            code_pair(v[m][n][e] * inv, v[m][n][e + 1] * inv));
      }
    }
  }
  __syncwarp();
  if (kM == 1 && lane >= 16) return;
#pragma unroll
  for (int row = lane; row < kM * 16; row += 32) {
    copyAs<uint4>(codes + Fp4CodePlace(M, row0 + row, col0), st + row * 16);
  }
}

// out = (x @ w^T + bias) * sigmoid(x @ g^T) - mu in NVFP4. A tile has 128 rows
// and 256 columns, or is smaller: 32 of w, the same 32 of g, ...
template <int kM>
__global__ __launch_bounds__(256, 1) void fp4_gated_kernel(
    const Operand a, const Operand b, const float* __restrict__ factor,
    const half* __restrict__ bias, int M, int N, int K,
    const half* __restrict__ mu, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, const Fp4RowNorm norm) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31;
  constexpr int kRows = kM == 1 ? 64 : 128;
  const RowNorm<kRows> rest{norm, M, smem};
  if (rest.finish_rows()) return;
  constexpr int kCols = kM == 4 ? 256 : 128;
  Tiles<kRows, kCols, kM> tiles(a, b, M, N, K, smem, rest.blocks(M));
  // Here a warp needs 1 KB.
  auto& columns = *reinterpret_cast<Columns<kCols, kCols / 2>*>(smem + 8192);
  static_assert(sizeof(columns) <= kRowsAt - 8192);
  for (int j = 0; j < tiles.tiles; ++j) {
    int row0, b_col0;
    tiles.tile(j, row0, b_col0);
    Sum<kM> sum = {};
    tiles.multiply(sum, [&] {
      rest.fetch(row0);
      columns.fetch(factor + b_col0, bias + b_col0, norm.shift + b_col0,
                    mu + b_col0 / 2);
    });
    tiles.part(j, row0, b_col0);
    rest.template check<kM * 16>(row0);
    const int col0 = b_col0 / 2;
    float2 rows[kM][2];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      rest.get(row0 % kRows + m * 16 + lane / 4, rows[m]);
    }
    // The layer's factors, biases and shifts are half of what they are:
    // sigmoid(y) = (1 + tanh(y / 2)) / 2.
    float v[kM][4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int at = n * 8 + lane % 4 * 2;
      const int col = b_col0 % kCols + at;
      const float2 sw = columns.factors(col), sg = columns.factors(col + 32);
      const float2 bw = columns.two(columns.bias + col);
      const float2 bg = columns.two(columns.bias + col + 32);
      const float2 c = columns.two(columns.mu + col0 % (kCols / 2) + at);
      const float2 mw = columns.two(columns.other + col);
      const float2 mg = columns.two(columns.other + col + 32);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x = rest.output(sum[m][n][e], e % 2 == 0 ? sw.x : sw.y,
                                      e % 2 == 0 ? mw.x : mw.y,
                                      e % 2 == 0 ? bw.x : bw.y, rows[m][e / 2]);
          const float y =
              rest.output(sum[m][n + 4][e], e % 2 == 0 ? sg.x : sg.y,
                          e % 2 == 0 ? mg.x : mg.y, e % 2 == 0 ? bg.x : bg.y,
                          rows[m][e / 2]);
          v[m][n][e] = __fmaf_rn(x, fast_tanh(y), x - (e % 2 == 0 ? c.x : c.y));
        }
      }
    }
    store_gated_fp4(v, row0, col0, smem + threadIdx.x / 32 * 1024, codes,
                    scales, M);
    __syncwarp();
  }
}

template <class... Params, class... Args>
void Launch(void (*kernel)(Params...), const Int8Device& device, int first,
            int tiles, const Fp4Tensor& a, const Fp4Dense& layer, int rows,
            cudaStream_t stream, Args... args) {
  ReportCUDAErrors(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  // first: blocks in front of those with tiles.
  kernel<<<first + DivUp(tiles, DivUp(tiles, device.sms)), 256, kSmem,
           stream>>>(Operand{a.codes, a.scales},
                     Operand{layer.codes.get(), layer.scales.get()},
                     layer.factor.get(), layer.bias.get(), PadRows(rows),
                     layer.n, layer.k, args...);
  ReportCUDAErrors(cudaGetLastError());
}

// In how many pieces a kernel's tiles are cut, 1, 2 or 4, so that it still has
// at most as many as `share` of the SMs.
int Pieces(const Int8Device& device, int tiles, float share) {
  const float sms = device.sms * share;
  return tiles * 4 <= sms ? 4 : tiles * 2 <= sms ? 2 : 1;
}

}  // namespace fp4

using namespace fp4;

void Bt6Pack(const Int8Device& device, int rows, const half* r,
             const Fp4Pack& pack, float eps, cudaStream_t stream) {
  const int blocks = DivUp(rows, kLayerNormRows);
  fp4_pack_kernel<<<DivUp(blocks, DivUp(blocks, device.sms)),
                    kLayerNormRows * 32, 0, stream>>>(rows, PadRows(rows), r,
                                                      pack, eps);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6GemmHeads(const Int8Device& device, const Fp4Tensor& a,
                  const Fp4Dense& layer, const Fp4RowNorm& norm,
                  const Bt6Heads& out, int rows, cudaStream_t stream) {
  Launch(fp4_heads_kernel, device, DivUp(rows, 256),
         DivUp(rows, 256) * (layer.n / 128), a, layer, rows, stream, out, norm);
}

void Bt6Attention(int N, const Bt6Heads& heads, const Bt6PairList& pairs,
                  const Bt6Edge& edge, const Bt6AttentionWeights& w,
                  const Fp4Dense& next, const Fp4Tensor& out, half* logits,
                  cudaStream_t stream) {
  const auto kernel = logits != nullptr ? bt6_attention_kernel<true, true>
                                        : bt6_attention_kernel<false, true>;
  const int bytes = sizeof(Bt6Smem);
  ReportCUDAErrors(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  kernel<<<N * (32 / kBt6Heads), kBt6Warps * 32, bytes, stream>>>(
      heads, pairs, edge.codes, edge.scale, w, next.mu.get(),
      PadRows(N * kTokens), reinterpret_cast<int8_t*>(out.codes),
      reinterpret_cast<float*>(out.scales), logits);
  ReportCUDAErrors(cudaGetLastError());
}

void Bt6GemmResidual(const Int8Device& device, const Fp4Tensor& a,
                     const Fp4Dense& layer, half* r, const Fp4Pack* pack,
                     int rows, float share, cudaStream_t stream) {
  const int pieces = Pieces(device, DivUp(rows, 256) * (layer.n / 128), share);
  const auto kernel = pack          ? pieces == 4   ? fp4_residual_kernel<1, true>
                                      : pieces == 2 ? fp4_residual_kernel<2, true>
                                                    : fp4_residual_kernel<4, true>
                               : pieces == 4 ? fp4_residual_kernel<1, false>
                      : pieces == 2 ? fp4_residual_kernel<2, false>
                                    : fp4_residual_kernel<4, false>;
  Launch(kernel, device, 0, DivUp(rows, 256 / pieces) * (layer.n / 128), a,
         layer, rows, stream, r, pack ? *pack : Fp4Pack{});
}

void Bt6GemmGated(const Int8Device& device, const Fp4Tensor& a,
                  const Fp4Dense& layer, const Fp4RowNorm& norm,
                  const Fp4Dense& next, const Fp4Tensor& out, int rows,
                  float share, cudaStream_t stream) {
  const int pieces =
      Pieces(device, PadRows(rows) / 128 * (layer.n / 256), share);
  const auto kernel = pieces == 4   ? fp4_gated_kernel<1>
                      : pieces == 2 ? fp4_gated_kernel<2>
                                    : fp4_gated_kernel<4>;
  Launch(kernel, device, DivUp(rows, 256),
         PadRows(rows) / (pieces == 4 ? 64 : 128) *
             (layer.n / (pieces > 1 ? 128 : 256)),
         a, layer, rows, stream, next.mu.get(), out.codes, out.scales, norm);
}

}  // namespace NS_BACKEND
}  // namespace lczero
