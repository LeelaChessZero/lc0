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

// Enables loading of this file using the C++ pre-processor's #include (C++11
// standard raw string literal). Comment-out this line for syntax-highlighting
// when developing.
R"(

// Batched "dense layer" matrix multiplication with fused bias and activation:
//
//   Y[m][r][o] = act(sum_i X[m][r][i] * W[m][o][i] + bias[o])
//
// X is [batch][rows][x_stride >= in_size] and Y is
// [batch][rows][y_stride >= out_size], both row-major.
//
// Each work item computes a tile of TB rows by TO * VW outputs. The weights
// are static, so the host packs them once in exactly the order the kernel
// reads them (see PackGemmWeights() in opencl_runtime.cc): for every tile of
// TO * VW outputs a contiguous [in_size][TO * VW] block, zero padded. The
// inner loop then streams one such block and TB rows of X, multiplying TO
// weight vectors with TB broadcast activations into TB * TO vector
// accumulators. There is nothing to transpose or reduce at the end, and the
// bias and activation are applied to whole vectors. TB, TO and VW are picked
// by the host for the device (see the tuner). Tiles that stick out of the
// matrix clamp their row indices for the loads and skip the stores.
#define TILE_WIDTH (TO * VW)

// The weights are by far the largest memory stream of the kernel. With
// LC0_FP16_WEIGHTS they are stored as IEEE half floats to halve it; they are
// widened as they are loaded and all the arithmetic stays in single
// precision. Only the core vload_half* functions are used for this, not the
// optional cl_khr_fp16 extension.
#ifdef LC0_FP16_WEIGHTS
typedef half weight_t;
#define WLOAD(p, i) VLOAD_HALF(p, i)
#else
typedef float weight_t;
#define WLOAD(p, i) VLOAD(p, i)
#endif

// The accumulators must be plain variables: private arrays tend to stay in
// memory (and their loops rolled) with several OpenCL compilers. FOR_T(M)
// expands M(t) for every row t of the tile and FOR_U(M, t) expands M(t, u)
// for every output vector u.
#if TB == 1
#define FOR_T(M) M(0)
#elif TB == 2
#define FOR_T(M) M(0) M(1)
#elif TB == 4
#define FOR_T(M) M(0) M(1) M(2) M(3)
#elif TB == 8
#define FOR_T(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#else
#error "Unsupported TB"
#endif

#if TO == 1
#define FOR_U(M, t) M(t, 0)
#elif TO == 2
#define FOR_U(M, t) M(t, 0) M(t, 1)
#elif TO == 4
#define FOR_U(M, t) M(t, 0) M(t, 1) M(t, 2) M(t, 3)
#elif TO == 8
#define FOR_U(M, t) \
  M(t, 0) M(t, 1) M(t, 2) M(t, 3) M(t, 4) M(t, 5) M(t, 6) M(t, 7)
#else
#error "Unsupported TO"
#endif

// Adds the bias, applies the activation and stores one vector of outputs.
void store_outputs(vec_t v, __global real_t* yr, const int o,
                   const int out_size, __global const real_t* bias,
                   const int use_bias, const int act) {
  if (o >= out_size) return;
  // The host pads the bias to a multiple of the tile width.
  if (use_bias) v += VLOAD(bias, o);
  // The last vector of the row may only be partly inside the matrix.
  store_partial(activate_v(v, act), yr + o, out_size - o);
}

#define DECLARE_ACC(t, u) vec_t acc##t##_##u = (vec_t)(0.0f);
#define ACCUMULATE(t, u) acc##t##_##u = MAD(x, w##u, acc##t##_##u);
#define STORE_ACC(t, u)                                                  \
  store_outputs(acc##t##_##u, yr, o0 + u * VW, out_size, bias, use_bias, \
                act);
#define STORE_ROW(t)                                                \
  if (r0 + t < rows) {                                              \
    __global real_t* yr = ym + (size_t)(r0 + t) * (size_t)y_stride; \
    FOR_U(STORE_ACC, t)                                             \
  }

// On a GPU a work item stalls for every load until the data arrives, so a
// loop that loads, computes and loads again takes a long time per column no
// matter how little it computes. With KU > 1 the loop over the columns
// handles KU of them per iteration: their loads are issued together and the
// item only waits once. The host picks KU so that the weights of an
// iteration fit into the registers next to the accumulators. The variant
// that goes through local memory always handles four at a time.
#ifndef KU
#define KU 1
#endif
#define ACCUMULATE4(t, u)                                      \
  acc##t##_##u = MAD((vec_t)(x##t##v.s0), w0_##u, acc##t##_##u); \
  acc##t##_##u = MAD((vec_t)(x##t##v.s1), w1_##u, acc##t##_##u); \
  acc##t##_##u = MAD((vec_t)(x##t##v.s2), w2_##u, acc##t##_##u); \
  acc##t##_##u = MAD((vec_t)(x##t##v.s3), w3_##u, acc##t##_##u);
#define ACCUMULATE_ROW4(t) FOR_U(ACCUMULATE4, t)

#ifdef KB
// The variant for GPUs. Reading TB rows of X and a block of weights from
// global memory in every work item is what limits the kernel there, so the
// work items of a group share them: for every KB columns of the matrices the
// group first copies its rows of X and its blocks of weights to local
// memory, every item loading a part, and then each item accumulates its
// tile from the local copy. The tiles and the weights are the same as in
// the plain variant below. GROUP_R and GROUP_O are the largest group sizes
// in the two dimensions, rows and output tiles.
//
// The tile of a work item may be narrower than the tiles the weights are
// packed for, which are PACK_WIDTH outputs wide then: the group copies
// whole packed tiles and its items share them. A small batch leaves most
// of a GPU idle, and what a launch takes is the time of a single work
// item, so more items that each do less are faster there. The groups have
// to cover whole packed tiles (GEMM_FIXED_GROUP).
#ifndef PACK_WIDTH
#define PACK_WIDTH TILE_WIDTH
#endif
#ifdef LC0_FP16_WEIGHTS
#define WLOAD1(p, i) vload_half((i), (p))
#define WLOAD4(p, i) vload_half4(0, (p) + (i))
#else
#define WLOAD1(p, i) ((p)[(i)])
#define WLOAD4(p, i) vload4(0, (p) + (i))
#endif

__kernel void gemm(__global const real_t* restrict X,
                   __global const weight_t* restrict W,
                   __global const real_t* restrict bias,
                   __global real_t* restrict Y,
                   const int rows, const int in_size, const int out_size,
                   const int x_stride, const int y_stride,
                   const int act, const int use_bias) {
  __local float lx[KB * GROUP_R * TB];
  __local float lw[KB * GROUP_O * TILE_WIDTH];
  // The rows are the first dimension of the launch, or the second one with
  // GEMM_TILES_FIRST. A wave is 64 items that follow each other in the
  // first dimension: with the tiles there it holds few rows, and where a
  // batch does not fill its last group, whole waves are past the end of
  // the matrix and leave the sums out (see live below). With the rows
  // first every wave has rows of the whole group and none of them can.
#ifdef GEMM_TILES_FIRST
#define ROW_DIM 1
#define TILE_DIM 0
#else
#define ROW_DIM 0
#define TILE_DIM 1
#endif
  const int l0 = (int)get_local_id(ROW_DIM);
  const int l1 = (int)get_local_id(TILE_DIM);
#ifdef GEMM_FIXED_GROUP
  // The host launches full groups only. With the group sizes known here
  // the addresses in local memory are constants, and computing them is a
  // good part of the instructions of the inner loop otherwise.
  const int n0 = GROUP_R;
  const int n1 = GROUP_O;
#else
  const int n0 = (int)get_local_size(ROW_DIM);
  const int n1 = (int)get_local_size(TILE_DIM);
#endif
  const int group_r0 = ((int)get_global_id(ROW_DIM) - l0) * TB;
  const int group_tile0 = (int)get_global_id(TILE_DIM) - l1;
  const int r0 = group_r0 + l0 * TB;
  const int o0 = (group_tile0 + l1) * TILE_WIDTH;
  // Items past the end of the matrix take part in the copies only.
  const bool live = r0 < rows && o0 < out_size;
  const size_t m = get_global_id(2);
  // In packed tiles: their number, the first one of the group and how many
  // the group covers.
  const int tiles = (out_size + PACK_WIDTH - 1) / PACK_WIDTH;
  const int group_pack0 = group_tile0 * TILE_WIDTH / PACK_WIDTH;
  const uint np = (uint)(n1 * TILE_WIDTH / PACK_WIDTH);
  __global const weight_t* wm = W + m * tiles * (size_t)in_size * PACK_WIDTH;
  __global const real_t* xm = X + m * (size_t)rows * (size_t)x_stride;
  __global real_t* ym = Y + m * (size_t)rows * (size_t)y_stride;
  // Every item of the group loads each items-th element of the two blocks.
  // Counted the way the launch lays the items out, the 64 of a wave load
  // what lies next to each other in memory; with GEMM_SPREAD they are
  // counted across that, and a wave loads short pieces that lie a group
  // dimension apart. Which of the two is faster depends on the tile, the
  // tuner times both.
#if defined(GEMM_TILES_FIRST) != defined(GEMM_SPREAD)
  const uint item = (uint)(l0 * n1 + l1);
#else
  const uint item = (uint)(l1 * n0 + l0);
#endif
  const uint items = (uint)(n0 * n1);
  const uint group_rows = (uint)(n0 * TB);
  const uint x_count = group_rows * KB;
  const uint w_count = (uint)n1 * TILE_WIDTH * KB;

#define DECLARE_ROW(t) FOR_U(DECLARE_ACC, t)
  FOR_T(DECLARE_ROW)

#define LOAD_WEIGHTS(t, u) const vec_t w##u = VLOAD(lwk, u * VW);
#define ACCUMULATE_ROW(t)             \
  {                                   \
    const vec_t x = (vec_t)(lxk[t]);  \
    FOR_U(ACCUMULATE, t)              \
  }
  // No work item may leave before the last barrier, the tiles that stick
  // out of the matrix only skip their stores.
  for (int k0 = 0; k0 < in_size; k0 += KB) {
#if KU > 1 && PACK_WIDTH % 4 == 0
    // Four consecutive elements per load, see KU. X as [KB][rows of the
    // group], consecutive items read along a row.
    for (uint c = item; c < x_count / 4; c += items) {
      const uint r = c * 4 / KB;
      const uint kk = c * 4 % KB;
      const int k = k0 + (int)kk;
      const int row = min(group_r0 + (int)r, rows - 1);
      __global const real_t* xr = xm + (size_t)row * (size_t)x_stride;
      float4 v = (float4)(0.0f);
      if (k + 4 <= in_size) {
        v = LOAD4(xr, k);
      } else {
        if (k < in_size) v.s0 = LOAD1(xr, k);
        if (k + 1 < in_size) v.s1 = LOAD1(xr, k + 1);
        if (k + 2 < in_size) v.s2 = LOAD1(xr, k + 2);
      }
      lx[kk * group_rows + r] = v.s0;
      lx[(kk + 1) * group_rows + r] = v.s1;
      lx[(kk + 2) * group_rows + r] = v.s2;
      lx[(kk + 3) * group_rows + r] = v.s3;
    }
    // The weights as [KB][packed tiles of the group][PACK_WIDTH], four
    // loads per iteration. What lies outside of the matrix is loaded from
    // inside of it and replaced by zeros: a branch would split the loads.
#define LOAD_W_CHUNK(v, c)                                               \
  const uint v##_rest = (c) * 4 % (KB * PACK_WIDTH);                     \
  const uint v##_t = (c) * 4 / (KB * PACK_WIDTH);                        \
  const int v##_tile = group_pack0 + (int)v##_t;                         \
  const int v##_k = k0 + (int)(v##_rest / PACK_WIDTH);                   \
  const float4 v##_raw =                                                 \
      WLOAD4(wm + ((size_t)min(v##_tile, tiles - 1) * in_size +          \
                   min(v##_k, in_size - 1)) *                            \
                      PACK_WIDTH,                                        \
             v##_rest % PACK_WIDTH);                                     \
  const float4 v =                                                       \
      v##_tile < tiles && v##_k < in_size ? v##_raw : (float4)(0.0f);
#define STORE_W_CHUNK(v)                                              \
  vstore4(v, 0,                                                       \
          lw + (v##_rest / PACK_WIDTH * np + v##_t) * PACK_WIDTH +    \
              v##_rest % PACK_WIDTH);
    uint c = item;
    for (; c + 3 * items < w_count / 4; c += 4 * items) {
      LOAD_W_CHUNK(wa, c)
      LOAD_W_CHUNK(wb, c + items)
      LOAD_W_CHUNK(wc, c + 2 * items)
      LOAD_W_CHUNK(wd, c + 3 * items)
      STORE_W_CHUNK(wa)
      STORE_W_CHUNK(wb)
      STORE_W_CHUNK(wc)
      STORE_W_CHUNK(wd)
    }
    for (; c < w_count / 4; c += items) {
      LOAD_W_CHUNK(wa, c)
      STORE_W_CHUNK(wa)
    }
#else
    // X as [KB][rows of the group], consecutive items read along a row.
    for (uint e = item; e < x_count; e += items) {
      const uint r = e / KB;
      const uint kk = e % KB;
      const int row = min(group_r0 + (int)r, rows - 1);
      float v = 0.0f;
      if (k0 + (int)kk < in_size) {
        v = LOAD1(xm + (size_t)row * (size_t)x_stride, k0 + kk);
      }
      lx[kk * group_rows + r] = v;
    }
    // The weights as [KB][packed tiles of the group][PACK_WIDTH].
    for (uint e = item; e < w_count; e += items) {
      const uint t = e / (KB * PACK_WIDTH);
      const uint rest = e % (KB * PACK_WIDTH);
      const uint kk = rest / PACK_WIDTH;
      const int tile = group_pack0 + (int)t;
      float v = 0.0f;
      if (tile < tiles && k0 + (int)kk < in_size) {
        v = WLOAD1(wm + ((size_t)tile * in_size + k0) * PACK_WIDTH, rest);
      }
      lw[(kk * np + t) * PACK_WIDTH + rest % PACK_WIDTH] = v;
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    if (live) {
#if KU > 1
#define LOAD_WEIGHTS4(t, u)                                      \
  const vec_t w0_##u = VLOAD(lwk, u * VW);                       \
  const vec_t w1_##u = VLOAD(lwk + n1 * TILE_WIDTH, u * VW);     \
  const vec_t w2_##u = VLOAD(lwk + 2 * n1 * TILE_WIDTH, u * VW); \
  const vec_t w3_##u = VLOAD(lwk + 3 * n1 * TILE_WIDTH, u * VW);
#define LOAD_ROW4(t)                                              \
  const float4 x##t##v =                                          \
      (float4)(lxk[t], lxk[group_rows + t], lxk[2 * group_rows + t], \
               lxk[3 * group_rows + t]);
    for (uint kk = 0; kk < KB; kk += 4) {
      __local const float* lwk = lw + (kk * n1 + l1) * TILE_WIDTH;
      __local const float* lxk = lx + kk * group_rows + l0 * TB;
      FOR_U(LOAD_WEIGHTS4, 0)
      FOR_T(LOAD_ROW4)
      FOR_T(ACCUMULATE_ROW4)
    }
#else
    for (uint kk = 0; kk < KB; kk++) {
      __local const float* lwk = lw + (kk * n1 + l1) * TILE_WIDTH;
      __local const float* lxk = lx + kk * group_rows + l0 * TB;
      FOR_U(LOAD_WEIGHTS, 0)
      FOR_T(ACCUMULATE_ROW)
    }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  FOR_T(STORE_ROW)
}

#else  // KB

// The source is split in two string literals here, MSVC limits one to 16 KB.
)"
R"(

__kernel void gemm(__global const real_t* restrict X,
                   __global const weight_t* restrict W,
                   __global const real_t* restrict bias,
                   __global real_t* restrict Y,
                   const int rows, const int in_size, const int out_size,
                   const int x_stride, const int y_stride,
                   const int act, const int use_bias) {
  // The row tile is the first (fastest) NDRange dimension: implementations
  // that run the work items of a group in order (CPUs) then go through
  // several row tiles with the same block of weights, which stays cached.
  const int r0 = (int)get_global_id(0) * TB;
  const int tile = (int)get_global_id(1);
  const int o0 = tile * TILE_WIDTH;
  if (o0 >= out_size || r0 >= rows) return;
  const size_t m = get_global_id(2);
  const int tiles = (out_size + TILE_WIDTH - 1) / TILE_WIDTH;
  __global const weight_t* w =
      W + (m * tiles + tile) * (size_t)in_size * TILE_WIDTH;
  __global const real_t* xm = X + m * (size_t)rows * (size_t)x_stride;
  __global real_t* ym = Y + m * (size_t)rows * (size_t)y_stride;

#define DECLARE_ROW(t)                                                   \
  __global const real_t* x##t =                                          \
      xm + (size_t)min(r0 + t, rows - 1) * (size_t)x_stride;             \
  FOR_U(DECLARE_ACC, t)
  FOR_T(DECLARE_ROW)

#define LOAD_WEIGHTS(t, u) const vec_t w##u = WLOAD(w, u * VW);
#define ACCUMULATE_ROW(t)                  \
  {                                        \
    const vec_t x = (vec_t)(LOAD1(x##t, i)); \
    FOR_U(ACCUMULATE, t)                   \
  }
  int i = 0;
#if KU > 1
// FOR_K(M, t, u) expands M(t, u, k, c) for the KU columns of an iteration; c
// is the name of component k of a vector.
#if KU == 2
typedef float2 columns_t;
#define LOAD_COLUMNS(p, i) vload2(0, (p) + (i))
#define FOR_K(M, t, u) M(t, u, 0, 0) M(t, u, 1, 1)
#elif KU == 4
typedef float4 columns_t;
#define LOAD_COLUMNS(p, i) vload4(0, (p) + (i))
#define FOR_K(M, t, u) M(t, u, 0, 0) M(t, u, 1, 1) M(t, u, 2, 2) M(t, u, 3, 3)
#elif KU == 8
typedef float8 columns_t;
#define LOAD_COLUMNS(p, i) vload8(0, (p) + (i))
#define FOR_K(M, t, u)                                        \
  M(t, u, 0, 0) M(t, u, 1, 1) M(t, u, 2, 2) M(t, u, 3, 3) \
  M(t, u, 4, 4) M(t, u, 5, 5) M(t, u, 6, 6) M(t, u, 7, 7)
#elif KU == 16
typedef float16 columns_t;
#define LOAD_COLUMNS(p, i) vload16(0, (p) + (i))
#define FOR_K(M, t, u)                                            \
  M(t, u, 0, 0) M(t, u, 1, 1) M(t, u, 2, 2) M(t, u, 3, 3)     \
  M(t, u, 4, 4) M(t, u, 5, 5) M(t, u, 6, 6) M(t, u, 7, 7)     \
  M(t, u, 8, 8) M(t, u, 9, 9) M(t, u, 10, a) M(t, u, 11, b)   \
  M(t, u, 12, c) M(t, u, 13, d) M(t, u, 14, e) M(t, u, 15, f)
#else
#error "Unsupported KU"
#endif
#define LOAD_WEIGHT_K(t, u, k, c) \
  const vec_t w##k##_##u = WLOAD(w + k * TILE_WIDTH, u * VW);
#define LOAD_WEIGHTS_K(t, u) FOR_K(LOAD_WEIGHT_K, t, u)
#define LOAD_ROW_K(t) const columns_t x##t##v = LOAD_COLUMNS(x##t, i);
#define ACCUMULATE_K1(t, u, k, c) \
  acc##t##_##u = MAD((vec_t)(x##t##v.s##c), w##k##_##u, acc##t##_##u);
#define ACCUMULATE_K(t, u) FOR_K(ACCUMULATE_K1, t, u)
#define ACCUMULATE_ROW_K(t) FOR_U(ACCUMULATE_K, t)
  for (; i + KU <= in_size; i += KU) {
    FOR_U(LOAD_WEIGHTS_K, 0)
    FOR_T(LOAD_ROW_K)
    w += KU * TILE_WIDTH;
    FOR_T(ACCUMULATE_ROW_K)
  }
#endif
  for (; i < in_size; i++) {
    FOR_U(LOAD_WEIGHTS, 0)
    w += TILE_WIDTH;
    FOR_T(ACCUMULATE_ROW)
  }

  FOR_T(STORE_ROW)
}

#endif  // KB

// End of the C++11 raw string literal.
)"
