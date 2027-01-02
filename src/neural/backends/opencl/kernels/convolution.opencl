/*
  The Winograd transforms are originally from the Leela Zero project.
  Copyright (C) 2017 Gian-Carlo Pascutto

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

// All activation tensors are stored "channels last": [N][64 squares][C]. The
// kernels use the channel (or the innermost, unit-stride index) as the first
// NDRange dimension, so that neighbouring work items touch neighbouring
// memory.

// Unpacks the bit-packed input planes into out[N][64][out_c]. Channels beyond
// the 112 input planes are filled from the position encoding: either a static
// [64][enc_c] table, or the per-sample [N][64][enc_c] output of the embedding
// preprocess layer.
__kernel void expand_planes(__global const ulong* restrict masks,
                            __global const float* restrict values,
                            __global const real_t* restrict enc,
                            __global real_t* restrict out,
                            const int N, const int out_c, const int enc_c,
                            const int enc_per_sample) {
  const int c = (int)get_global_id(0);
  const int sq = (int)get_global_id(1);
  const int n = (int)get_global_id(2);
  if (c >= out_c || sq >= SQUARES || n >= N) return;
  float v;
  if (c < INPUT_PLANES) {
    const int plane = n * INPUT_PLANES + c;
    v = ((masks[plane] >> sq) & 1) ? values[plane] : 0.0f;
  } else {
    const size_t row = (enc_per_sample ? (size_t)n * SQUARES : 0) + sq;
    v = LOAD1(enc, row * enc_c + (c - INPUT_PLANES));
  }
  STORE1(v, out, ((size_t)n * SQUARES + sq) * out_c + c);
}

// The kernels below handle VW channels per work item, so that all the
// arithmetic is done on vectors. They use plain variables (generated with
// macros) rather than small arrays, which several OpenCL compilers leave in
// memory.

// Winograd F(2x2, 3x3) input transform. The 8x8 board is covered by 4x4
// overlapping 4x4 tiles; each tile is transformed into 16 values which are
// scattered to 16 separate matrices V[16][N * 16 tiles][C], ready for the
// batched gemm.
__kernel void in_transform(__global const real_t* restrict in,
                           __global real_t* restrict V,
                           const int N, const int C) {
  const int c0 = (int)get_global_id(0) * VW;
  const int tile = (int)get_global_id(1);
  const int n = (int)get_global_id(2);
  if (c0 >= C || tile >= 16 || n >= N) return;
  const int count = min(VW, C - c0);
  const int yin = 2 * (tile >> 2) - 1;
  const int xin = 2 * (tile & 3) - 1;
  __global const real_t* base = in + (size_t)n * SQUARES * C + c0;

  // The 4x4 input tile, zero outside of the board.
#define LOAD_IN(i, j)                                                      \
  const vec_t x##i##j =                                                    \
      (yin + i >= 0 && yin + i < 8 && xin + j >= 0 && xin + j < 8)         \
          ? load_partial(base + (size_t)((yin + i) * 8 + xin + j) * C,     \
                         count)                                            \
          : (vec_t)(0.0f);
#define LOAD_IN_ROW(i) LOAD_IN(i, 0) LOAD_IN(i, 1) LOAD_IN(i, 2) LOAD_IN(i, 3)
  LOAD_IN_ROW(0) LOAD_IN_ROW(1) LOAD_IN_ROW(2) LOAD_IN_ROW(3)

#define TRANSFORM_COLUMN(j)                \
  const vec_t t0##j = x0##j - x2##j;       \
  const vec_t t1##j = x1##j + x2##j;       \
  const vec_t t2##j = x2##j - x1##j;       \
  const vec_t t3##j = x1##j - x3##j;
  TRANSFORM_COLUMN(0) TRANSFORM_COLUMN(1) TRANSFORM_COLUMN(2)
  TRANSFORM_COLUMN(3)

  const size_t stride = (size_t)N * 16 * C;
  __global real_t* out = V + ((size_t)n * 16 + tile) * C + c0;
#define STORE_ROW(i)                                                  \
  store_partial(t##i##0 - t##i##2, out + (i * 4 + 0) * stride, count); \
  store_partial(t##i##1 + t##i##2, out + (i * 4 + 1) * stride, count); \
  store_partial(t##i##2 - t##i##1, out + (i * 4 + 2) * stride, count); \
  store_partial(t##i##1 - t##i##3, out + (i * 4 + 3) * stride, count);
  STORE_ROW(0) STORE_ROW(1) STORE_ROW(2) STORE_ROW(3)
}

// Winograd output transform of M[16][N * 16 tiles][K] fused with the bias
// add, the optional skip connection and the activation. The skip tensor may
// alias the output: every work item only reads the elements it overwrites.
__kernel void out_transform(__global const real_t* restrict M,
                            __global const real_t* restrict bias,
                            __global const real_t* skip,
                            __global real_t* Y,
                            const int N, const int K, const int act,
                            const int use_skip) {
  const int k0 = (int)get_global_id(0) * VW;
  const int tile = (int)get_global_id(1);
  const int n = (int)get_global_id(2);
  if (k0 >= K || tile >= 16 || n >= N) return;
  const int count = min(VW, K - k0);

  const size_t stride = (size_t)N * 16 * K;
  __global const real_t* in = M + ((size_t)n * 16 + tile) * K + k0;
#define LOAD_M(i) const vec_t m##i = load_partial(in + i * stride, count);
#define LOAD_M_ALL                                                         \
  LOAD_M(0) LOAD_M(1) LOAD_M(2) LOAD_M(3) LOAD_M(4) LOAD_M(5) LOAD_M(6)    \
  LOAD_M(7) LOAD_M(8) LOAD_M(9) LOAD_M(10) LOAD_M(11) LOAD_M(12)           \
  LOAD_M(13) LOAD_M(14) LOAD_M(15)
  LOAD_M_ALL

  // The 2x2 block of squares this tile produces.
#define OUT_TRANSFORM(b)                                                   \
  const vec_t o0 = m0 + m1 + m2 + m4 + m5 + m6 + m8 + m9 + m10 + b;        \
  const vec_t o1 = m1 - m2 - m3 + m5 - m6 - m7 + m9 - m10 - m11 + b;       \
  const vec_t o2 = m4 + m5 + m6 - m8 - m9 - m10 - m12 - m13 - m14 + b;     \
  const vec_t o3 = m5 - m6 - m7 - m9 + m10 + m11 - m13 + m14 + m15 + b;
  const vec_t b = load_partial(bias + k0, count);
  OUT_TRANSFORM(b)

  const size_t idx =
      ((size_t)n * SQUARES + 2 * (tile >> 2) * 8 + 2 * (tile & 3)) * K + k0;
#define STORE_OUT(o, square)                                    \
  {                                                             \
    const size_t at = idx + (size_t)(square) * K;               \
    vec_t v = o;                                                \
    if (use_skip) v += load_partial(skip + at, count);          \
    store_partial(activate_v(v, act), Y + at, count);           \
  }
  STORE_OUT(o0, 0) STORE_OUT(o1, 1) STORE_OUT(o2, 8) STORE_OUT(o3, 9)
}

// End of the first part of the source; compilers limit the length of a string
// literal.
)"
R"(

// For GPUs, where every kernel launch costs: the end of a 3x3 convolution
// and the start of the next one in a single launch.
//   y = act(out_transform(M) + bias)                              or
//   y = act(out_transform(M) + bias + skip)                       or
//   y = act(sigmoid(gamma) * (out_transform(M) + bias) + beta + skip),
// the last one with se[N][2 * K] from the se_excite kernel, and then
//   V = in_transform(y).
// A work group handles the 16 tiles of up to TAIL_VECTORS vectors of
// channels of a position. Its items leave their squares in local memory,
// from where the input transform picks the overlapping 4x4 tiles. The skip
// tensor may alias the output, as in out_transform.
#ifndef TAIL_VECTORS
#define TAIL_VECTORS 4
#endif
__kernel void conv_tail(__global const real_t* restrict M,
                        __global const real_t* restrict bias,
                        __global const real_t* restrict se,
                        __global const real_t* skip,
                        __global real_t* Y,
                        __global real_t* restrict V,
                        const int N, const int K, const int act,
                        const int use_skip, const int use_se,
                        const int store, const int transform) {
  // An array of floats read and written with vload and vstore, not one of
  // vec_t: those make no assumption about its alignment. PoCL built with
  // OpenMP (7.1, as packaged by Fedora) hands out local memory that is
  // aligned for scalars only, and an array of vectors there is a crash
  // (https://github.com/pocl/pocl/issues/2476).
  __local float board[TAIL_VECTORS * SQUARES * VW];
  const int tile = (int)get_global_id(0);
  const int k0 = (int)get_global_id(1) * VW;
  const int n = (int)get_global_id(2);
  // The items beyond the work still have to reach the barrier.
  const int live = k0 < K && n < N;
  const int count = min(VW, K - k0);
  __local float* squares = board + (int)get_local_id(1) * (SQUARES * VW);
  const int row = 2 * (tile >> 2);
  const int col = 2 * (tile & 3);
  const size_t stride = (size_t)N * 16 * K;

  if (live) {
    __global const real_t* in = M + ((size_t)n * 16 + tile) * K + k0;
    LOAD_M_ALL
    const vec_t b = load_partial(bias + k0, count);
    vec_t gamma = (vec_t)(1.0f);
    vec_t beta = (vec_t)(0.0f);
    if (use_se) {
      __global const real_t* s = se + (size_t)n * 2 * K + k0;
      gamma = 1.0f / (1.0f + exp(fmin(-load_partial(s, count), 80.0f)));
      beta = load_partial(s + K, count);
    }
    const size_t idx = ((size_t)n * SQUARES + row * 8 + col) * K + k0;
    vec_t s0 = (vec_t)(0.0f);
    vec_t s1 = (vec_t)(0.0f);
    vec_t s2 = (vec_t)(0.0f);
    vec_t s3 = (vec_t)(0.0f);
    if (use_skip) {
      s0 = load_partial(skip + idx, count);
      s1 = load_partial(skip + idx + (size_t)K, count);
      s2 = load_partial(skip + idx + (size_t)8 * K, count);
      s3 = load_partial(skip + idx + (size_t)9 * K, count);
    }
    OUT_TRANSFORM(b)
#define TAIL_OUT(o, s, square)                                      \
  {                                                                 \
    const vec_t v = activate_v(MAD(o, gamma, beta + s), act);       \
    if (store) store_partial(v, Y + idx + (size_t)(square) * K, count); \
    vstore_vec(v, row * 8 + col + (square), squares);               \
  }
    TAIL_OUT(o0, s0, 0) TAIL_OUT(o1, s1, 1) TAIL_OUT(o2, s2, 8)
    TAIL_OUT(o3, s3, 9)
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (live && transform) {
    const int yin = row - 1;
    const int xin = col - 1;
    // The 4x4 input tile, zero outside of the board.
#define LOAD_SQUARE(i, j)                                              \
  const vec_t x##i##j =                                                \
      (yin + i >= 0 && yin + i < 8 && xin + j >= 0 && xin + j < 8)     \
          ? vload_vec((yin + i) * 8 + xin + j, squares)                \
          : (vec_t)(0.0f);
#define LOAD_SQUARE_ROW(i) \
  LOAD_SQUARE(i, 0) LOAD_SQUARE(i, 1) LOAD_SQUARE(i, 2) LOAD_SQUARE(i, 3)
    LOAD_SQUARE_ROW(0) LOAD_SQUARE_ROW(1) LOAD_SQUARE_ROW(2)
    LOAD_SQUARE_ROW(3)
    TRANSFORM_COLUMN(0) TRANSFORM_COLUMN(1) TRANSFORM_COLUMN(2)
    TRANSFORM_COLUMN(3)
    __global real_t* out = V + ((size_t)n * 16 + tile) * K + k0;
    STORE_ROW(0) STORE_ROW(1) STORE_ROW(2) STORE_ROW(3)
  }
}

// Squeeze-and-excitation, part 1: global average pooling, [N][64][C] ->
// [N][C].
__kernel void global_avg_pool(__global const real_t* restrict in,
                              __global real_t* restrict out,
                              const int N, const int C) {
  const int c0 = (int)get_global_id(0) * VW;
  const int n = (int)get_global_id(1);
  if (c0 >= C || n >= N) return;
  const int count = min(VW, C - c0);
  __global const real_t* p = in + (size_t)n * SQUARES * C + c0;
  // A rank per iteration: the eight loads are issued together, which is what
  // a GPU wants (see the gemm kernel).
  vec_t sum = (vec_t)(0.0f);
  for (int sq = 0; sq < SQUARES; sq += 8) {
    const vec_t v0 = load_partial(p + (size_t)sq * C, count);
    const vec_t v1 = load_partial(p + (size_t)(sq + 1) * C, count);
    const vec_t v2 = load_partial(p + (size_t)(sq + 2) * C, count);
    const vec_t v3 = load_partial(p + (size_t)(sq + 3) * C, count);
    const vec_t v4 = load_partial(p + (size_t)(sq + 4) * C, count);
    const vec_t v5 = load_partial(p + (size_t)(sq + 5) * C, count);
    const vec_t v6 = load_partial(p + (size_t)(sq + 6) * C, count);
    const vec_t v7 = load_partial(p + (size_t)(sq + 7) * C, count);
    sum += ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
  }
  store_partial(sum * (1.0f / SQUARES), out + (size_t)n * C + c0, count);
}

// Squeeze-and-excitation, part 1 for GPUs, where every kernel launch costs:
// the average pool and both fully connected layers in one launch. There is
// one work group per position, its items share the work through local
// memory.
//   out[N][2 * C] = w2 * act(w1 * avgpool(in) + b1) + b2
// w1 is [K][C] and w2 [2 * C][K]; C <= SE_MAX_C and K <= SE_MAX_K.
// With @winograd the input is the output of a convolution before its output
// transform, M[16][N * 16 tiles][C], and @cbias the bias of that
// convolution. The sum of the four squares of a tile is a combination of
// nine of its sixteen values, so pooling them costs about as much as pooling
// the squares, and the output transform can wait for conv_tail.
// A small batch leaves most of a GPU idle, and what counts then is how much
// a single work item has to do. With @P and @Q above 1 the items of a
// (larger) group split the sums of the pool into P and those of the first
// layer into Q parts; P * C and Q * K must not exceed SE_MAX_PART.
#define SE_MAX_C 1024
#define SE_MAX_K 512
#define SE_MAX_PART 2048
float se_sum16(const float16 v) {
  const float8 a = v.lo + v.hi;
  const float4 b = a.lo + a.hi;
  return (b.s0 + b.s1) + (b.s2 + b.s3);
}

__kernel void se_excite(__global const real_t* restrict in,
                        __global const float* restrict w1,
                        __global const float* restrict b1,
                        __global const float* restrict w2,
                        __global const float* restrict b2,
                        __global real_t* restrict out,
                        __global const real_t* restrict cbias,
                        const int N, const int C, const int K,
                        const int act, const int winograd,
                        const int P, const int Q) {
  __local float pooled[SE_MAX_C];
  __local float hidden[SE_MAX_K];
  __local float part[SE_MAX_PART];
  const int n = (int)get_global_id(1);
  // Holds for the whole group or for none of its items.
  if (n >= N) return;
  const int item = (int)get_local_id(0);
  const int group = (int)get_local_size(0);
  // Four channels at a time.
  const int vectors = (C + 3) >> 2;

  // The average pool, as P partial sums per channel: part p is the sum over
  // every P-th tile or square, starting with number p.
  for (int task = item; task < P * vectors; task += group) {
    const int first = task / vectors;
    const int c = 4 * (task - first * vectors);
    __local float* sums = part + first * C;
    if (winograd) {
      const size_t stride = (size_t)N * 16 * C;
      __global const real_t* m = in + (size_t)n * 16 * C;
      // The values of a tile that count, with weights 1, 2 and 4.
#define SE_TILE(p, c)                                                  \
  (((LOAD4(p, c) + LOAD4(p + 15 * stride, c)) -                        \
    (LOAD4(p + 3 * stride, c) + LOAD4(p + 12 * stride, c))) +          \
   2.0f * ((LOAD4(p + stride, c) + LOAD4(p + 4 * stride, c)) -         \
           (LOAD4(p + 7 * stride, c) + LOAD4(p + 13 * stride, c))) +   \
   4.0f * LOAD4(p + 5 * stride, c))
#define SE_TILE1(p, c)                                                 \
  (((LOAD1(p, c) + LOAD1(p + 15 * stride, c)) -                        \
    (LOAD1(p + 3 * stride, c) + LOAD1(p + 12 * stride, c))) +          \
   2.0f * ((LOAD1(p + stride, c) + LOAD1(p + 4 * stride, c)) -         \
           (LOAD1(p + 7 * stride, c) + LOAD1(p + 13 * stride, c))) +   \
   4.0f * LOAD1(p + 5 * stride, c))
      if (c + 4 <= C) {
        float4 sum = (float4)(0.0f);
        // Two tiles per iteration, their loads are issued together.
        for (int tile = first; tile < 16; tile += 2 * P) {
          __global const real_t* t = m + (size_t)tile * C;
          const float4 t0 = SE_TILE(t, c);
          const float4 t1 = SE_TILE(t + (size_t)P * C, c);
          sum += t0 + t1;
        }
        vstore4(sum, 0, sums + c);
      } else {
        for (int i = c; i < C; i++) {
          float sum = 0.0f;
          for (int tile = first; tile < 16; tile += P) {
            sum += SE_TILE1(m + (size_t)tile * C, i);
          }
          sums[i] = sum;
        }
      }
    } else {
      __global const real_t* p = in + (size_t)n * SQUARES * C;
      const size_t step = (size_t)P * C;
      if (c + 4 <= C) {
        float4 sum = (float4)(0.0f);
        for (int sq = first; sq < SQUARES; sq += 8 * P) {
          __global const real_t* s = p + (size_t)sq * C;
          const float4 v0 = LOAD4(s, c);
          const float4 v1 = LOAD4(s + step, c);
          const float4 v2 = LOAD4(s + 2 * step, c);
          const float4 v3 = LOAD4(s + 3 * step, c);
          const float4 v4 = LOAD4(s + 4 * step, c);
          const float4 v5 = LOAD4(s + 5 * step, c);
          const float4 v6 = LOAD4(s + 6 * step, c);
          const float4 v7 = LOAD4(s + 7 * step, c);
          sum += ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        }
        vstore4(sum, 0, sums + c);
      } else {
        for (int i = c; i < C; i++) {
          float sum = 0.0f;
          for (int sq = first; sq < SQUARES; sq += P) {
            sum += LOAD1(p + (size_t)sq * C, i);
          }
          sums[i] = sum;
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int c = 4 * item; c < C; c += 4 * group) {
    if (c + 4 <= C) {
      float4 sum = vload4(0, part + c);
      for (int i = 1; i < P; i++) sum += vload4(0, part + i * C + c);
      sum *= 1.0f / SQUARES;
      if (winograd) sum += LOAD4(cbias, c);
      vstore4(sum, 0, pooled + c);
    } else {
      for (int j = c; j < C; j++) {
        float sum = part[j];
        for (int i = 1; i < P; i++) sum += part[i * C + j];
        sum *= 1.0f / SQUARES;
        if (winograd) sum += LOAD1(cbias, j);
        pooled[j] = sum;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // The first layer, the sum of every output in Q parts: part q covers the
  // columns from q * chunk on.
  const int chunk = (((C + Q - 1) / Q) + 15) & ~15;
  for (int task = item; task < Q * K; task += group) {
    const int q = task / K;
    const int j = task - q * K;
    const int end = min(C, (q + 1) * chunk);
    __global const float* w = w1 + (size_t)j * C;
    float16 acc = (float16)(0.0f);
    int c = q * chunk;
    for (; c + 64 <= end; c += 64) {
      const float16 wa = vload16(0, w + c);
      const float16 wb = vload16(0, w + c + 16);
      const float16 wc = vload16(0, w + c + 32);
      const float16 wd = vload16(0, w + c + 48);
      acc += (wa * vload16(0, pooled + c) + wb * vload16(0, pooled + c + 16)) +
             (wc * vload16(0, pooled + c + 32) +
              wd * vload16(0, pooled + c + 48));
    }
    for (; c + 16 <= end; c += 16) {
      acc += vload16(0, w + c) * vload16(0, pooled + c);
    }
    float sum = se_sum16(acc);
    for (; c < end; c++) sum += w[c] * pooled[c];
    part[task] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = item; j < K; j += group) {
    float sum = b1[j];
    for (int q = 0; q < Q; q++) sum += part[q * K + j];
    hidden[j] = activate(sum, act);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // The second layer.
  for (int o = item; o < 2 * C; o += group) {
    __global const float* w = w2 + (size_t)o * K;
    float16 acc = (float16)(0.0f);
    int k = 0;
    for (; k + 16 <= K; k += 16) {
      acc += vload16(0, w + k) * vload16(0, hidden + k);
    }
    float sum = se_sum16(acc);
    for (; k < K; k++) sum += w[k] * hidden[k];
    STORE1(sum + b2[o], out + (size_t)n * 2 * C, o);
  }
}

// Squeeze-and-excitation, part 2: se[N][2 * C] holds the output of the second
// fully connected layer (gammas, then betas).
//   inout = act(sigmoid(gamma) * in + beta + inout)
__kernel void se_scale(__global const real_t* restrict in,
                       __global const real_t* restrict se,
                       __global real_t* restrict inout,
                       const int N, const int C, const int act) {
  const int c0 = (int)get_global_id(0) * VW;
  const int row = (int)get_global_id(1);
  if (c0 >= C || row >= N * SQUARES) return;
  const int count = min(VW, C - c0);
  __global const real_t* s = se + (size_t)(row / SQUARES) * 2 * C + c0;
  const vec_t gamma =
      1.0f / (1.0f + exp(fmin(-load_partial(s, count), 80.0f)));
  const vec_t beta = load_partial(s + C, count);
  const size_t idx = (size_t)row * C + c0;
  const vec_t v = MAD(load_partial(in + idx, count), gamma,
                      beta + load_partial(inout + idx, count));
  store_partial(activate_v(v, act), inout + idx, count);
}

// Policy map for the convolutional policy head: out[n][j] = in[n][src[j]].
__kernel void policy_gather(__global const real_t* restrict in,
                            __global const short* restrict src,
                            __global real_t* restrict out,
                            const int N, const int in_stride,
                            const int out_size) {
  const int j = (int)get_global_id(0);
  const int n = (int)get_global_id(1);
  if (j >= out_size || n >= N) return;
  STORE1(LOAD1(in, (size_t)n * in_stride + src[j]), out,
         (size_t)n * out_size + j);
}

// End of the C++11 raw string literal.
)"
