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

// Layer normalization over the innermost dimension with a fused skip
// connection, one work item per row:
//   x = in * alpha (+ inout);  inout = (x - mean(x)) / sqrt(var(x) + eps) *
//   gammas + betas
// "in" may be the same buffer as "inout" when use_skip is 0.
__kernel void layer_norm(__global const real_t* in,
                         __global real_t* inout,
                         __global const real_t* restrict gammas,
                         __global const real_t* restrict betas,
                         const int rows, const int C, const float alpha,
                         const float eps, const int use_skip) {
  const int row = (int)get_global_id(0);
  if (row >= rows) return;
  __global const real_t* x = in + (size_t)row * C;
  __global real_t* y = inout + (size_t)row * C;
  const vec_t valpha = (vec_t)(alpha);

  // Mean.
  vec_t vsum = (vec_t)(0.0f);
  int i = 0;
  for (; i + VW <= C; i += VW) {
    vec_t v = VLOAD(x, i) * valpha;
    if (use_skip) v += VLOAD(y, i);
    vsum += v;
  }
  float sum = HSUM(vsum);
#if VW > 1
  for (; i < C; i++) {
    float v = LOAD1(x, i) * alpha;
    if (use_skip) v += LOAD1(y, i);
    sum += v;
  }
#endif
  const float mean = sum / C;
  const vec_t vmean = (vec_t)(mean);

  // Variance.
  vsum = (vec_t)(0.0f);
  for (i = 0; i + VW <= C; i += VW) {
    vec_t v = VLOAD(x, i) * valpha;
    if (use_skip) v += VLOAD(y, i);
    v -= vmean;
    vsum = MAD(v, v, vsum);
  }
  sum = HSUM(vsum);
#if VW > 1
  for (; i < C; i++) {
    float v = LOAD1(x, i) * alpha;
    if (use_skip) v += LOAD1(y, i);
    v -= mean;
    sum += v * v;
  }
#endif
  const float scale = rsqrt(sum / C + eps);
  const vec_t vscale = (vec_t)(scale);

  // Normalize.
  for (i = 0; i + VW <= C; i += VW) {
    vec_t v = VLOAD(x, i) * valpha;
    if (use_skip) v += VLOAD(y, i);
    v = MAD((v - vmean) * vscale, VLOAD(gammas, i), VLOAD(betas, i));
    VSTORE(v, y, i);
  }
#if VW > 1
  for (; i < C; i++) {
    float v = LOAD1(x, i) * alpha;
    if (use_skip) v += LOAD1(y, i);
    v = (v - mean) * scale * LOAD1(gammas, i) + LOAD1(betas, i);
    STORE1(v, y, i);
  }
#endif
}

// The same for GPUs, where a work item that walks a whole row on its own is
// slow: one work group per row, its items share the channels. Work item t of
// a group of G handles the channels t, t + G, t + 2 * G, ...
#define LN_MAX_GROUP 64
__kernel void layer_norm_group(__global const real_t* in,
                               __global real_t* inout,
                               __global const real_t* restrict gammas,
                               __global const real_t* restrict betas,
                               const int rows, const int C, const float alpha,
                               const float eps, const int use_skip) {
  __local float partial[LN_MAX_GROUP];
  const int row = (int)get_global_id(1);
  // Holds for the whole group or for none of its items.
  if (row >= rows) return;
  const int item = (int)get_local_id(0);
  const int group = (int)get_local_size(0);
  __global const real_t* x = in + (size_t)row * C;
  __global real_t* y = inout + (size_t)row * C;

  // Four elements per iteration, with their loads first so that they are
  // issued together (see the gemm kernel). The skip values are loaded even
  // if they are not used, a branch would split the loads.
#define LN_VALUE(i) \
  (use_skip ? LOAD1(x, i) * alpha + LOAD1(y, i) : LOAD1(x, i) * alpha)
#define LN_LOAD4(v, i)                                                   \
  float4 v = (float4)(LOAD1(x, i), LOAD1(x, (i) + group),                \
                      LOAD1(x, (i) + 2 * group),                         \
                      LOAD1(x, (i) + 3 * group));                        \
  {                                                                      \
    const float4 skip =                                                  \
        (float4)(LOAD1(y, i), LOAD1(y, (i) + group),                     \
                 LOAD1(y, (i) + 2 * group), LOAD1(y, (i) + 3 * group));  \
    v = v * alpha + (use_skip ? skip : (float4)(0.0f));                  \
  }
  // Mean.
  float sum = 0.0f;
  int i = item;
  for (; i + 3 * group < C; i += 4 * group) {
    LN_LOAD4(v, i)
    sum += (v.s0 + v.s1) + (v.s2 + v.s3);
  }
  for (; i < C; i += group) sum += LN_VALUE(i);
  partial[item] = sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  sum = 0.0f;
  for (int j = 0; j < group; j++) sum += partial[j];
  const float mean = sum / C;
  barrier(CLK_LOCAL_MEM_FENCE);

  // Variance.
  sum = 0.0f;
  i = item;
  for (; i + 3 * group < C; i += 4 * group) {
    LN_LOAD4(v, i)
    v -= mean;
    v *= v;
    sum += (v.s0 + v.s1) + (v.s2 + v.s3);
  }
  for (; i < C; i += group) {
    const float v = LN_VALUE(i) - mean;
    sum = MAD(v, v, sum);
  }
  partial[item] = sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  sum = 0.0f;
  for (int j = 0; j < group; j++) sum += partial[j];
  const float scale = rsqrt(sum / C + eps);

  // Normalize.
  i = item;
  for (; i + 3 * group < C; i += 4 * group) {
    LN_LOAD4(v, i)
    const float4 gamma =
        (float4)(LOAD1(gammas, i), LOAD1(gammas, i + group),
                 LOAD1(gammas, i + 2 * group), LOAD1(gammas, i + 3 * group));
    const float4 beta =
        (float4)(LOAD1(betas, i), LOAD1(betas, i + group),
                 LOAD1(betas, i + 2 * group), LOAD1(betas, i + 3 * group));
    v = (v - mean) * scale * gamma + beta;
    STORE1(v.s0, y, i);
    STORE1(v.s1, y, i + group);
    STORE1(v.s2, y, i + 2 * group);
    STORE1(v.s3, y, i + 3 * group);
  }
  for (; i < C; i += group) {
    const float v =
        (LN_VALUE(i) - mean) * scale * LOAD1(gammas, i) + LOAD1(betas, i);
    STORE1(v, y, i);
  }
}

// Input gating of the attention body. mult and add are [64][C] (transposed
// by the host from the [C][64] layout of the weights file).
__kernel void input_gating(__global real_t* restrict inout,
                           __global const real_t* restrict mult,
                           __global const real_t* restrict add,
                           const int rows, const int C) {
  const int c0 = (int)get_global_id(0) * VW;
  const int row = (int)get_global_id(1);
  if (c0 >= C || row >= rows) return;
  const int count = min(VW, C - c0);
  __global real_t* x = inout + (size_t)row * C + c0;
  const int widx = (row % SQUARES) * C + c0;
  store_partial(MAD(load_partial(x, count), load_partial(mult + widx, count),
                    load_partial(add + widx, count)),
                x, count);
}

// Transposes the keys of the multi-head attention so that the attention
// kernel can read them along the squares:
//   keys_t[N][D][64] = keys part of qkv[N * 64][3 * D]
__kernel void transpose_keys(__global const real_t* restrict qkv,
                             __global real_t* restrict keys_t,
                             const int N, const int D) {
  const int j0 = (int)get_global_id(0) * VW;
  const int t = (int)get_global_id(1);
  const int n = (int)get_global_id(2);
  if (j0 >= D || t >= SQUARES || n >= N) return;
  const int count = min(VW, D - j0);
  float tmp[VW];
  vstore_vec(load_partial(qkv + ((size_t)n * SQUARES + t) * 3 * D + D + j0,
                          count),
             0, tmp);
  __global real_t* out = keys_t + ((size_t)n * D + j0) * SQUARES + t;
  for (int i = 0; i < count; i++) STORE1(tmp[i], out, (size_t)i * SQUARES);
}

// The source is split in two string literals here, MSVC limits one to 16 KB.
)"
R"(

// FOR_L(M) expands M(j) for each of the 64 / VW vectors that hold the
// attention logits of one row.
#if VW == 16
#define FOR_L(M) M(0) M(1) M(2) M(3)
#elif VW == 8
#define FOR_L(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#else
#define FOR_L(M)                                                  \
  M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11) \
  M(12) M(13) M(14) M(15)
#endif

// Multi-head self-attention, fully fused: scaled dot product of queries and
// keys, optional smolgen bias, softmax and the product with the values. One
// work item handles one (sample, head, query square) row; its 64 attention
// logits are computed all at once in vector registers by walking the
// transposed keys, and never leave private memory.
//   qkv:     [N * 64][3 * D]  (queries, keys and values side by side)
//   keys_t:  [N][D][64]       (from transpose_keys)
//   smolgen: [N * heads][64][64]
//   out:     [N * 64][D]      with D = heads * depth
//
// On a GPU both attention kernels are launched with work groups of 64 x 1 x 1
// items, and they say so. A compiler that is not told has to allow for the
// largest group of the device: Mesa's radeonsi then leaves a work item half
// of the vector registers, so that all the waves of such a group can run
// side by side, and the 64 logits and what is loaded for them no longer
// fit. On a Radeon RX 470 about a hundred registers were kept in memory.
#ifdef LC0_GPU_LOOPS
#define ATTENTION_GROUP_HINT __attribute__((work_group_size_hint(64, 1, 1)))
#else
#define ATTENTION_GROUP_HINT
#endif
__kernel ATTENTION_GROUP_HINT void attention(
    __global const real_t* restrict qkv,
    __global const real_t* restrict keys_t,
    __global const real_t* restrict smolgen, __global real_t* restrict out,
    const int N, const int heads, const int depth, const float scale,
    const int use_smolgen) {
  const int s = (int)get_global_id(0);
  const int h = (int)get_global_id(1);
  const int n = (int)get_global_id(2);
  if (s >= SQUARES || h >= heads || n >= N) return;
  const int D = heads * depth;
  const size_t stride = 3 * (size_t)D;
  __global const real_t* q =
      qkv + ((size_t)n * SQUARES + s) * stride + h * depth;
  __global const real_t* k = keys_t + ((size_t)n * D + h * depth) * SQUARES;
  __global const real_t* v =
      qkv + (size_t)n * SQUARES * stride + 2 * D + h * depth;

  // logits[t] = sum_d q[d] * k[t][d]
#define DECLARE_LOGITS(j) vec_t l##j = (vec_t)(0.0f);
  FOR_L(DECLARE_LOGITS)
#define ACCUMULATE_LOGITS(j) l##j = MAD(x, VLOAD(k, j * VW), l##j);
  int d = 0;
#ifdef LC0_GPU_LOOPS
  // Two rows of keys per iteration, loads first (see the gemm kernel).
#define LOAD_KEYS2(j)                       \
  const vec_t ka##j = VLOAD(k, j * VW);     \
  const vec_t kb##j = VLOAD(k + SQUARES, j * VW);
#define ACCUMULATE_LOGITS2(j) \
  l##j = MAD(xa, ka##j, l##j);  \
  l##j = MAD(xb, kb##j, l##j);
  for (; d + 2 <= depth; d += 2) {
    const vec_t xa = (vec_t)(LOAD1(q, d));
    const vec_t xb = (vec_t)(LOAD1(q, d + 1));
    FOR_L(LOAD_KEYS2)
    FOR_L(ACCUMULATE_LOGITS2)
    k += 2 * SQUARES;
  }
#endif
  for (; d < depth; d++) {
    const vec_t x = (vec_t)(LOAD1(q, d));
    FOR_L(ACCUMULATE_LOGITS)
    k += SQUARES;
  }
  const vec_t vscale = (vec_t)(scale);
#define SCALE_LOGITS(j) l##j *= vscale;
  FOR_L(SCALE_LOGITS)
  if (use_smolgen) {
    __global const real_t* sg =
        smolgen + (((size_t)n * heads + h) * SQUARES + s) * SQUARES;
#define ADD_SMOLGEN(j) l##j += VLOAD(sg, j * VW);
    FOR_L(ADD_SMOLGEN)
  }

  // Softmax.
  vec_t vmax = l0;
#define MAX_LOGITS(j) vmax = fmax(vmax, l##j);
  FOR_L(MAX_LOGITS)
  const vec_t amax = (vec_t)(HMAX(vmax));
  vec_t vsum = (vec_t)(0.0f);
  __global real_t* o = out + ((size_t)n * SQUARES + s) * D + h * depth;
  int i = 0;
#if defined(LC0_GPU_LOOPS) && VW == 4
  // out[d] = sum_t a[t] * v[t][d]. The weights stay in the registers, and
  // the values of four squares are loaded at a time: a loop that loads a
  // value per iteration stalls a GPU work item on every one of them.
#define EXP_LOGITS(j)      \
  l##j = exp(l##j - amax); \
  vsum += l##j;
  FOR_L(EXP_LOGITS)
  const vec_t vinv = (vec_t)(1.0f / HSUM(vsum));
#define NORMALIZE_LOGITS(j) l##j *= vinv;
  FOR_L(NORMALIZE_LOGITS)
#define MIX16(j)                                                          \
  {                                                                       \
    const float16 va = LOAD16(v + (size_t)(j * 4) * stride, i);           \
    const float16 vb = LOAD16(v + (size_t)(j * 4 + 1) * stride, i);       \
    const float16 vc = LOAD16(v + (size_t)(j * 4 + 2) * stride, i);       \
    const float16 vd = LOAD16(v + (size_t)(j * 4 + 3) * stride, i);       \
    acc = MAD((float16)(l##j.s0), va, acc);                               \
    acc = MAD((float16)(l##j.s1), vb, acc);                               \
    acc = MAD((float16)(l##j.s2), vc, acc);                               \
    acc = MAD((float16)(l##j.s3), vd, acc);                               \
  }
  for (; i + 16 <= depth; i += 16) {
    float16 acc = (float16)(0.0f);
    FOR_L(MIX16)
    STORE16(acc, o, i);
  }
#define MIX_PARTIAL(j)                                                      \
  {                                                                         \
    const vec_t va = load_partial(v + (size_t)(j * 4) * stride + i, count); \
    const vec_t vb =                                                        \
        load_partial(v + (size_t)(j * 4 + 1) * stride + i, count);          \
    const vec_t vc =                                                        \
        load_partial(v + (size_t)(j * 4 + 2) * stride + i, count);          \
    const vec_t vd =                                                        \
        load_partial(v + (size_t)(j * 4 + 3) * stride + i, count);          \
    acc = MAD((vec_t)(l##j.s0), va, acc);                                   \
    acc = MAD((vec_t)(l##j.s1), vb, acc);                                   \
    acc = MAD((vec_t)(l##j.s2), vc, acc);                                   \
    acc = MAD((vec_t)(l##j.s3), vd, acc);                                   \
  }
  for (; i < depth; i += VW) {
    const int count = min(VW, depth - i);
    vec_t acc = (vec_t)(0.0f);
    FOR_L(MIX_PARTIAL)
    store_partial(acc, o + i, count);
  }
#else
  // The weights go to a private array for the loop below.
  float a[SQUARES];
#define EXP_LOGITS(j)          \
  l##j = exp(l##j - amax);     \
  vsum += l##j;                \
  vstore_vec(l##j, 0, a + j * VW);
  FOR_L(EXP_LOGITS)
  const float inv = 1.0f / HSUM(vsum);

  // out[d] = sum_t a[t] * v[t][d]
  for (; i + VW <= depth; i += VW) {
    vec_t acc = (vec_t)(0.0f);
    for (int t = 0; t < SQUARES; t++) {
      acc = MAD((vec_t)(a[t]), VLOAD(v + t * stride, i), acc);
    }
    VSTORE(acc * (vec_t)(inv), o, i);
  }
  for (; i < depth; i++) {
    float acc = 0.0f;
    for (int t = 0; t < SQUARES; t++) acc += a[t] * LOAD1(v + t * stride, i);
    STORE1(acc * inv, o, i);
  }
#endif
}

#ifdef LC0_GPU_LOOPS
)"
R"(

// The same for GPUs with enough local memory: the 64 work items of a group
// are the query squares of one (sample, head), and the keys and the values
// they all need go through local memory, a row copied by each item. An item
// then reads from global memory its own query and smolgen row only, where
// the kernel above loads all keys and values once per item. The logits stay
// in four float16, hence the loops over the squares unrolled by macro, and
// neither transposed keys nor their launch are needed.
//   shared: [2][64][depth rounded up to 16], keys then values, zero padded
// The work group size has to be 64 x 1 x 1.
float16 load16_padded(__global const real_t* p, const int i, const int n) {
  if (i + 16 <= n) return LOAD16(p, i);
  float tmp[16];
  for (int j = 0; j < 16; j++) tmp[j] = i + j < n ? LOAD1(p, i + j) : 0.0f;
  return vload16(0, tmp);
}

// M(j, i, c) for the 16 components c of vector j, i counts them.
#define ATT_FOR16(M, j)                                               \
  M(j, 0, s0) M(j, 1, s1) M(j, 2, s2) M(j, 3, s3) M(j, 4, s4)         \
  M(j, 5, s5) M(j, 6, s6) M(j, 7, s7) M(j, 8, s8) M(j, 9, s9)         \
  M(j, 10, sa) M(j, 11, sb) M(j, 12, sc) M(j, 13, sd) M(j, 14, se)    \
  M(j, 15, sf)
#define ATT_FOR_SQUARES(M) \
  ATT_FOR16(M, 0) ATT_FOR16(M, 1) ATT_FOR16(M, 2) ATT_FOR16(M, 3)
// acc += dot(a, b), one multiply-add per element: a GPU work item gains
// nothing from separate partial sums.
#define ATT_DOT16(acc, a, b)       \
  acc = MAD(a.s0, b.s0, acc);      \
  acc = MAD(a.s1, b.s1, acc);      \
  acc = MAD(a.s2, b.s2, acc);      \
  acc = MAD(a.s3, b.s3, acc);      \
  acc = MAD(a.s4, b.s4, acc);      \
  acc = MAD(a.s5, b.s5, acc);      \
  acc = MAD(a.s6, b.s6, acc);      \
  acc = MAD(a.s7, b.s7, acc);      \
  acc = MAD(a.s8, b.s8, acc);      \
  acc = MAD(a.s9, b.s9, acc);      \
  acc = MAD(a.sa, b.sa, acc);      \
  acc = MAD(a.sb, b.sb, acc);      \
  acc = MAD(a.sc, b.sc, acc);      \
  acc = MAD(a.sd, b.sd, acc);      \
  acc = MAD(a.se, b.se, acc);      \
  acc = MAD(a.sf, b.sf, acc);

__kernel ATTENTION_GROUP_HINT void attention_group(
    __global const real_t* restrict qkv,
    __global const real_t* restrict smolgen, __global real_t* restrict out,
    __local float* restrict shared, const int N, const int heads,
    const int depth, const float scale, const int use_smolgen) {
  const int s = (int)get_local_id(0);
  const int h = (int)get_global_id(1);
  const int n = (int)get_global_id(2);
  const int D = heads * depth;
  const size_t stride = 3 * (size_t)D;
  const int ld = (depth + 15) & ~15;
  __global const real_t* q =
      qkv + ((size_t)n * SQUARES + s) * stride + h * depth;
  __local float* keys = shared;
  __local float* values = shared + SQUARES * ld;
  for (int d = 0; d < ld; d += 16) {
    vstore16(load16_padded(q + D, d, depth), 0, keys + s * ld + d);
    vstore16(load16_padded(q + 2 * D, d, depth), 0, values + s * ld + d);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // logits[t] = sum_d q[d] * k[t][d]
  float16 l0 = (float16)(0.0f);
  float16 l1 = (float16)(0.0f);
  float16 l2 = (float16)(0.0f);
  float16 l3 = (float16)(0.0f);
#define ATT_LOGIT(j, i, c)                                         \
  {                                                                \
    const float16 k = vload16(0, keys + (j * 16 + i) * ld + d);    \
    ATT_DOT16(l##j.c, x, k)                                        \
  }
  for (int d = 0; d < ld; d += 16) {
    const float16 x = load16_padded(q, d, depth);
    ATT_FOR_SQUARES(ATT_LOGIT)
  }
  const float16 vscale = (float16)(scale);
  if (use_smolgen) {
    __global const real_t* sg =
        smolgen + (((size_t)n * heads + h) * SQUARES + s) * SQUARES;
    l0 = MAD(l0, vscale, LOAD16(sg, 0));
    l1 = MAD(l1, vscale, LOAD16(sg, 16));
    l2 = MAD(l2, vscale, LOAD16(sg, 32));
    l3 = MAD(l3, vscale, LOAD16(sg, 48));
  } else {
    l0 *= vscale;
    l1 *= vscale;
    l2 *= vscale;
    l3 *= vscale;
  }

  // Softmax, its normalization is left to the outputs.
  const float16 amax =
      (float16)(hmax16(fmax(fmax(l0, l1), fmax(l2, l3))));
  l0 = exp(l0 - amax);
  l1 = exp(l1 - amax);
  l2 = exp(l2 - amax);
  l3 = exp(l3 - amax);
  const float16 vinv = (float16)(1.0f / hsum16((l0 + l1) + (l2 + l3)));

  // out[d] = sum_t a[t] * v[t][d]
  __global real_t* o = out + ((size_t)n * SQUARES + s) * D + h * depth;
#define ATT_MIX(j, i, c)                                           \
  acc = MAD((float16)(l##j.c),                                     \
            vload16(0, values + (j * 16 + i) * ld + d), acc);
  for (int d = 0; d < ld; d += 16) {
    float16 acc = (float16)(0.0f);
    ATT_FOR_SQUARES(ATT_MIX)
    acc *= vinv;
    if (d + 16 <= depth) {
      STORE16(acc, o, d);
    } else {
      float tmp[16];
      vstore16(acc, 0, tmp);
      for (int i = 0; d + i < depth; i++) STORE1(tmp[i], o, d + i);
    }
  }
}
#endif  // LC0_GPU_LOOPS

// Attention policy head, fused with the policy map: only the logits that map
// to one of the 1858 policy outputs are computed.
//   qk:  [N * 64][2 * D]  (queries and keys side by side)
//   ppo: [4][D]           (promotion offsets dense layer)
//   src: [out_size]       index into the 64 * 64 + 8 * 24 logits of the
//                         unmapped policy for each output
__kernel void attention_policy(__global const real_t* restrict qk,
                               __global const real_t* restrict ppo,
                               __global const short* restrict src,
                               __global real_t* restrict out,
                               const int N, const int D, const int out_size,
                               const float scale) {
  const int j = (int)get_global_id(0);
  const int n = (int)get_global_id(1);
  if (j >= out_size || n >= N) return;
  const size_t stride = 2 * (size_t)D;
  __global const real_t* q = qk + (size_t)n * SQUARES * stride;
  __global const real_t* k = q + D;
  const int idx = src[j];
  float v;
  if (idx < SQUARES * SQUARES) {
    v = dot_rows(q + (idx / SQUARES) * stride, k + (idx % SQUARES) * stride,
                 D) * scale;
  } else {
    // Promotions: traversals from rank 7 to rank 8 plus the promotion
    // offsets. The knight offset is added to the other three pieces.
    const int p = idx - SQUARES * SQUARES;
    const int y = p / 24;
    const int w = (p % 24) / 3;
    const int c = (p % 24) % 3;
    __global const real_t* key = k + (56 + w) * stride;
    v = dot_rows(q + (48 + y) * stride, key, D) * scale +
        dot_rows(key, ppo + c * D, D) + dot_rows(key, ppo + 3 * D, D);
  }
  STORE1(v, out, (size_t)n * out_size + j);
}

// End of the C++11 raw string literal.
)"
