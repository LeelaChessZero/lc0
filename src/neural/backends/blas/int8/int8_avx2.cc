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

// Compiled with AVX2/FMA flags; includes only POD headers (no STL) so no
// shared COMDAT functions can acquire VEX instructions.

#include <immintrin.h>

#include <cstring>

#include "neural/backends/blas/int8/int8_vnni_kernels.h"

namespace lczero {
namespace blas_backend {
namespace {

constexpr size_t kSquares = 64;
constexpr size_t kBoardSize = 8;
constexpr size_t kPadSize = 10;
constexpr size_t kNr = 16;

#if defined(_MSC_VER)
#define LC0_FORCEINLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define LC0_FORCEINLINE __attribute__((always_inline)) inline
#else
#define LC0_FORCEINLINE inline
#endif

alignas(32) constexpr int32_t kMask8[9][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0},         {-1, 0, 0, 0, 0, 0, 0, 0},
    {-1, -1, 0, 0, 0, 0, 0, 0},       {-1, -1, -1, 0, 0, 0, 0, 0},
    {-1, -1, -1, -1, 0, 0, 0, 0},     {-1, -1, -1, -1, -1, 0, 0, 0},
    {-1, -1, -1, -1, -1, -1, 0, 0},   {-1, -1, -1, -1, -1, -1, -1, 0},
    {-1, -1, -1, -1, -1, -1, -1, -1},
};

inline size_t MinSize(size_t a, size_t b) { return a < b ? a : b; }

inline float ClampFloat(float value, float low, float high) {
  if (value < low) return low;
  if (value > high) return high;
  return value;
}

inline int32_t LoadU32I16(const int16_t* ptr) {
  int32_t value;
  std::memcpy(&value, ptr, sizeof(value));
  return value;
}

inline int32_t LoadTailI16(const int16_t* ptr) {
  return static_cast<int32_t>(static_cast<uint16_t>(*ptr));
}

inline __m256 LoadPartialPsAvx2(const float* ptr, size_t n) {
  const __m256i mask =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[n]));
  return _mm256_maskload_ps(ptr, mask);
}

inline void StorePartialPsAvx2(float* ptr, __m256 v, size_t n) {
  const __m256i mask =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[n]));
  _mm256_maskstore_ps(ptr, mask, v);
}

inline void LoadPartial16I32(const int32_t* ptr, size_t remaining, __m256i& v0,
                             __m256i& v1) {
  const size_t n0 = MinSize(8, remaining);
  v0 = _mm256_maskload_epi32(
      ptr, _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[n0])));
  if (remaining > 8) {
    const size_t n1 = MinSize(8, remaining - 8);
    v1 = _mm256_maskload_epi32(
        ptr + 8,
        _mm256_load_si256(reinterpret_cast<const __m256i*>(kMask8[n1])));
  } else {
    v1 = _mm256_setzero_si256();
  }
}

inline void LoadPartial16F32(const float* ptr, size_t remaining, __m256& v0,
                             __m256& v1) {
  const size_t n0 = MinSize(8, remaining);
  v0 = LoadPartialPsAvx2(ptr, n0);
  if (remaining > 8) {
    v1 = LoadPartialPsAvx2(ptr + 8, MinSize(8, remaining - 8));
  } else {
    v1 = _mm256_setzero_ps();
  }
}

inline void StorePartial16F32(float* dst, size_t remaining, __m256 v0,
                              __m256 v1) {
  if (remaining >= 8) {
    _mm256_storeu_ps(dst, v0);
    if (remaining > 8) StorePartialPsAvx2(dst + 8, v1, remaining - 8);
  } else {
    StorePartialPsAvx2(dst, v0, remaining);
  }
}

inline float HsumPsAvx2(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
  return _mm_cvtss_f32(sum);
}

inline float HminPsAvx2(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 mn = _mm_min_ps(lo, hi);
  mn = _mm_min_ps(mn, _mm_movehl_ps(mn, mn));
  mn = _mm_min_ss(mn, _mm_shuffle_ps(mn, mn, 1));
  return _mm_cvtss_f32(mn);
}

inline float HmaxPsAvx2(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 mx = _mm_max_ps(lo, hi);
  mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
  mx = _mm_max_ss(mx, _mm_shuffle_ps(mx, mx, 1));
  return _mm_cvtss_f32(mx);
}

inline __m256 RcpNrPsAvx2(__m256 d) {
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 r0 = _mm256_rcp_ps(d);
  return _mm256_mul_ps(r0, _mm256_fnmadd_ps(d, r0, two));
}

// Fast overflow-safe AVX2 exp(x), accurate to ~1-2 ULP across [-87, 88].
inline __m256 ExpPsAvx2(__m256 x) {
  const __m256 min_x = _mm256_set1_ps(-87.3f);
  const __m256 max_x = _mm256_set1_ps(88.0f);
  x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

  const __m256 log2_e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

  const __m256 k = _mm256_round_ps(
      _mm256_mul_ps(x, log2_e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(k, ln2_hi, x);
  r = _mm256_fnmadd_ps(k, ln2_lo, r);

  __m256 poly = _mm256_set1_ps(1.38888889e-3f);
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(8.33333333e-3f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(4.16666667e-2f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.66666667e-1f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.5f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0f));
  poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0f));

  const __m256i exp_bits = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(poly, _mm256_castsi256_ps(exp_bits));
}

inline __m256 MishPsAvx2(__m256 x) {
  const __m256 cap = _mm256_set1_ps(20.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 threshold = _mm256_set1_ps(-0.125f);
  const __m256 large_mask = _mm256_cmp_ps(x, cap, _CMP_GT_OQ);
  const __m256 clamped = _mm256_min_ps(x, cap);
  const __m256 exp_val = ExpPsAvx2(clamped);
  const __m256 num =
      _mm256_fmadd_ps(exp_val, exp_val, _mm256_add_ps(exp_val, exp_val));
  const __m256 denom =
      _mm256_mul_ps(clamped, RcpNrPsAvx2(_mm256_add_ps(num, two)));
  const __m256 neg_mask = _mm256_cmp_ps(clamped, threshold, _CMP_LE_OQ);
  const __m256 pos_branch = _mm256_fnmadd_ps(two, denom, clamped);
  const __m256 neg_branch = _mm256_mul_ps(num, denom);
  const __m256 result = _mm256_blendv_ps(pos_branch, neg_branch, neg_mask);
  return _mm256_blendv_ps(result, x, large_mask);
}

// Evaluates 2 independent Mish vectors interleaved to hide Exp+Rcp latency.
inline void Mish2xPsAvx2(__m256& v0, __m256& v1) {
  const __m256 min_x = _mm256_set1_ps(-87.3f);
  const __m256 cap = _mm256_set1_ps(20.0f);
  const __m256 log2_e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 threshold = _mm256_set1_ps(-0.125f);
  const __m256i bias127 = _mm256_set1_epi32(127);

  const __m256 lg0 = _mm256_cmp_ps(v0, cap, _CMP_GT_OQ);
  const __m256 lg1 = _mm256_cmp_ps(v1, cap, _CMP_GT_OQ);

  const __m256 c0 = _mm256_max_ps(_mm256_min_ps(v0, cap), min_x);
  const __m256 c1 = _mm256_max_ps(_mm256_min_ps(v1, cap), min_x);

  const __m256 k0 = _mm256_round_ps(
      _mm256_mul_ps(c0, log2_e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m256 k1 = _mm256_round_ps(
      _mm256_mul_ps(c1, log2_e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

  __m256 r0 = _mm256_fnmadd_ps(k0, ln2_hi, c0);
  __m256 r1 = _mm256_fnmadd_ps(k1, ln2_hi, c1);
  r0 = _mm256_fnmadd_ps(k0, ln2_lo, r0);
  r1 = _mm256_fnmadd_ps(k1, ln2_lo, r1);

  __m256 p0 = _mm256_set1_ps(1.38888889e-3f);
  __m256 p1 = p0;
  const __m256 a5 = _mm256_set1_ps(8.33333333e-3f);
  p0 = _mm256_fmadd_ps(p0, r0, a5);
  p1 = _mm256_fmadd_ps(p1, r1, a5);
  const __m256 a4 = _mm256_set1_ps(4.16666667e-2f);
  p0 = _mm256_fmadd_ps(p0, r0, a4);
  p1 = _mm256_fmadd_ps(p1, r1, a4);
  const __m256 a3 = _mm256_set1_ps(1.66666667e-1f);
  p0 = _mm256_fmadd_ps(p0, r0, a3);
  p1 = _mm256_fmadd_ps(p1, r1, a3);
  const __m256 a2 = _mm256_set1_ps(0.5f);
  p0 = _mm256_fmadd_ps(p0, r0, a2);
  p1 = _mm256_fmadd_ps(p1, r1, a2);
  const __m256 a1 = _mm256_set1_ps(1.0f);
  p0 = _mm256_fmadd_ps(p0, r0, a1);
  p1 = _mm256_fmadd_ps(p1, r1, a1);
  p0 = _mm256_fmadd_ps(p0, r0, a1);
  p1 = _mm256_fmadd_ps(p1, r1, a1);

  const __m256i eb0 =
      _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k0), bias127), 23);
  const __m256i eb1 =
      _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k1), bias127), 23);
  const __m256 e0 = _mm256_mul_ps(p0, _mm256_castsi256_ps(eb0));
  const __m256 e1 = _mm256_mul_ps(p1, _mm256_castsi256_ps(eb1));

  const __m256 num0 = _mm256_fmadd_ps(e0, e0, _mm256_add_ps(e0, e0));
  const __m256 num1 = _mm256_fmadd_ps(e1, e1, _mm256_add_ps(e1, e1));

  const __m256 den0 = _mm256_add_ps(num0, two);
  const __m256 den1 = _mm256_add_ps(num1, two);
  const __m256 rc0 = _mm256_rcp_ps(den0);
  const __m256 rc1 = _mm256_rcp_ps(den1);
  const __m256 d0 =
      _mm256_mul_ps(c0, _mm256_mul_ps(rc0, _mm256_fnmadd_ps(den0, rc0, two)));
  const __m256 d1 =
      _mm256_mul_ps(c1, _mm256_mul_ps(rc1, _mm256_fnmadd_ps(den1, rc1, two)));

  const __m256 nm0 = _mm256_cmp_ps(c0, threshold, _CMP_LE_OQ);
  const __m256 nm1 = _mm256_cmp_ps(c1, threshold, _CMP_LE_OQ);
  const __m256 res0 = _mm256_blendv_ps(_mm256_fnmadd_ps(two, d0, c0),
                                       _mm256_mul_ps(num0, d0), nm0);
  const __m256 res1 = _mm256_blendv_ps(_mm256_fnmadd_ps(two, d1, c1),
                                       _mm256_mul_ps(num1, d1), nm1);

  v0 = _mm256_blendv_ps(res0, v0, lg0);
  v1 = _mm256_blendv_ps(res1, v1, lg1);
}

inline __m256 SwishPsAvx2(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
  return _mm256_mul_ps(x, RcpNrPsAvx2(_mm256_add_ps(one, ExpPsAvx2(neg_x))));
}

inline __m256 SigmoidPsAvx2(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
  return RcpNrPsAvx2(_mm256_add_ps(one, ExpPsAvx2(neg_x)));
}

inline __m256 SeluPsAvx2(__m256 x) {
  const __m256 scale = _mm256_set1_ps(1.05070098f);
  const __m256 alpha_scale = _mm256_set1_ps(1.67326324f * 1.05070098f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 pos_mask = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ);
  const __m256 pos = _mm256_mul_ps(scale, x);
  const __m256 neg =
      _mm256_mul_ps(alpha_scale, _mm256_sub_ps(ExpPsAvx2(x), one));
  return _mm256_blendv_ps(neg, pos, pos_mask);
}

inline __m256 ApplyActivationVecAvx2(__m256 values,
                                     ActivationFunction activation) {
  switch (activation) {
    case ACTIVATION_NONE:
      return values;
    case ACTIVATION_RELU:
      return _mm256_max_ps(values, _mm256_setzero_ps());
    case ACTIVATION_RELU_2: {
      __m256 relu = _mm256_max_ps(values, _mm256_setzero_ps());
      return _mm256_mul_ps(relu, relu);
    }
    case ACTIVATION_MISH:
      return MishPsAvx2(values);
    case ACTIVATION_SELU:
      return SeluPsAvx2(values);
    case ACTIVATION_SWISH:
      return SwishPsAvx2(values);
    default: {
      alignas(32) float tmp[8];
      _mm256_store_ps(tmp, values);
      for (int i = 0; i < 8; ++i) tmp[i] = Activate(tmp[i], activation);
      return _mm256_load_ps(tmp);
    }
  }
}

template <ActivationFunction Act>
inline __m256 ApplyActivationStaticAvx2(__m256 values,
                                        ActivationFunction runtime_activation) {
  if constexpr (Act == ACTIVATION_NONE) {
    (void)runtime_activation;
    return values;
  } else if constexpr (Act == ACTIVATION_RELU) {
    (void)runtime_activation;
    return _mm256_max_ps(values, _mm256_setzero_ps());
  } else if constexpr (Act == ACTIVATION_RELU_2) {
    (void)runtime_activation;
    __m256 relu = _mm256_max_ps(values, _mm256_setzero_ps());
    return _mm256_mul_ps(relu, relu);
  } else if constexpr (Act == ACTIVATION_MISH) {
    (void)runtime_activation;
    return MishPsAvx2(values);
  } else if constexpr (Act == ACTIVATION_SELU) {
    (void)runtime_activation;
    return SeluPsAvx2(values);
  } else if constexpr (Act == ACTIVATION_SWISH) {
    (void)runtime_activation;
    return SwishPsAvx2(values);
  } else {
    return ApplyActivationVecAvx2(values, runtime_activation);
  }
}

template <ActivationFunction Act>
inline void ApplyActivationPairAvx2(__m256& v0, __m256& v1,
                                    ActivationFunction runtime_activation) {
  if constexpr (Act == ACTIVATION_MISH) {
    (void)runtime_activation;
    Mish2xPsAvx2(v0, v1);
  } else {
    v0 = ApplyActivationStaticAvx2<Act>(v0, runtime_activation);
    v1 = ApplyActivationStaticAvx2<Act>(v1, runtime_activation);
  }
}

inline void StoreQuantized16U8(__m256 v0, __m256 v1, __m256 inverse_scale,
                               __m256 zero_point, uint8_t* destination) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 max_val = _mm256_set1_ps(255.0f);
  v0 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v0, inverse_scale, zero_point), zero),
      max_val);
  v1 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v1, inverse_scale, zero_point), zero),
      max_val);
  const __m256i i0 = _mm256_cvtps_epi32(
      _mm256_round_ps(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m256i i1 = _mm256_cvtps_epi32(
      _mm256_round_ps(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m256i packed16 =
      _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
  const __m128i lo = _mm256_castsi256_si128(packed16);
  const __m128i hi = _mm256_extracti128_si256(packed16, 1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(destination),
                   _mm_packus_epi16(lo, hi));
}

inline void QuantizeStore16I16(int16_t* destination, __m256 v0, __m256 v1,
                               __m256 inverse_scale, __m256 zero_point) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 max_val = _mm256_set1_ps(255.0f);
  v0 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v0, inverse_scale, zero_point), zero),
      max_val);
  v1 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v1, inverse_scale, zero_point), zero),
      max_val);
  const __m256i i0 = _mm256_cvtps_epi32(
      _mm256_round_ps(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m256i i1 = _mm256_cvtps_epi32(
      _mm256_round_ps(v1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m256i packed =
      _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(destination), packed);
}

inline void QuantizeStore8I16(int16_t* destination, __m256 v0,
                              __m256 inverse_scale, __m256 zero_point) {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 max_val = _mm256_set1_ps(255.0f);
  v0 = _mm256_min_ps(
      _mm256_max_ps(_mm256_fmadd_ps(v0, inverse_scale, zero_point), zero),
      max_val);
  const __m256i i0 = _mm256_cvtps_epi32(
      _mm256_round_ps(v0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  const __m128i lo = _mm256_castsi256_si128(i0);
  const __m128i hi = _mm256_extracti128_si256(i0, 1);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(destination),
                   _mm_packus_epi32(lo, hi));
}

inline void QuantizeStorePartialI16(int16_t* destination, size_t n_valid,
                                    __m256 v0, __m256 v1, __m256 inverse_scale,
                                    __m256 zero_point) {
  alignas(32) int16_t tmp[16];
  QuantizeStore16I16(tmp, v0, v1, inverse_scale, zero_point);
  std::memcpy(destination, tmp, n_valid * sizeof(int16_t));
}

// Zero-spill 4x16 int16 vpmaddwd GEMM microkernel (8 acc + 2 B + 1 A + 2 prod
// = 13 YMMs <= 16 YMMs). Local value copies prevent MSVC alias spills.
LC0_FORCEINLINE void Microkernel4x16Int16(
    const int16_t* input_base, size_t row_stride, const int16_t* weights_ptr,
    size_t k_full, size_t k_rem, __m256i& c00, __m256i& c01, __m256i& c10,
    __m256i& c11, __m256i& c20, __m256i& c21, __m256i& c30, __m256i& c31) {
  const int16_t* a0 = input_base + 0 * row_stride;
  const int16_t* a1 = input_base + 1 * row_stride;
  const int16_t* a2 = input_base + 2 * row_stride;
  const int16_t* a3 = input_base + 3 * row_stride;

  __m256i r00 = c00, r01 = c01;
  __m256i r10 = c10, r11 = c11;
  __m256i r20 = c20, r21 = c21;
  __m256i r30 = c30, r31 = c31;

  for (size_t k_group = 0; k_group < k_full; ++k_group) {
    const size_t off = k_group * 2;
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 16));
    const __m256i av0 = _mm256_set1_epi32(LoadU32I16(a0 + off));
    r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(av0, b0));
    r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(av0, b1));
    const __m256i av1 = _mm256_set1_epi32(LoadU32I16(a1 + off));
    r10 = _mm256_add_epi32(r10, _mm256_madd_epi16(av1, b0));
    r11 = _mm256_add_epi32(r11, _mm256_madd_epi16(av1, b1));
    const __m256i av2 = _mm256_set1_epi32(LoadU32I16(a2 + off));
    r20 = _mm256_add_epi32(r20, _mm256_madd_epi16(av2, b0));
    r21 = _mm256_add_epi32(r21, _mm256_madd_epi16(av2, b1));
    const __m256i av3 = _mm256_set1_epi32(LoadU32I16(a3 + off));
    r30 = _mm256_add_epi32(r30, _mm256_madd_epi16(av3, b0));
    r31 = _mm256_add_epi32(r31, _mm256_madd_epi16(av3, b1));
    weights_ptr += 32;
  }
  if (k_rem > 0) {
    const size_t off = k_full * 2;
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 16));
    const __m256i av0 = _mm256_set1_epi32(LoadTailI16(a0 + off));
    r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(av0, b0));
    r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(av0, b1));
    const __m256i av1 = _mm256_set1_epi32(LoadTailI16(a1 + off));
    r10 = _mm256_add_epi32(r10, _mm256_madd_epi16(av1, b0));
    r11 = _mm256_add_epi32(r11, _mm256_madd_epi16(av1, b1));
    const __m256i av2 = _mm256_set1_epi32(LoadTailI16(a2 + off));
    r20 = _mm256_add_epi32(r20, _mm256_madd_epi16(av2, b0));
    r21 = _mm256_add_epi32(r21, _mm256_madd_epi16(av2, b1));
    const __m256i av3 = _mm256_set1_epi32(LoadTailI16(a3 + off));
    r30 = _mm256_add_epi32(r30, _mm256_madd_epi16(av3, b0));
    r31 = _mm256_add_epi32(r31, _mm256_madd_epi16(av3, b1));
  }

  c00 = r00;
  c01 = r01;
  c10 = r10;
  c11 = r11;
  c20 = r20;
  c21 = r21;
  c30 = r30;
  c31 = r31;
}

LC0_FORCEINLINE void Microkernel2x16Int16(const int16_t* input_base,
                                          size_t row_stride,
                                          const int16_t* weights_ptr,
                                          size_t k_full, size_t k_rem,
                                          __m256i& c00, __m256i& c01,
                                          __m256i& c10, __m256i& c11) {
  const int16_t* a0 = input_base;
  const int16_t* a1 = input_base + row_stride;
  __m256i r00 = c00, r01 = c01;
  __m256i r10 = c10, r11 = c11;

  for (size_t k_group = 0; k_group < k_full; ++k_group) {
    const size_t off = k_group * 2;
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 16));
    const __m256i av0 = _mm256_set1_epi32(LoadU32I16(a0 + off));
    r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(av0, b0));
    r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(av0, b1));
    const __m256i av1 = _mm256_set1_epi32(LoadU32I16(a1 + off));
    r10 = _mm256_add_epi32(r10, _mm256_madd_epi16(av1, b0));
    r11 = _mm256_add_epi32(r11, _mm256_madd_epi16(av1, b1));
    weights_ptr += 32;
  }
  if (k_rem > 0) {
    const size_t off = k_full * 2;
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 16));
    const __m256i av0 = _mm256_set1_epi32(LoadTailI16(a0 + off));
    r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(av0, b0));
    r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(av0, b1));
    const __m256i av1 = _mm256_set1_epi32(LoadTailI16(a1 + off));
    r10 = _mm256_add_epi32(r10, _mm256_madd_epi16(av1, b0));
    r11 = _mm256_add_epi32(r11, _mm256_madd_epi16(av1, b1));
  }

  c00 = r00;
  c01 = r01;
  c10 = r10;
  c11 = r11;
}

LC0_FORCEINLINE void Microkernel1x16Int16(const int16_t* a0,
                                          const int16_t* weights_ptr,
                                          size_t k_full, size_t k_rem,
                                          __m256i& c00, __m256i& c01) {
  __m256i r00 = c00, r01 = c01;

  for (size_t k_group = 0; k_group < k_full; ++k_group) {
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 16));
    const __m256i av = _mm256_set1_epi32(LoadU32I16(a0 + k_group * 2));
    r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(av, b0));
    r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(av, b1));
    weights_ptr += 32;
  }
  if (k_rem > 0) {
    const __m256i b0 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr));
    const __m256i b1 =
        _mm256_load_si256(reinterpret_cast<const __m256i*>(weights_ptr + 16));
    const __m256i av = _mm256_set1_epi32(LoadTailI16(a0 + k_full * 2));
    r00 = _mm256_add_epi32(r00, _mm256_madd_epi16(av, b0));
    r01 = _mm256_add_epi32(r01, _mm256_madd_epi16(av, b1));
  }

  c00 = r00;
  c01 = r01;
}

inline void LoadStaticEpilogueVectors(const float* output_scales,
                                      const int32_t* zero_point_corrections,
                                      const float* biases, size_t n_offset,
                                      size_t n_remaining, bool full_n,
                                      __m256i& zp0, __m256i& zp1, __m256& s0,
                                      __m256& s1, __m256& b0, __m256& b1) {
  if (full_n) {
    zp0 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(zero_point_corrections + n_offset));
    zp1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
        zero_point_corrections + n_offset + 8));
    s0 = _mm256_loadu_ps(output_scales + n_offset);
    s1 = _mm256_loadu_ps(output_scales + n_offset + 8);
    b0 = biases ? _mm256_loadu_ps(biases + n_offset) : _mm256_setzero_ps();
    b1 = biases ? _mm256_loadu_ps(biases + n_offset + 8) : _mm256_setzero_ps();
  } else {
    LoadPartial16I32(zero_point_corrections + n_offset, n_remaining, zp0, zp1);
    LoadPartial16F32(output_scales + n_offset, n_remaining, s0, s1);
    if (biases) {
      LoadPartial16F32(biases + n_offset, n_remaining, b0, b1);
    } else {
      b0 = _mm256_setzero_ps();
      b1 = _mm256_setzero_ps();
    }
  }
}

template <ActivationFunction Act, bool QuantizeOut>
inline void WriteGemmRowStaticI16(
    size_t row, size_t n_offset, size_t n_remaining, bool full_n,
    size_t outputs, __m256i acc0, __m256i acc1, __m256i zp_corr0,
    __m256i zp_corr1, __m256 scale0, __m256 scale1, __m256 bias0, __m256 bias1,
    ActivationFunction runtime_activation, float* output,
    float out_inverse_scale, float out_zero_point, int16_t* quantized_output) {
  __m256 v0 = _mm256_fmadd_ps(
      _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0, zp_corr0)), scale0, bias0);
  __m256 v1 = _mm256_fmadd_ps(
      _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1, zp_corr1)), scale1, bias1);
  ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
  if constexpr (QuantizeOut) {
    const __m256 out_inv_scale_vec = _mm256_set1_ps(out_inverse_scale);
    const __m256 out_zp_vec = _mm256_set1_ps(out_zero_point);
    int16_t* dst = quantized_output + row * outputs + n_offset;
    if (full_n) {
      QuantizeStore16I16(dst, v0, v1, out_inv_scale_vec, out_zp_vec);
    } else {
      QuantizeStorePartialI16(dst, n_remaining, v0, v1, out_inv_scale_vec,
                              out_zp_vec);
    }
  } else {
    (void)out_inverse_scale;
    (void)out_zero_point;
    (void)quantized_output;
    float* dst = output + row * outputs + n_offset;
    if (full_n) {
      _mm256_storeu_ps(dst, v0);
      _mm256_storeu_ps(dst + 8, v1);
    } else {
      StorePartial16F32(dst, n_remaining, v0, v1);
    }
  }
}

template <ActivationFunction Act, bool QuantizeOut>
void GemmEpilogueAvx2I16Impl(
    size_t row_begin, size_t row_end, size_t outputs, size_t inputs,
    const int16_t* quantized_input, const int16_t* packed_weights,
    const float* output_scales, const int32_t* zero_point_corrections,
    const float* biases, ActivationFunction runtime_activation, float* output,
    float out_inverse_scale, float out_zero_point, int16_t* quantized_output) {
  const size_t k_full = inputs / 2;
  const size_t k_rem = inputs & 1;
  const size_t k_groups = (inputs + 1) / 2;
  const size_t n_blocks = (outputs + kNr - 1) / kNr;
  const size_t weights_block_stride = k_groups * 32;

  constexpr size_t kMc = 64;
  constexpr size_t kNBlockChunk = 8;

  for (size_t block_base = 0; block_base < n_blocks;
       block_base += kNBlockChunk) {
    const size_t block_end = MinSize(n_blocks, block_base + kNBlockChunk);
    for (size_t row_tile = row_begin; row_tile < row_end; row_tile += kMc) {
      const size_t row_tile_end = MinSize(row_end, row_tile + kMc);
      for (size_t n_block = block_base; n_block < block_end; ++n_block) {
        const size_t n_offset = n_block * kNr;
        const size_t n_remaining = outputs - n_offset;
        const bool full_n = (n_remaining >= kNr);
        const int16_t* weights_ptr =
            packed_weights + n_block * weights_block_stride;
        size_t row = row_tile;
        for (; row + 4 <= row_tile_end; row += 4) {
          __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
          __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
          __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
          __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
          Microkernel4x16Int16(quantized_input + row * inputs, inputs,
                               weights_ptr, k_full, k_rem, c00, c01, c10, c11,
                               c20, c21, c30, c31);
          __m256i zp0, zp1;
          __m256 s0, s1, b0, b1;
          LoadStaticEpilogueVectors(output_scales, zero_point_corrections,
                                    biases, n_offset, n_remaining, full_n, zp0,
                                    zp1, s0, s1, b0, b1);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row + 0, n_offset, n_remaining, full_n, outputs, c00, c01, zp0,
              zp1, s0, s1, b0, b1, runtime_activation, output,
              out_inverse_scale, out_zero_point, quantized_output);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row + 1, n_offset, n_remaining, full_n, outputs, c10, c11, zp0,
              zp1, s0, s1, b0, b1, runtime_activation, output,
              out_inverse_scale, out_zero_point, quantized_output);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row + 2, n_offset, n_remaining, full_n, outputs, c20, c21, zp0,
              zp1, s0, s1, b0, b1, runtime_activation, output,
              out_inverse_scale, out_zero_point, quantized_output);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row + 3, n_offset, n_remaining, full_n, outputs, c30, c31, zp0,
              zp1, s0, s1, b0, b1, runtime_activation, output,
              out_inverse_scale, out_zero_point, quantized_output);
        }
        if (row + 2 <= row_tile_end) {
          __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
          __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
          Microkernel2x16Int16(quantized_input + row * inputs, inputs,
                               weights_ptr, k_full, k_rem, c00, c01, c10, c11);
          __m256i zp0, zp1;
          __m256 s0, s1, b0, b1;
          LoadStaticEpilogueVectors(output_scales, zero_point_corrections,
                                    biases, n_offset, n_remaining, full_n, zp0,
                                    zp1, s0, s1, b0, b1);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row + 0, n_offset, n_remaining, full_n, outputs, c00, c01, zp0,
              zp1, s0, s1, b0, b1, runtime_activation, output,
              out_inverse_scale, out_zero_point, quantized_output);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row + 1, n_offset, n_remaining, full_n, outputs, c10, c11, zp0,
              zp1, s0, s1, b0, b1, runtime_activation, output,
              out_inverse_scale, out_zero_point, quantized_output);
          row += 2;
        }
        if (row < row_tile_end) {
          __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
          Microkernel1x16Int16(quantized_input + row * inputs, weights_ptr,
                               k_full, k_rem, c00, c01);
          __m256i zp0, zp1;
          __m256 s0, s1, b0, b1;
          LoadStaticEpilogueVectors(output_scales, zero_point_corrections,
                                    biases, n_offset, n_remaining, full_n, zp0,
                                    zp1, s0, s1, b0, b1);
          WriteGemmRowStaticI16<Act, QuantizeOut>(
              row, n_offset, n_remaining, full_n, outputs, c00, c01, zp0, zp1,
              s0, s1, b0, b1, runtime_activation, output, out_inverse_scale,
              out_zero_point, quantized_output);
        }
      }
    }
  }
}

inline void LoadDynamicEpilogueVectors(const float* weight_scales,
                                       const float* weight_sum_scaled,
                                       const float* biases, size_t n_offset,
                                       size_t n_remaining, bool full_n,
                                       __m256& ws0, __m256& ws1, __m256& wsum0,
                                       __m256& wsum1, __m256& b0, __m256& b1) {
  if (full_n) {
    ws0 = _mm256_loadu_ps(weight_scales + n_offset);
    ws1 = _mm256_loadu_ps(weight_scales + n_offset + 8);
    wsum0 = _mm256_loadu_ps(weight_sum_scaled + n_offset);
    wsum1 = _mm256_loadu_ps(weight_sum_scaled + n_offset + 8);
    b0 = biases ? _mm256_loadu_ps(biases + n_offset) : _mm256_setzero_ps();
    b1 = biases ? _mm256_loadu_ps(biases + n_offset + 8) : _mm256_setzero_ps();
  } else {
    LoadPartial16F32(weight_scales + n_offset, n_remaining, ws0, ws1);
    LoadPartial16F32(weight_sum_scaled + n_offset, n_remaining, wsum0, wsum1);
    if (biases) {
      LoadPartial16F32(biases + n_offset, n_remaining, b0, b1);
    } else {
      b0 = _mm256_setzero_ps();
      b1 = _mm256_setzero_ps();
    }
  }
}

template <ActivationFunction Act>
inline void WriteDynamicRowI16(size_t row, size_t n_offset, size_t n_remaining,
                               bool full_n, size_t outputs, __m256i acc0,
                               __m256i acc1, const float* row_scales,
                               const float* row_mins, __m256 ws0, __m256 ws1,
                               __m256 wsum0, __m256 wsum1, __m256 bias0,
                               __m256 bias1,
                               ActivationFunction runtime_activation,
                               float* output) {
  const __m256 rs = _mm256_set1_ps(row_scales[row]);
  const __m256 rm = _mm256_set1_ps(row_mins[row]);
  __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(rs, ws0),
                              _mm256_fmadd_ps(rm, wsum0, bias0));
  __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(rs, ws1),
                              _mm256_fmadd_ps(rm, wsum1, bias1));
  ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
  float* dst = output + row * outputs + n_offset;
  if (full_n) {
    _mm256_storeu_ps(dst, v0);
    _mm256_storeu_ps(dst + 8, v1);
  } else {
    StorePartial16F32(dst, n_remaining, v0, v1);
  }
}

template <ActivationFunction Act>
void GemmDynamicEpilogueAvx2I16Impl(
    size_t row_begin, size_t row_end, size_t n_block_begin, size_t n_block_end,
    size_t outputs, size_t inputs, const int16_t* quantized_input,
    const float* row_scales, const float* row_mins,
    const int16_t* packed_weights, const float* weight_scales,
    const float* weight_sum_scaled, const float* biases,
    ActivationFunction runtime_activation, float* output) {
  const size_t k_full = inputs / 2;
  const size_t k_rem = inputs & 1;
  const size_t k_groups = (inputs + 1) / 2;
  const size_t weights_block_stride = k_groups * 32;

  constexpr size_t kMc = 64;
  constexpr size_t kNBlockChunk = 8;

  for (size_t block_base = n_block_begin; block_base < n_block_end;
       block_base += kNBlockChunk) {
    const size_t block_end = MinSize(n_block_end, block_base + kNBlockChunk);
    for (size_t row_tile = row_begin; row_tile < row_end; row_tile += kMc) {
      const size_t row_tile_end = MinSize(row_end, row_tile + kMc);
      for (size_t n_block = block_base; n_block < block_end; ++n_block) {
        const size_t n_offset = n_block * kNr;
        const size_t n_remaining = outputs - n_offset;
        const bool full_n = (n_remaining >= kNr);
        const int16_t* weights_ptr =
            packed_weights + n_block * weights_block_stride;
        size_t row = row_tile;
        for (; row + 4 <= row_tile_end; row += 4) {
          __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
          __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
          __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
          __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
          Microkernel4x16Int16(quantized_input + row * inputs, inputs,
                               weights_ptr, k_full, k_rem, c00, c01, c10, c11,
                               c20, c21, c30, c31);
          __m256 ws0, ws1, wsum0, wsum1, b0, b1;
          LoadDynamicEpilogueVectors(weight_scales, weight_sum_scaled, biases,
                                     n_offset, n_remaining, full_n, ws0, ws1,
                                     wsum0, wsum1, b0, b1);
          WriteDynamicRowI16<Act>(row + 0, n_offset, n_remaining, full_n,
                                  outputs, c00, c01, row_scales, row_mins, ws0,
                                  ws1, wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
          WriteDynamicRowI16<Act>(row + 1, n_offset, n_remaining, full_n,
                                  outputs, c10, c11, row_scales, row_mins, ws0,
                                  ws1, wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
          WriteDynamicRowI16<Act>(row + 2, n_offset, n_remaining, full_n,
                                  outputs, c20, c21, row_scales, row_mins, ws0,
                                  ws1, wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
          WriteDynamicRowI16<Act>(row + 3, n_offset, n_remaining, full_n,
                                  outputs, c30, c31, row_scales, row_mins, ws0,
                                  ws1, wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
        }
        if (row + 2 <= row_tile_end) {
          __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
          __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
          Microkernel2x16Int16(quantized_input + row * inputs, inputs,
                               weights_ptr, k_full, k_rem, c00, c01, c10, c11);
          __m256 ws0, ws1, wsum0, wsum1, b0, b1;
          LoadDynamicEpilogueVectors(weight_scales, weight_sum_scaled, biases,
                                     n_offset, n_remaining, full_n, ws0, ws1,
                                     wsum0, wsum1, b0, b1);
          WriteDynamicRowI16<Act>(row + 0, n_offset, n_remaining, full_n,
                                  outputs, c00, c01, row_scales, row_mins, ws0,
                                  ws1, wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
          WriteDynamicRowI16<Act>(row + 1, n_offset, n_remaining, full_n,
                                  outputs, c10, c11, row_scales, row_mins, ws0,
                                  ws1, wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
          row += 2;
        }
        if (row < row_tile_end) {
          __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
          Microkernel1x16Int16(quantized_input + row * inputs, weights_ptr,
                               k_full, k_rem, c00, c01);
          __m256 ws0, ws1, wsum0, wsum1, b0, b1;
          LoadDynamicEpilogueVectors(weight_scales, weight_sum_scaled, biases,
                                     n_offset, n_remaining, full_n, ws0, ws1,
                                     wsum0, wsum1, b0, b1);
          WriteDynamicRowI16<Act>(row, n_offset, n_remaining, full_n, outputs,
                                  c00, c01, row_scales, row_mins, ws0, ws1,
                                  wsum0, wsum1, b0, b1, runtime_activation,
                                  output);
        }
      }
    }
  }
}

inline void FillSquareZpI16(int16_t* dst, size_t channels,
                            size_t padded_channels, int16_t zp) {
  const __m256i zp_v = _mm256_set1_epi16(zp);
  size_t c = 0;
  for (; c + 16 <= channels; c += 16) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), zp_v);
  }
  for (; c < channels; ++c) dst[c] = zp;
  for (; c < padded_channels; ++c) dst[c] = 0;
}

inline void FillPadBorderI16(int16_t* pad, size_t channels,
                             size_t padded_channels, uint8_t zero_point) {
  const int16_t zp = static_cast<int16_t>(zero_point);
  FillSquareZpI16(pad, channels, padded_channels, zp);
  const size_t sq_bytes = padded_channels * sizeof(int16_t);
  for (size_t x = 1; x < kPadSize; ++x) {
    std::memcpy(pad + x * padded_channels, pad, sq_bytes);
  }
  int16_t* bottom_row = pad + (kPadSize - 1) * kPadSize * padded_channels;
  std::memcpy(bottom_row, pad, kPadSize * sq_bytes);
  for (size_t y = 1; y <= kBoardSize; ++y) {
    int16_t* row = pad + y * kPadSize * padded_channels;
    std::memcpy(row, pad, sq_bytes);
    std::memcpy(row + (kPadSize - 1) * padded_channels, pad, sq_bytes);
  }
}

inline void QuantizeBoardToPadI16(size_t channels, size_t padded_channels,
                                  const float* input_nhwc, float inverse_scale,
                                  uint8_t zero_point, int16_t* pad) {
  FillPadBorderI16(pad, channels, padded_channels, zero_point);
  const float zero_point_f = static_cast<float>(zero_point);
  if (padded_channels == channels) {
    for (size_t y = 0; y < kBoardSize; ++y) {
      QuantizeToInt16Avx2(kBoardSize * channels,
                          input_nhwc + y * kBoardSize * channels, inverse_scale,
                          zero_point_f,
                          pad + ((y + 1) * kPadSize + 1) * padded_channels);
    }
  } else {
    for (size_t y = 0; y < kBoardSize; ++y) {
      for (size_t x = 0; x < kBoardSize; ++x) {
        int16_t* dst = pad + ((y + 1) * kPadSize + (x + 1)) * padded_channels;
        QuantizeToInt16Avx2(channels,
                            input_nhwc + (y * kBoardSize + x) * channels,
                            inverse_scale, zero_point_f, dst);
        for (size_t c = channels; c < padded_channels; ++c) dst[c] = 0;
      }
    }
  }
}

// Tap-outer 3x3 accumulation keeps one tap's weights (e.g. 6 KB for C=192)
// and the 4 KB board accumulator tile hot in L1d with zero register spills.
void AccumulateConv3x3BlockI16(const int16_t* pad, size_t padded_channels,
                               const int16_t* weights_block,
                               size_t channel_groups, int32_t* acc_board) {
  const size_t tap_stride = channel_groups * 32;
  for (size_t dy = 0; dy < 3; ++dy) {
    for (size_t dx = 0; dx < 3; ++dx) {
      const size_t tap = dy * 3 + dx;
      const int16_t* w_tap = weights_block + tap * tap_stride;
      for (size_t y = 0; y < kBoardSize; ++y) {
        const int16_t* tap_row =
            pad + ((y + dy) * kPadSize + dx) * padded_channels;
        for (size_t x0 = 0; x0 < kBoardSize; x0 += 4) {
          int32_t* acc_ptr = acc_board + (y * kBoardSize + x0) * kNr;
          __m256i c00, c01, c10, c11, c20, c21, c30, c31;
          if (tap == 0) {
            c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 =
                _mm256_setzero_si256();
          } else {
            c00 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 0));
            c01 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 8));
            c10 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 16));
            c11 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 24));
            c20 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 32));
            c21 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 40));
            c30 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 48));
            c31 = _mm256_load_si256(
                reinterpret_cast<const __m256i*>(acc_ptr + 56));
          }
          Microkernel4x16Int16(tap_row + x0 * padded_channels, padded_channels,
                               w_tap, channel_groups, 0, c00, c01, c10, c11,
                               c20, c21, c30, c31);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 0), c00);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 8), c01);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 16), c10);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 24), c11);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 32), c20);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 40), c21);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 48), c30);
          _mm256_store_si256(reinterpret_cast<__m256i*>(acc_ptr + 56), c31);
        }
      }
    }
  }
}

inline float DotProductAvx2(const float* a, const float* b, size_t count) {
  __m256 sum0 = _mm256_setzero_ps();
  __m256 sum1 = _mm256_setzero_ps();
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    sum0 =
        _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
    sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                           _mm256_loadu_ps(b + i + 8), sum1);
  }
  for (; i + 8 <= count; i += 8) {
    sum0 =
        _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum0);
  }
  const size_t rem = count - i;
  if (rem) {
    sum0 = _mm256_fmadd_ps(LoadPartialPsAvx2(a + i, rem),
                           LoadPartialPsAvx2(b + i, rem), sum0);
  }
  return HsumPsAvx2(_mm256_add_ps(sum0, sum1));
}

template <ActivationFunction Act>
inline void ComputeSeFcAvx2(size_t channels, const ResidualSeParams& se,
                            ActivationFunction runtime_activation,
                            const Conv3x3ScratchView& scratch) {
  const float* avg_pool = scratch.avg_pool;
  float* fc1 = scratch.se_fc1;
  float* fc2 = scratch.se_fc2;
  const size_t se_fc = se.se_fc_outputs;

  if (se.w1_t != nullptr && se.w2_t != nullptr) {
    // FC1: avg_pool[channels] * w1_t[channels][se_fc] + b1[se_fc] -> act
    size_t o = 0;
    for (; o + 8 <= se_fc; o += 8) {
      _mm256_storeu_ps(fc1 + o, _mm256_loadu_ps(se.b1 + o));
    }
    for (; o < se_fc; ++o) fc1[o] = se.b1[o];

    for (size_t c = 0; c < channels; ++c) {
      const __m256 av = _mm256_set1_ps(avg_pool[c]);
      const float* w_row = se.w1_t + c * se_fc;
      size_t k = 0;
      for (; k + 16 <= se_fc; k += 16) {
        _mm256_storeu_ps(fc1 + k,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + k),
                                         _mm256_loadu_ps(fc1 + k)));
        _mm256_storeu_ps(fc1 + k + 8,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + k + 8),
                                         _mm256_loadu_ps(fc1 + k + 8)));
      }
      for (; k + 8 <= se_fc; k += 8) {
        _mm256_storeu_ps(fc1 + k,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + k),
                                         _mm256_loadu_ps(fc1 + k)));
      }
      for (; k < se_fc; ++k) {
        fc1[k] += avg_pool[c] * w_row[k];
      }
    }

    o = 0;
    for (; o + 16 <= se_fc; o += 16) {
      __m256 v0 = _mm256_loadu_ps(fc1 + o);
      __m256 v1 = _mm256_loadu_ps(fc1 + o + 8);
      ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
      _mm256_storeu_ps(fc1 + o, v0);
      _mm256_storeu_ps(fc1 + o + 8, v1);
    }
    for (; o + 8 <= se_fc; o += 8) {
      _mm256_storeu_ps(fc1 + o,
                       ApplyActivationStaticAvx2<Act>(_mm256_loadu_ps(fc1 + o),
                                                      runtime_activation));
    }
    for (; o < se_fc; ++o) fc1[o] = Activate(fc1[o], runtime_activation);

    // FC2: fc1[se_fc] * w2_t[se_fc][2 * channels] + b2[2 * channels]
    const size_t fc2_out = 2 * channels;
    o = 0;
    for (; o + 8 <= fc2_out; o += 8) {
      _mm256_storeu_ps(fc2 + o, _mm256_loadu_ps(se.b2 + o));
    }
    for (; o < fc2_out; ++o) fc2[o] = se.b2[o];

    for (size_t k = 0; k < se_fc; ++k) {
      const __m256 av = _mm256_set1_ps(fc1[k]);
      const float* w_row = se.w2_t + k * fc2_out;
      size_t j = 0;
      for (; j + 32 <= fc2_out; j += 32) {
        _mm256_storeu_ps(fc2 + j + 0,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + j + 0),
                                         _mm256_loadu_ps(fc2 + j + 0)));
        _mm256_storeu_ps(fc2 + j + 8,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + j + 8),
                                         _mm256_loadu_ps(fc2 + j + 8)));
        _mm256_storeu_ps(fc2 + j + 16,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + j + 16),
                                         _mm256_loadu_ps(fc2 + j + 16)));
        _mm256_storeu_ps(fc2 + j + 24,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + j + 24),
                                         _mm256_loadu_ps(fc2 + j + 24)));
      }
      for (; j + 8 <= fc2_out; j += 8) {
        _mm256_storeu_ps(fc2 + j,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(w_row + j),
                                         _mm256_loadu_ps(fc2 + j)));
      }
      for (; j < fc2_out; ++j) {
        fc2[j] += fc1[k] * w_row[j];
      }
    }
  } else {
    for (size_t o = 0; o < se_fc; ++o) {
      fc1[o] = Activate(
          DotProductAvx2(se.w1 + o * channels, avg_pool, channels) + se.b1[o],
          runtime_activation);
    }
    for (size_t o = 0; o < 2 * channels; ++o) {
      fc2[o] = DotProductAvx2(se.w2 + o * se_fc, fc1, se_fc) + se.b2[o];
    }
  }

  size_t c_sig = 0;
  for (; c_sig + 8 <= channels; c_sig += 8) {
    _mm256_storeu_ps(fc2 + c_sig, SigmoidPsAvx2(_mm256_loadu_ps(fc2 + c_sig)));
  }
  const size_t rem = channels - c_sig;
  if (rem) {
    StorePartialPsAvx2(fc2 + c_sig,
                       SigmoidPsAvx2(LoadPartialPsAvx2(fc2 + c_sig, rem)), rem);
  }
}

template <ActivationFunction Act>
void ResidualBlockBoardAvx2I16Impl(
    size_t channels, float* board_io, const int16_t* conv1_packed_weights,
    const float* conv1_output_scales,
    const int32_t* conv1_zero_point_corrections, const float* conv1_biases,
    float conv1_inverse_scale, uint8_t conv1_zero_point,
    const int16_t* conv2_packed_weights, const float* conv2_output_scales,
    const int32_t* conv2_zero_point_corrections, const float* conv2_biases,
    float conv2_inverse_scale, uint8_t conv2_zero_point,
    ActivationFunction runtime_activation, const ResidualSeParams& se,
    const Conv3x3ScratchView& scratch) {
  const size_t channel_groups = (channels + 1) / 2;
  const size_t padded_channels = channel_groups * 2;
  const size_t n_blocks = (channels + kNr - 1) / kNr;
  const size_t tap_stride = channel_groups * 32;

  int16_t* pad1 = scratch.pad1_i16;
  int16_t* pad2 = scratch.pad2_i16;

  QuantizeBoardToPadI16(channels, padded_channels, board_io,
                        conv1_inverse_scale, conv1_zero_point, pad1);
  FillPadBorderI16(pad2, channels, padded_channels, conv2_zero_point);
  if (padded_channels != channels) {
    for (size_t y = 1; y <= kBoardSize; ++y) {
      for (size_t x = 1; x <= kBoardSize; ++x) {
        int16_t* row = pad2 + (y * kPadSize + x) * padded_channels;
        for (size_t c = channels; c < padded_channels; ++c) row[c] = 0;
      }
    }
  }

  const __m256 conv2_inv_vec = _mm256_set1_ps(conv2_inverse_scale);
  const __m256 conv2_zp_vec =
      _mm256_set1_ps(static_cast<float>(conv2_zero_point));
  alignas(32) int32_t acc_board[kSquares * kNr];

  // Conv1 with fused bias + activation + requantize into pad2.
  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * kNr;
    const size_t n_remaining = channels - n_offset;
    const bool full_n = (n_remaining >= kNr);
    const int16_t* weights_block =
        conv1_packed_weights + n_block * 9 * tap_stride;
    AccumulateConv3x3BlockI16(pad1, padded_channels, weights_block,
                              channel_groups, acc_board);

    __m256i zp0, zp1;
    __m256 s0, s1, b0, b1;
    LoadStaticEpilogueVectors(conv1_output_scales, conv1_zero_point_corrections,
                              conv1_biases, n_offset, n_remaining, full_n, zp0,
                              zp1, s0, s1, b0, b1);

    for (size_t y = 0; y < kBoardSize; ++y) {
      int16_t* dst_row =
          pad2 + ((y + 1) * kPadSize + 1) * padded_channels + n_offset;
      const int32_t* acc_row = acc_board + y * kBoardSize * kNr;
      for (size_t x = 0; x < kBoardSize; ++x) {
        const __m256i a0 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(acc_row + x * kNr));
        const __m256i a1 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(acc_row + x * kNr + 8));
        __m256 v0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, zp0)), s0, b0);
        __m256 v1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(a1, zp1)), s1, b1);
        ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
        int16_t* dst = dst_row + x * padded_channels;
        if (full_n) {
          QuantizeStore16I16(dst, v0, v1, conv2_inv_vec, conv2_zp_vec);
        } else {
          QuantizeStorePartialI16(dst, n_remaining, v0, v1, conv2_inv_vec,
                                  conv2_zp_vec);
        }
      }
    }
  }

  // Conv2 with optional fused SE unit.
  if (se.has_se) {
    float* conv2_output = scratch.conv2_output;
    float* avg_pool = scratch.avg_pool;
    const __m256 inv64 = _mm256_set1_ps(1.0f / 64.0f);

    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * kNr;
      const size_t n_remaining = channels - n_offset;
      const bool full_n = (n_remaining >= kNr);
      const int16_t* weights_block =
          conv2_packed_weights + n_block * 9 * tap_stride;
      AccumulateConv3x3BlockI16(pad2, padded_channels, weights_block,
                                channel_groups, acc_board);

      __m256i zp0, zp1;
      __m256 s0, s1, b0, b1;
      LoadStaticEpilogueVectors(
          conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
          n_offset, n_remaining, full_n, zp0, zp1, s0, s1, b0, b1);
      __m256 pool0 = _mm256_setzero_ps();
      __m256 pool1 = _mm256_setzero_ps();

      for (size_t sq = 0; sq < kSquares; ++sq) {
        const __m256i a0 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(acc_board + sq * kNr));
        const __m256i a1 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(acc_board + sq * kNr + 8));
        __m256 v0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(a0, zp0)), s0, b0);
        __m256 v1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(_mm256_sub_epi32(a1, zp1)), s1, b1);
        float* dst = conv2_output + sq * channels + n_offset;
        if (full_n) {
          _mm256_storeu_ps(dst, v0);
          _mm256_storeu_ps(dst + 8, v1);
        } else {
          StorePartial16F32(dst, n_remaining, v0, v1);
        }
        pool0 = _mm256_add_ps(pool0, v0);
        pool1 = _mm256_add_ps(pool1, v1);
      }
      pool0 = _mm256_mul_ps(pool0, inv64);
      pool1 = _mm256_mul_ps(pool1, inv64);
      if (full_n) {
        _mm256_storeu_ps(avg_pool + n_offset, pool0);
        _mm256_storeu_ps(avg_pool + n_offset + 8, pool1);
      } else {
        StorePartial16F32(avg_pool + n_offset, n_remaining, pool0, pool1);
      }
    }

    ComputeSeFcAvx2<Act>(channels, se, runtime_activation, scratch);

    const float* gamma = scratch.se_fc2;
    const float* beta = scratch.se_fc2 + channels;
    for (size_t square = 0; square < kSquares; ++square) {
      const float* in_row = conv2_output + square * channels;
      float* io_row = board_io + square * channels;
      size_t c = 0;
      for (; c + 16 <= channels; c += 16) {
        __m256 v0 = _mm256_fmadd_ps(_mm256_loadu_ps(gamma + c),
                                    _mm256_loadu_ps(in_row + c),
                                    _mm256_add_ps(_mm256_loadu_ps(io_row + c),
                                                  _mm256_loadu_ps(beta + c)));
        __m256 v1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(gamma + c + 8), _mm256_loadu_ps(in_row + c + 8),
            _mm256_add_ps(_mm256_loadu_ps(io_row + c + 8),
                          _mm256_loadu_ps(beta + c + 8)));
        ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
        _mm256_storeu_ps(io_row + c, v0);
        _mm256_storeu_ps(io_row + c + 8, v1);
      }
      for (; c + 8 <= channels; c += 8) {
        __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(gamma + c),
                                   _mm256_loadu_ps(in_row + c),
                                   _mm256_add_ps(_mm256_loadu_ps(io_row + c),
                                                 _mm256_loadu_ps(beta + c)));
        _mm256_storeu_ps(io_row + c,
                         ApplyActivationStaticAvx2<Act>(v, runtime_activation));
      }
      for (; c < channels; ++c) {
        io_row[c] = Activate(gamma[c] * in_row[c] + io_row[c] + beta[c],
                             runtime_activation);
      }
    }
  } else {
    for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
      const size_t n_offset = n_block * kNr;
      const size_t n_remaining = channels - n_offset;
      const bool full_n = (n_remaining >= kNr);
      const int16_t* weights_block =
          conv2_packed_weights + n_block * 9 * tap_stride;
      AccumulateConv3x3BlockI16(pad2, padded_channels, weights_block,
                                channel_groups, acc_board);

      __m256i zp0, zp1;
      __m256 s0, s1, b0, b1;
      LoadStaticEpilogueVectors(
          conv2_output_scales, conv2_zero_point_corrections, conv2_biases,
          n_offset, n_remaining, full_n, zp0, zp1, s0, s1, b0, b1);

      for (size_t sq = 0; sq < kSquares; ++sq) {
        const __m256i a0 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(acc_board + sq * kNr));
        const __m256i a1 = _mm256_load_si256(
            reinterpret_cast<const __m256i*>(acc_board + sq * kNr + 8));
        float* io = board_io + sq * channels + n_offset;
        __m256 skip0, skip1;
        if (full_n) {
          skip0 = _mm256_loadu_ps(io);
          skip1 = _mm256_loadu_ps(io + 8);
        } else {
          LoadPartial16F32(io, n_remaining, skip0, skip1);
        }
        __m256 v0 = _mm256_add_ps(
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0, zp0)), s0,
                            b0),
            skip0);
        __m256 v1 = _mm256_add_ps(
            _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a1, zp1)), s1,
                            b1),
            skip1);
        ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
        if (full_n) {
          _mm256_storeu_ps(io, v0);
          _mm256_storeu_ps(io + 8, v1);
        } else {
          StorePartial16F32(io, n_remaining, v0, v1);
        }
      }
    }
  }
}

inline void Transpose8x8(const float* source, size_t source_stride,
                         float* destination, size_t destination_stride) {
  __m256 r0 = _mm256_loadu_ps(source + 0 * source_stride);
  __m256 r1 = _mm256_loadu_ps(source + 1 * source_stride);
  __m256 r2 = _mm256_loadu_ps(source + 2 * source_stride);
  __m256 r3 = _mm256_loadu_ps(source + 3 * source_stride);
  __m256 r4 = _mm256_loadu_ps(source + 4 * source_stride);
  __m256 r5 = _mm256_loadu_ps(source + 5 * source_stride);
  __m256 r6 = _mm256_loadu_ps(source + 6 * source_stride);
  __m256 r7 = _mm256_loadu_ps(source + 7 * source_stride);

  __m256 t0 = _mm256_unpacklo_ps(r0, r1);
  __m256 t1 = _mm256_unpackhi_ps(r0, r1);
  __m256 t2 = _mm256_unpacklo_ps(r2, r3);
  __m256 t3 = _mm256_unpackhi_ps(r2, r3);
  __m256 t4 = _mm256_unpacklo_ps(r4, r5);
  __m256 t5 = _mm256_unpackhi_ps(r4, r5);
  __m256 t6 = _mm256_unpacklo_ps(r6, r7);
  __m256 t7 = _mm256_unpackhi_ps(r6, r7);

  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  _mm256_storeu_ps(destination + 0 * destination_stride,
                   _mm256_permute2f128_ps(s0, s4, 0x20));
  _mm256_storeu_ps(destination + 1 * destination_stride,
                   _mm256_permute2f128_ps(s1, s5, 0x20));
  _mm256_storeu_ps(destination + 2 * destination_stride,
                   _mm256_permute2f128_ps(s2, s6, 0x20));
  _mm256_storeu_ps(destination + 3 * destination_stride,
                   _mm256_permute2f128_ps(s3, s7, 0x20));
  _mm256_storeu_ps(destination + 4 * destination_stride,
                   _mm256_permute2f128_ps(s0, s4, 0x31));
  _mm256_storeu_ps(destination + 5 * destination_stride,
                   _mm256_permute2f128_ps(s1, s5, 0x31));
  _mm256_storeu_ps(destination + 6 * destination_stride,
                   _mm256_permute2f128_ps(s2, s6, 0x31));
  _mm256_storeu_ps(destination + 7 * destination_stride,
                   _mm256_permute2f128_ps(s3, s7, 0x31));
}

template <ActivationFunction Act>
inline void GemmFp32Rows4Avx2(size_t row, size_t col, size_t col_rem,
                              size_t outputs, size_t inputs, const float* input,
                              const float* weights_transposed,
                              const float* biases,
                              ActivationFunction runtime_activation,
                              float* output) {
  const bool full_n = (col_rem == 16);
  const float* a0 = input + (row + 0) * inputs;
  const float* a1 = input + (row + 1) * inputs;
  const float* a2 = input + (row + 2) * inputs;
  const float* a3 = input + (row + 3) * inputs;

  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();

  size_t k = 0;
  if (full_n) {
    for (; k + 2 <= inputs; k += 2) {
      const float* w0 = weights_transposed + k * outputs + col;
      const __m256 b00 = _mm256_loadu_ps(w0);
      const __m256 b01 = _mm256_loadu_ps(w0 + 8);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b00, c00);
      c01 = _mm256_fmadd_ps(av, b01, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b00, c10);
      c11 = _mm256_fmadd_ps(av, b01, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b00, c20);
      c21 = _mm256_fmadd_ps(av, b01, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b00, c30);
      c31 = _mm256_fmadd_ps(av, b01, c31);

      const float* w1 = w0 + outputs;
      const __m256 b10 = _mm256_loadu_ps(w1);
      const __m256 b11 = _mm256_loadu_ps(w1 + 8);
      av = _mm256_set1_ps(a0[k + 1]);
      c00 = _mm256_fmadd_ps(av, b10, c00);
      c01 = _mm256_fmadd_ps(av, b11, c01);
      av = _mm256_set1_ps(a1[k + 1]);
      c10 = _mm256_fmadd_ps(av, b10, c10);
      c11 = _mm256_fmadd_ps(av, b11, c11);
      av = _mm256_set1_ps(a2[k + 1]);
      c20 = _mm256_fmadd_ps(av, b10, c20);
      c21 = _mm256_fmadd_ps(av, b11, c21);
      av = _mm256_set1_ps(a3[k + 1]);
      c30 = _mm256_fmadd_ps(av, b10, c30);
      c31 = _mm256_fmadd_ps(av, b11, c31);
    }
    if (k < inputs) {
      const float* w = weights_transposed + k * outputs + col;
      const __m256 b0 = _mm256_loadu_ps(w);
      const __m256 b1 = _mm256_loadu_ps(w + 8);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b0, c00);
      c01 = _mm256_fmadd_ps(av, b1, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b0, c10);
      c11 = _mm256_fmadd_ps(av, b1, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b0, c20);
      c21 = _mm256_fmadd_ps(av, b1, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b0, c30);
      c31 = _mm256_fmadd_ps(av, b1, c31);
    }
  } else {
    for (; k < inputs; ++k) {
      __m256 b0, b1;
      LoadPartial16F32(weights_transposed + k * outputs + col, col_rem, b0, b1);
      __m256 av;
      av = _mm256_set1_ps(a0[k]);
      c00 = _mm256_fmadd_ps(av, b0, c00);
      c01 = _mm256_fmadd_ps(av, b1, c01);
      av = _mm256_set1_ps(a1[k]);
      c10 = _mm256_fmadd_ps(av, b0, c10);
      c11 = _mm256_fmadd_ps(av, b1, c11);
      av = _mm256_set1_ps(a2[k]);
      c20 = _mm256_fmadd_ps(av, b0, c20);
      c21 = _mm256_fmadd_ps(av, b1, c21);
      av = _mm256_set1_ps(a3[k]);
      c30 = _mm256_fmadd_ps(av, b0, c30);
      c31 = _mm256_fmadd_ps(av, b1, c31);
    }
  }

  __m256 bias0, bias1;
  if (biases) {
    if (full_n) {
      bias0 = _mm256_loadu_ps(biases + col);
      bias1 = _mm256_loadu_ps(biases + col + 8);
    } else {
      LoadPartial16F32(biases + col, col_rem, bias0, bias1);
    }
  } else {
    bias0 = _mm256_setzero_ps();
    bias1 = _mm256_setzero_ps();
  }

  for (size_t r = 0; r < 4; ++r) {
    __m256 v0 = _mm256_add_ps(
        r == 0 ? c00 : (r == 1 ? c10 : (r == 2 ? c20 : c30)), bias0);
    __m256 v1 = _mm256_add_ps(
        r == 0 ? c01 : (r == 1 ? c11 : (r == 2 ? c21 : c31)), bias1);
    ApplyActivationPairAvx2<Act>(v0, v1, runtime_activation);
    float* dst = output + (row + r) * outputs + col;
    if (full_n) {
      _mm256_storeu_ps(dst, v0);
      _mm256_storeu_ps(dst + 8, v1);
    } else {
      StorePartial16F32(dst, col_rem, v0, v1);
    }
  }
}

template <ActivationFunction Act>
inline void GemmFp32Rows1Avx2(size_t row, size_t col, size_t col_rem,
                              size_t outputs, size_t inputs, const float* input,
                              const float* weights_transposed,
                              const float* biases,
                              ActivationFunction runtime_activation,
                              float* output) {
  const bool full_n = (col_rem == 16);
  const float* a0 = input + row * inputs;
  __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
  size_t k = 0;
  if (full_n) {
    for (; k + 2 <= inputs; k += 2) {
      const float* w0 = weights_transposed + k * outputs + col;
      const float* w1 = w0 + outputs;
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0), c0);
      c1 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0 + 8), c1);
      const __m256 av1 = _mm256_set1_ps(a0[k + 1]);
      c0 = _mm256_fmadd_ps(av1, _mm256_loadu_ps(w1), c0);
      c1 = _mm256_fmadd_ps(av1, _mm256_loadu_ps(w1 + 8), c1);
    }
    if (k < inputs) {
      const float* w0 = weights_transposed + k * outputs + col;
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0), c0);
      c1 = _mm256_fmadd_ps(av0, _mm256_loadu_ps(w0 + 8), c1);
    }
  } else {
    for (; k < inputs; ++k) {
      __m256 b0, b1;
      LoadPartial16F32(weights_transposed + k * outputs + col, col_rem, b0, b1);
      const __m256 av0 = _mm256_set1_ps(a0[k]);
      c0 = _mm256_fmadd_ps(av0, b0, c0);
      c1 = _mm256_fmadd_ps(av0, b1, c1);
    }
  }
  __m256 bias0, bias1;
  if (biases) {
    if (full_n) {
      bias0 = _mm256_loadu_ps(biases + col);
      bias1 = _mm256_loadu_ps(biases + col + 8);
    } else {
      LoadPartial16F32(biases + col, col_rem, bias0, bias1);
    }
  } else {
    bias0 = _mm256_setzero_ps();
    bias1 = _mm256_setzero_ps();
  }
  c0 = _mm256_add_ps(c0, bias0);
  c1 = _mm256_add_ps(c1, bias1);
  ApplyActivationPairAvx2<Act>(c0, c1, runtime_activation);
  float* dst = output + row * outputs + col;
  if (full_n) {
    _mm256_storeu_ps(dst, c0);
    _mm256_storeu_ps(dst + 8, c1);
  } else {
    StorePartial16F32(dst, col_rem, c0, c1);
  }
}

template <ActivationFunction Act>
void GemmFp32Avx2Impl(size_t row_begin, size_t row_end, size_t col_begin,
                      size_t col_end, size_t outputs, size_t inputs,
                      const float* input, const float* weights_transposed,
                      const float* biases,
                      ActivationFunction runtime_activation, float* output) {
  for (size_t col = col_begin; col < col_end; col += 16) {
    const size_t col_rem = MinSize(16, col_end - col);
    size_t row = row_begin;
    for (; row + 4 <= row_end; row += 4) {
      GemmFp32Rows4Avx2<Act>(row, col, col_rem, outputs, inputs, input,
                             weights_transposed, biases, runtime_activation,
                             output);
    }
    for (; row < row_end; ++row) {
      GemmFp32Rows1Avx2<Act>(row, col, col_rem, outputs, inputs, input,
                             weights_transposed, biases, runtime_activation,
                             output);
    }
  }
}

}  // namespace

void QuantizeToUint8Avx2(size_t count, const float* input, float inverse_scale,
                         float zero_point, uint8_t* output) {
  const __m256 inverse_scale_vec = _mm256_set1_ps(inverse_scale);
  const __m256 zero_point_vec = _mm256_set1_ps(zero_point);
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    StoreQuantized16U8(_mm256_loadu_ps(input + i),
                       _mm256_loadu_ps(input + i + 8), inverse_scale_vec,
                       zero_point_vec, output + i);
  }
  for (; i < count; ++i) {
    const float value =
        ClampFloat(input[i] * inverse_scale + zero_point, 0.0f, 255.0f);
    const __m128 rounded =
        _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(value),
                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    output[i] = static_cast<uint8_t>(_mm_cvtss_si32(rounded));
  }
}

void QuantizeToInt16Avx2(size_t count, const float* input, float inverse_scale,
                         float zero_point, int16_t* output) {
  const __m256 inverse_scale_vec = _mm256_set1_ps(inverse_scale);
  const __m256 zero_point_vec = _mm256_set1_ps(zero_point);
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    QuantizeStore16I16(output + i, _mm256_loadu_ps(input + i),
                       _mm256_loadu_ps(input + i + 8), inverse_scale_vec,
                       zero_point_vec);
  }
  for (; i + 8 <= count; i += 8) {
    QuantizeStore8I16(output + i, _mm256_loadu_ps(input + i), inverse_scale_vec,
                      zero_point_vec);
  }
  for (; i < count; ++i) {
    const float value =
        ClampFloat(input[i] * inverse_scale + zero_point, 0.0f, 255.0f);
    const __m128 rounded =
        _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(value),
                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    output[i] = static_cast<int16_t>(_mm_cvtss_si32(rounded));
  }
}

void Uint8ToInt16Avx2(size_t count, const uint8_t* input, int16_t* output) {
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m128i v8 =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + i),
                        _mm256_cvtepu8_epi16(v8));
  }
  for (; i < count; ++i) {
    output[i] = static_cast<int16_t>(input[i]);
  }
}

void GemmEpilogueAvx2I16(size_t row_begin, size_t row_end, size_t outputs,
                         size_t inputs, const int16_t* quantized_input,
                         const int16_t* packed_weights,
                         const float* output_scales,
                         const int32_t* zero_point_corrections,
                         const float* biases, ActivationFunction activation,
                         float* output) {
  switch (activation) {
    case ACTIVATION_NONE:
      GemmEpilogueAvx2I16Impl<ACTIVATION_NONE, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_RELU:
      GemmEpilogueAvx2I16Impl<ACTIVATION_RELU, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_RELU_2:
      GemmEpilogueAvx2I16Impl<ACTIVATION_RELU_2, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_MISH:
      GemmEpilogueAvx2I16Impl<ACTIVATION_MISH, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_SELU:
      GemmEpilogueAvx2I16Impl<ACTIVATION_SELU, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    case ACTIVATION_SWISH:
      GemmEpilogueAvx2I16Impl<ACTIVATION_SWISH, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
    default:
      GemmEpilogueAvx2I16Impl<ACTIVATION_DEFAULT, false>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, output,
          0.0f, 0.0f, nullptr);
      break;
  }
}

void GemmEpilogueQuantizeAvx2I16(
    size_t row_begin, size_t row_end, size_t outputs, size_t inputs,
    const int16_t* quantized_input, const int16_t* packed_weights,
    const float* output_scales, const int32_t* zero_point_corrections,
    const float* biases, ActivationFunction activation, float out_inverse_scale,
    float out_zero_point, int16_t* quantized_output) {
  switch (activation) {
    case ACTIVATION_NONE:
      GemmEpilogueAvx2I16Impl<ACTIVATION_NONE, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_RELU:
      GemmEpilogueAvx2I16Impl<ACTIVATION_RELU, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_RELU_2:
      GemmEpilogueAvx2I16Impl<ACTIVATION_RELU_2, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_MISH:
      GemmEpilogueAvx2I16Impl<ACTIVATION_MISH, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_SELU:
      GemmEpilogueAvx2I16Impl<ACTIVATION_SELU, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    case ACTIVATION_SWISH:
      GemmEpilogueAvx2I16Impl<ACTIVATION_SWISH, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
    default:
      GemmEpilogueAvx2I16Impl<ACTIVATION_DEFAULT, true>(
          row_begin, row_end, outputs, inputs, quantized_input, packed_weights,
          output_scales, zero_point_corrections, biases, activation, nullptr,
          out_inverse_scale, out_zero_point, quantized_output);
      break;
  }
}

void GemmDynamicEpilogueAvx2I16(
    size_t row_begin, size_t row_end, size_t n_block_begin, size_t n_block_end,
    size_t outputs, size_t inputs, const int16_t* quantized_input,
    const float* row_scales, const float* row_mins,
    const int16_t* packed_weights, const float* weight_scales,
    const float* weight_sum_scaled, const float* biases,
    ActivationFunction activation, float* output) {
  switch (activation) {
    case ACTIVATION_NONE:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_NONE>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_RELU:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_RELU>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_RELU_2:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_RELU_2>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_MISH:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_MISH>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_SELU:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_SELU>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    case ACTIVATION_SWISH:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_SWISH>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
    default:
      GemmDynamicEpilogueAvx2I16Impl<ACTIVATION_DEFAULT>(
          row_begin, row_end, n_block_begin, n_block_end, outputs, inputs,
          quantized_input, row_scales, row_mins, packed_weights, weight_scales,
          weight_sum_scaled, biases, activation, output);
      break;
  }
}

void ResidualBlockBoardAvx2I16(
    size_t channels, float* board_io, const int16_t* conv1_packed_weights,
    const float* conv1_output_scales,
    const int32_t* conv1_zero_point_corrections, const float* conv1_biases,
    float conv1_inverse_scale, uint8_t conv1_zero_point,
    const int16_t* conv2_packed_weights, const float* conv2_output_scales,
    const int32_t* conv2_zero_point_corrections, const float* conv2_biases,
    float conv2_inverse_scale, uint8_t conv2_zero_point,
    ActivationFunction activation, const ResidualSeParams& se,
    const Conv3x3ScratchView& scratch) {
  switch (activation) {
    case ACTIVATION_RELU:
      ResidualBlockBoardAvx2I16Impl<ACTIVATION_RELU>(
          channels, board_io, conv1_packed_weights, conv1_output_scales,
          conv1_zero_point_corrections, conv1_biases, conv1_inverse_scale,
          conv1_zero_point, conv2_packed_weights, conv2_output_scales,
          conv2_zero_point_corrections, conv2_biases, conv2_inverse_scale,
          conv2_zero_point, activation, se, scratch);
      break;
    case ACTIVATION_MISH:
      ResidualBlockBoardAvx2I16Impl<ACTIVATION_MISH>(
          channels, board_io, conv1_packed_weights, conv1_output_scales,
          conv1_zero_point_corrections, conv1_biases, conv1_inverse_scale,
          conv1_zero_point, conv2_packed_weights, conv2_output_scales,
          conv2_zero_point_corrections, conv2_biases, conv2_inverse_scale,
          conv2_zero_point, activation, se, scratch);
      break;
    case ACTIVATION_NONE:
      ResidualBlockBoardAvx2I16Impl<ACTIVATION_NONE>(
          channels, board_io, conv1_packed_weights, conv1_output_scales,
          conv1_zero_point_corrections, conv1_biases, conv1_inverse_scale,
          conv1_zero_point, conv2_packed_weights, conv2_output_scales,
          conv2_zero_point_corrections, conv2_biases, conv2_inverse_scale,
          conv2_zero_point, activation, se, scratch);
      break;
    default:
      ResidualBlockBoardAvx2I16Impl<ACTIVATION_DEFAULT>(
          channels, board_io, conv1_packed_weights, conv1_output_scales,
          conv1_zero_point_corrections, conv1_biases, conv1_inverse_scale,
          conv1_zero_point, conv2_packed_weights, conv2_output_scales,
          conv2_zero_point_corrections, conv2_biases, conv2_inverse_scale,
          conv2_zero_point, activation, se, scratch);
      break;
  }
}

void Conv3x3NhwcBoardAvx2I16(
    size_t input_channels, size_t output_channels, const float* input_nhwc,
    const int16_t* packed_weights, const float* output_scales,
    const int32_t* zero_point_corrections, float inverse_scale,
    uint8_t zero_point, float* output_nhwc, const Conv3x3ScratchView& scratch,
    const float* biases, ActivationFunction activation, bool input_is_nchw,
    float plane109_scale) {
  const float* nhwc_in = input_nhwc;
  if (input_is_nchw && scratch.nhwc_board != nullptr) {
    NchwToNhwcAvx2(1, input_channels, input_nhwc, scratch.nhwc_board);
    if (plane109_scale != 1.0f && input_channels > 109) {
      for (size_t sq = 0; sq < kSquares; ++sq) {
        scratch.nhwc_board[sq * input_channels + 109] *= plane109_scale;
      }
    }
    nhwc_in = scratch.nhwc_board;
  }

  const size_t channel_groups = (input_channels + 1) / 2;
  const size_t padded_channels = channel_groups * 2;
  int16_t* pad1 = scratch.pad1_i16;
  QuantizeBoardToPadI16(input_channels, padded_channels, nhwc_in, inverse_scale,
                        zero_point, pad1);

  const size_t n_blocks = (output_channels + kNr - 1) / kNr;
  const size_t tap_stride = channel_groups * 32;
  alignas(32) int32_t acc_board[kSquares * kNr];

  for (size_t n_block = 0; n_block < n_blocks; ++n_block) {
    const size_t n_offset = n_block * kNr;
    const size_t n_remaining = output_channels - n_offset;
    const bool full_n = (n_remaining >= kNr);
    const int16_t* weights_block = packed_weights + n_block * 9 * tap_stride;
    AccumulateConv3x3BlockI16(pad1, padded_channels, weights_block,
                              channel_groups, acc_board);

    __m256i zp0, zp1;
    __m256 s0, s1, b0, b1;
    LoadStaticEpilogueVectors(output_scales, zero_point_corrections, biases,
                              n_offset, n_remaining, full_n, zp0, zp1, s0, s1,
                              b0, b1);

    for (size_t sq = 0; sq < kSquares; ++sq) {
      const __m256i a0 = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(acc_board + sq * kNr));
      const __m256i a1 = _mm256_load_si256(
          reinterpret_cast<const __m256i*>(acc_board + sq * kNr + 8));
      __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0, zp0)),
                                  s0, b0);
      __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a1, zp1)),
                                  s1, b1);
      if (activation == ACTIVATION_MISH) {
        Mish2xPsAvx2(v0, v1);
      } else if (activation != ACTIVATION_NONE) {
        v0 = ApplyActivationVecAvx2(v0, activation);
        v1 = ApplyActivationVecAvx2(v1, activation);
      }
      float* dst = output_nhwc + sq * output_channels + n_offset;
      if (full_n) {
        _mm256_storeu_ps(dst, v0);
        _mm256_storeu_ps(dst + 8, v1);
      } else {
        StorePartial16F32(dst, n_remaining, v0, v1);
      }
    }
  }
}

void LayerNorm2DWithSkipAndQuantizeAvx2I16(
    size_t rows, size_t channels, float* data, float alpha, const float* skip,
    const float* gammas, const float* betas, float epsilon,
    int16_t* quantized_out, float inverse_scale, float zero_point,
    int16_t* dyn_quantized_out, float* dyn_scales, float* dyn_mins) {
  const __m256 alpha_vec = _mm256_set1_ps(alpha);
  const __m256 inv_scale_vec = _mm256_set1_ps(inverse_scale);
  const __m256 zp_vec = _mm256_set1_ps(zero_point);
  const float inv_c = 1.0f / static_cast<float>(channels);
  const size_t full_c = channels & ~static_cast<size_t>(7);
  const size_t rem_c = channels - full_c;

  for (size_t r = 0; r < rows; ++r) {
    float* row = data + r * channels;
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    if (skip != nullptr) {
      const float* srow = skip + r * channels;
      size_t c = 0;
      for (; c + 16 <= channels; c += 16) {
        __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), alpha_vec,
                                   _mm256_loadu_ps(srow + c));
        __m256 b = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8), alpha_vec,
                                   _mm256_loadu_ps(srow + c + 8));
        _mm256_storeu_ps(row + c, a);
        _mm256_storeu_ps(row + c + 8, b);
        sum0 = _mm256_add_ps(sum0, a);
        sum1 = _mm256_add_ps(sum1, b);
      }
      for (; c + 8 <= channels; c += 8) {
        __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), alpha_vec,
                                   _mm256_loadu_ps(srow + c));
        _mm256_storeu_ps(row + c, a);
        sum0 = _mm256_add_ps(sum0, a);
      }
      if (rem_c) {
        __m256 a = _mm256_fmadd_ps(LoadPartialPsAvx2(row + c, rem_c), alpha_vec,
                                   LoadPartialPsAvx2(srow + c, rem_c));
        StorePartialPsAvx2(row + c, a, rem_c);
        sum0 = _mm256_add_ps(sum0, a);
      }
    } else {
      size_t c = 0;
      for (; c + 16 <= channels; c += 16) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(row + c), alpha_vec);
        __m256 b = _mm256_mul_ps(_mm256_loadu_ps(row + c + 8), alpha_vec);
        _mm256_storeu_ps(row + c, a);
        _mm256_storeu_ps(row + c + 8, b);
        sum0 = _mm256_add_ps(sum0, a);
        sum1 = _mm256_add_ps(sum1, b);
      }
      for (; c + 8 <= channels; c += 8) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(row + c), alpha_vec);
        _mm256_storeu_ps(row + c, a);
        sum0 = _mm256_add_ps(sum0, a);
      }
      if (rem_c) {
        __m256 a = _mm256_mul_ps(LoadPartialPsAvx2(row + c, rem_c), alpha_vec);
        StorePartialPsAvx2(row + c, a, rem_c);
        sum0 = _mm256_add_ps(sum0, a);
      }
    }

    const float mean = HsumPsAvx2(_mm256_add_ps(sum0, sum1)) * inv_c;
    const __m256 mean_vec = _mm256_set1_ps(mean);

    __m256 var0 = _mm256_setzero_ps();
    __m256 var1 = _mm256_setzero_ps();
    size_t c = 0;
    for (; c + 16 <= channels; c += 16) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
      var1 = _mm256_fmadd_ps(d1, d1, var1);
    }
    for (; c + 8 <= channels; c += 8) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }
    if (rem_c) {
      __m256 d0 = _mm256_sub_ps(LoadPartialPsAvx2(row + c, rem_c), mean_vec);
      d0 = _mm256_blendv_ps(
          _mm256_setzero_ps(), d0,
          _mm256_castsi256_ps(_mm256_load_si256(
              reinterpret_cast<const __m256i*>(kMask8[rem_c]))));
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }

    const float var = HsumPsAvx2(_mm256_add_ps(var0, var1)) * inv_c;
    const float inv_std = _mm_cvtss_f32(
        _mm_div_ss(_mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(var + epsilon))));
    const __m256 inv_std_vec = _mm256_set1_ps(inv_std);

    int16_t* qrow = quantized_out ? (quantized_out + r * channels) : nullptr;
    __m256 mn_v = _mm256_set1_ps(1e30f);
    __m256 mx_v = _mm256_set1_ps(-1e30f);

    c = 0;
    for (; c + 16 <= channels; c += 16) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
      __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                    _mm256_loadu_ps(gammas + c),
                                    _mm256_loadu_ps(betas + c));
      __m256 out1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, inv_std_vec),
                                    _mm256_loadu_ps(gammas + c + 8),
                                    _mm256_loadu_ps(betas + c + 8));
      _mm256_storeu_ps(row + c, out0);
      _mm256_storeu_ps(row + c + 8, out1);
      if (qrow) QuantizeStore16I16(qrow + c, out0, out1, inv_scale_vec, zp_vec);
      if (dyn_quantized_out) {
        mn_v = _mm256_min_ps(mn_v, _mm256_min_ps(out0, out1));
        mx_v = _mm256_max_ps(mx_v, _mm256_max_ps(out0, out1));
      }
    }
    for (; c + 8 <= channels; c += 8) {
      __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                    _mm256_loadu_ps(gammas + c),
                                    _mm256_loadu_ps(betas + c));
      _mm256_storeu_ps(row + c, out0);
      if (qrow) QuantizeStore8I16(qrow + c, out0, inv_scale_vec, zp_vec);
      if (dyn_quantized_out) {
        mn_v = _mm256_min_ps(mn_v, out0);
        mx_v = _mm256_max_ps(mx_v, out0);
      }
    }
    if (rem_c) {
      __m256 d0 = _mm256_sub_ps(LoadPartialPsAvx2(row + c, rem_c), mean_vec);
      __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                    LoadPartialPsAvx2(gammas + c, rem_c),
                                    LoadPartialPsAvx2(betas + c, rem_c));
      StorePartialPsAvx2(row + c, out0, rem_c);
      if (qrow) {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, out0);
        for (size_t i = 0; i < rem_c; ++i) {
          const float v =
              ClampFloat(tmp[i] * inverse_scale + zero_point, 0.0f, 255.0f);
          const __m128 rnd =
              _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(v),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          qrow[c + i] = static_cast<int16_t>(_mm_cvtss_si32(rnd));
        }
      }
      if (dyn_quantized_out) {
        for (size_t i = 0; i < rem_c; ++i) {
          const __m256 elem = _mm256_set1_ps(row[c + i]);
          mn_v = _mm256_min_ps(mn_v, elem);
          mx_v = _mm256_max_ps(mx_v, elem);
        }
      }
    }

    if (dyn_quantized_out != nullptr) {
      const float mn = HminPsAvx2(mn_v);
      const float mx = HmaxPsAvx2(mx_v);
      const float range = mx - mn;
      const float d_scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
      const float d_inv = (range > 1e-12f) ? (255.0f / range) : 0.0f;
      dyn_scales[r] = d_scale;
      dyn_mins[r] = mn;
      QuantizeToInt16Avx2(channels, row, d_inv, -mn * d_inv,
                          dyn_quantized_out + r * channels);
    }
  }
}

void LayerNormAndDynamicQuantizeAvx2I16(size_t rows, size_t channels,
                                        size_t quant_group_size,
                                        const float* input, const float* gammas,
                                        const float* betas, float epsilon,
                                        int16_t* q_out, float* group_scales,
                                        float* group_mins) {
  const float inv_c = 1.0f / static_cast<float>(channels);
  const size_t num_groups = channels / quant_group_size;
  const size_t rem_c = channels & 7;
  const size_t rem_g = quant_group_size & 7;

  for (size_t r = 0; r < rows; ++r) {
    const float* row = input + r * channels;
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    size_t c = 0;
    for (; c + 16 <= channels; c += 16) {
      sum0 = _mm256_add_ps(sum0, _mm256_loadu_ps(row + c));
      sum1 = _mm256_add_ps(sum1, _mm256_loadu_ps(row + c + 8));
    }
    for (; c + 8 <= channels; c += 8) {
      sum0 = _mm256_add_ps(sum0, _mm256_loadu_ps(row + c));
    }
    if (rem_c) {
      sum0 = _mm256_add_ps(sum0, LoadPartialPsAvx2(row + c, rem_c));
    }
    const float mean = HsumPsAvx2(_mm256_add_ps(sum0, sum1)) * inv_c;
    const __m256 mean_vec = _mm256_set1_ps(mean);

    __m256 var0 = _mm256_setzero_ps(), var1 = _mm256_setzero_ps();
    c = 0;
    for (; c + 16 <= channels; c += 16) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(row + c + 8), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
      var1 = _mm256_fmadd_ps(d1, d1, var1);
    }
    for (; c + 8 <= channels; c += 8) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(row + c), mean_vec);
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }
    if (rem_c) {
      __m256 d0 = _mm256_sub_ps(LoadPartialPsAvx2(row + c, rem_c), mean_vec);
      d0 = _mm256_blendv_ps(
          _mm256_setzero_ps(), d0,
          _mm256_castsi256_ps(_mm256_load_si256(
              reinterpret_cast<const __m256i*>(kMask8[rem_c]))));
      var0 = _mm256_fmadd_ps(d0, d0, var0);
    }
    const float var = HsumPsAvx2(_mm256_add_ps(var0, var1)) * inv_c;
    const float inv_std = _mm_cvtss_f32(
        _mm_div_ss(_mm_set_ss(1.0f), _mm_sqrt_ss(_mm_set_ss(var + epsilon))));
    const __m256 inv_std_vec = _mm256_set1_ps(inv_std);

    for (size_t g = 0; g < num_groups; ++g) {
      const size_t base_c = g * quant_group_size;
      const float* r_g = row + base_c;
      const float* gam_g = gammas + base_c;
      const float* bet_g = betas + base_c;
      int16_t* q_g = q_out + (r * num_groups + g) * quant_group_size;

      if (quant_group_size <= 256) {
        alignas(32) float norm_buf[256];
        __m256 mn_v = _mm256_set1_ps(1e30f);
        __m256 mx_v = _mm256_set1_ps(-1e30f);
        size_t j = 0;
        for (; j + 8 <= quant_group_size; j += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 out = _mm256_fmadd_ps(_mm256_mul_ps(d, inv_std_vec),
                                             _mm256_loadu_ps(gam_g + j),
                                             _mm256_loadu_ps(bet_g + j));
          _mm256_store_ps(norm_buf + j, out);
          mn_v = _mm256_min_ps(mn_v, out);
          mx_v = _mm256_max_ps(mx_v, out);
        }
        float mn = HminPsAvx2(mn_v);
        float mx = HmaxPsAvx2(mx_v);
        if (rem_g) {
          for (; j < quant_group_size; ++j) {
            const float val = (r_g[j] - mean) * inv_std * gam_g[j] + bet_g[j];
            norm_buf[j] = val;
            if (val < mn) mn = val;
            if (val > mx) mx = val;
          }
        }
        const float range = mx - mn;
        const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        group_scales[r * num_groups + g] = scale;
        group_mins[r * num_groups + g] = mn;
        QuantizeToInt16Avx2(quant_group_size, norm_buf, inv_scale,
                            -mn * inv_scale, q_g);
      } else {
        __m256 mn_v = _mm256_set1_ps(1e30f);
        __m256 mx_v = _mm256_set1_ps(-1e30f);
        size_t j = 0;
        for (; j + 8 <= quant_group_size; j += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 out = _mm256_fmadd_ps(_mm256_mul_ps(d, inv_std_vec),
                                             _mm256_loadu_ps(gam_g + j),
                                             _mm256_loadu_ps(bet_g + j));
          mn_v = _mm256_min_ps(mn_v, out);
          mx_v = _mm256_max_ps(mx_v, out);
        }
        float mn = HminPsAvx2(mn_v);
        float mx = HmaxPsAvx2(mx_v);
        if (rem_g) {
          for (; j < quant_group_size; ++j) {
            const float val = (r_g[j] - mean) * inv_std * gam_g[j] + bet_g[j];
            if (val < mn) mn = val;
            if (val > mx) mx = val;
          }
        }
        const float range = mx - mn;
        const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
        const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
        group_scales[r * num_groups + g] = scale;
        group_mins[r * num_groups + g] = mn;
        const __m256 inv_vec = _mm256_set1_ps(inv_scale);
        const __m256 offset_vec = _mm256_set1_ps(-mn * inv_scale);
        j = 0;
        for (; j + 16 <= quant_group_size; j += 16) {
          const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 d1 =
              _mm256_sub_ps(_mm256_loadu_ps(r_g + j + 8), mean_vec);
          const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                              _mm256_loadu_ps(gam_g + j),
                                              _mm256_loadu_ps(bet_g + j));
          const __m256 out1 = _mm256_fmadd_ps(_mm256_mul_ps(d1, inv_std_vec),
                                              _mm256_loadu_ps(gam_g + j + 8),
                                              _mm256_loadu_ps(bet_g + j + 8));
          QuantizeStore16I16(q_g + j, out0, out1, inv_vec, offset_vec);
        }
        for (; j + 8 <= quant_group_size; j += 8) {
          const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(r_g + j), mean_vec);
          const __m256 out0 = _mm256_fmadd_ps(_mm256_mul_ps(d0, inv_std_vec),
                                              _mm256_loadu_ps(gam_g + j),
                                              _mm256_loadu_ps(bet_g + j));
          QuantizeStore8I16(q_g + j, out0, inv_vec, offset_vec);
        }
        for (; j < quant_group_size; ++j) {
          const float val = (r_g[j] - mean) * inv_std * gam_g[j] + bet_g[j];
          const float qv =
              ClampFloat(val * inv_scale - mn * inv_scale, 0.0f, 255.0f);
          const __m128 rnd =
              _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(qv),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          q_g[j] = static_cast<int16_t>(_mm_cvtss_si32(rnd));
        }
      }
    }
  }
}

void QuantizeDynamicRowsAvx2I16(size_t rows, size_t inputs, const float* input,
                                int16_t* q_out, float* row_scales,
                                float* row_mins) {
  for (size_t r = 0; r < rows; ++r) {
    if (inputs == 0) {
      row_scales[r] = 0.0f;
      row_mins[r] = 0.0f;
      continue;
    }
    const float* row = input + r * inputs;
    int16_t* qrow = q_out + r * inputs;
    __m256 mn0 = _mm256_set1_ps(row[0]);
    __m256 mx0 = mn0;
    __m256 mn1 = mn0;
    __m256 mx1 = mx0;
    size_t c = 0;
    for (; c + 16 <= inputs; c += 16) {
      const __m256 v0 = _mm256_loadu_ps(row + c);
      const __m256 v1 = _mm256_loadu_ps(row + c + 8);
      mn0 = _mm256_min_ps(mn0, v0);
      mx0 = _mm256_max_ps(mx0, v0);
      mn1 = _mm256_min_ps(mn1, v1);
      mx1 = _mm256_max_ps(mx1, v1);
    }
    for (; c + 8 <= inputs; c += 8) {
      const __m256 v0 = _mm256_loadu_ps(row + c);
      mn0 = _mm256_min_ps(mn0, v0);
      mx0 = _mm256_max_ps(mx0, v0);
    }
    float mn = HminPsAvx2(_mm256_min_ps(mn0, mn1));
    float mx = HmaxPsAvx2(_mm256_max_ps(mx0, mx1));
    for (; c < inputs; ++c) {
      if (row[c] < mn) mn = row[c];
      if (row[c] > mx) mx = row[c];
    }
    const float range = mx - mn;
    const float scale = (range > 1e-12f) ? (range * (1.0f / 255.0f)) : 0.0f;
    const float inv_scale = (range > 1e-12f) ? (255.0f / range) : 0.0f;
    row_scales[r] = scale;
    row_mins[r] = mn;
    QuantizeToInt16Avx2(inputs, row, inv_scale, -mn * inv_scale, qrow);
  }
}

void Softmax64Avx2(size_t rows, float* data) {
  for (size_t r = 0; r < rows; ++r) {
    float* row = data + r * 64;
    __m256 mx0 =
        _mm256_max_ps(_mm256_loadu_ps(row + 0), _mm256_loadu_ps(row + 8));
    __m256 mx1 =
        _mm256_max_ps(_mm256_loadu_ps(row + 16), _mm256_loadu_ps(row + 24));
    __m256 mx2 =
        _mm256_max_ps(_mm256_loadu_ps(row + 32), _mm256_loadu_ps(row + 40));
    __m256 mx3 =
        _mm256_max_ps(_mm256_loadu_ps(row + 48), _mm256_loadu_ps(row + 56));
    const __m256 max_v =
        _mm256_max_ps(_mm256_max_ps(mx0, mx1), _mm256_max_ps(mx2, mx3));
    const __m256 max_s = _mm256_set1_ps(HmaxPsAvx2(max_v));

    __m256 sum_v = _mm256_setzero_ps();
    for (size_t c = 0; c < 64; c += 16) {
      const __m256 e0 =
          ExpPsAvx2(_mm256_sub_ps(_mm256_loadu_ps(row + c), max_s));
      const __m256 e1 =
          ExpPsAvx2(_mm256_sub_ps(_mm256_loadu_ps(row + c + 8), max_s));
      _mm256_storeu_ps(row + c, e0);
      _mm256_storeu_ps(row + c + 8, e1);
      sum_v = _mm256_add_ps(sum_v, _mm256_add_ps(e0, e1));
    }
    const __m256 inv_sum = _mm256_set1_ps(1.0f / HsumPsAvx2(sum_v));
    for (size_t c = 0; c < 64; c += 16) {
      _mm256_storeu_ps(row + c,
                       _mm256_mul_ps(_mm256_loadu_ps(row + c), inv_sum));
      _mm256_storeu_ps(row + c + 8,
                       _mm256_mul_ps(_mm256_loadu_ps(row + c + 8), inv_sum));
    }
  }
}

void MhaAttentionHead32Avx2(size_t d_model, float scaling, const float* q_board,
                            const float* k_board, const float* v_board,
                            const float* smolgen_bias, size_t head_idx,
                            float* attn_board) {
  const size_t h_off = head_idx * 32;
  alignas(32) float k_t[32][64];
  alignas(32) float v_pack[64][32];

  // Transpose K_h[64][32] -> k_t[32][64] and pre-scale by scaling.
  for (size_t c = 0; c < 32; c += 8) {
    for (size_t sq = 0; sq < 64; sq += 8) {
      Transpose8x8(k_board + sq * d_model + h_off + c, d_model, &k_t[c][sq],
                   64);
    }
  }
  const __m256 scale_vec = _mm256_set1_ps(scaling);
  float* kt_flat = &k_t[0][0];
  for (size_t i = 0; i < 32 * 64; i += 32) {
    _mm256_store_ps(kt_flat + i + 0,
                    _mm256_mul_ps(_mm256_load_ps(kt_flat + i + 0), scale_vec));
    _mm256_store_ps(kt_flat + i + 8,
                    _mm256_mul_ps(_mm256_load_ps(kt_flat + i + 8), scale_vec));
    _mm256_store_ps(kt_flat + i + 16,
                    _mm256_mul_ps(_mm256_load_ps(kt_flat + i + 16), scale_vec));
    _mm256_store_ps(kt_flat + i + 24,
                    _mm256_mul_ps(_mm256_load_ps(kt_flat + i + 24), scale_vec));
  }

  for (size_t sq = 0; sq < 64; ++sq) {
    const float* v_src = v_board + sq * d_model + h_off;
    _mm256_store_ps(&v_pack[sq][0], _mm256_loadu_ps(v_src + 0));
    _mm256_store_ps(&v_pack[sq][8], _mm256_loadu_ps(v_src + 8));
    _mm256_store_ps(&v_pack[sq][16], _mm256_loadu_ps(v_src + 16));
    _mm256_store_ps(&v_pack[sq][24], _mm256_loadu_ps(v_src + 24));
  }

  alignas(32) float q_tile[4][32];
  alignas(32) float p_tile[4][64];

  for (size_t r = 0; r < 64; r += 4) {
    for (size_t i = 0; i < 4; ++i) {
      const float* q_src = q_board + (r + i) * d_model + h_off;
      _mm256_store_ps(&q_tile[i][0], _mm256_loadu_ps(q_src + 0));
      _mm256_store_ps(&q_tile[i][8], _mm256_loadu_ps(q_src + 8));
      _mm256_store_ps(&q_tile[i][16], _mm256_loadu_ps(q_src + 16));
      _mm256_store_ps(&q_tile[i][24], _mm256_loadu_ps(q_src + 24));
    }

    // Q*K^T [+ smolgen] computed in 4 chunks of 4x16 (11 YMMs per chunk).
    for (size_t col = 0; col < 64; col += 16) {
      __m256 c00, c01, c10, c11, c20, c21, c30, c31;
      if (smolgen_bias != nullptr) {
        const float* sb = smolgen_bias + r * 64 + col;
        c00 = _mm256_loadu_ps(sb + 0 * 64 + 0);
        c01 = _mm256_loadu_ps(sb + 0 * 64 + 8);
        c10 = _mm256_loadu_ps(sb + 1 * 64 + 0);
        c11 = _mm256_loadu_ps(sb + 1 * 64 + 8);
        c20 = _mm256_loadu_ps(sb + 2 * 64 + 0);
        c21 = _mm256_loadu_ps(sb + 2 * 64 + 8);
        c30 = _mm256_loadu_ps(sb + 3 * 64 + 0);
        c31 = _mm256_loadu_ps(sb + 3 * 64 + 8);
      } else {
        c00 = c01 = c10 = c11 = c20 = c21 = c30 = c31 = _mm256_setzero_ps();
      }
      for (size_t k = 0; k < 32; k += 2) {
        const __m256 b00 = _mm256_load_ps(&k_t[k + 0][col + 0]);
        const __m256 b01 = _mm256_load_ps(&k_t[k + 0][col + 8]);
        __m256 av;
        av = _mm256_set1_ps(q_tile[0][k + 0]);
        c00 = _mm256_fmadd_ps(av, b00, c00);
        c01 = _mm256_fmadd_ps(av, b01, c01);
        av = _mm256_set1_ps(q_tile[1][k + 0]);
        c10 = _mm256_fmadd_ps(av, b00, c10);
        c11 = _mm256_fmadd_ps(av, b01, c11);
        av = _mm256_set1_ps(q_tile[2][k + 0]);
        c20 = _mm256_fmadd_ps(av, b00, c20);
        c21 = _mm256_fmadd_ps(av, b01, c21);
        av = _mm256_set1_ps(q_tile[3][k + 0]);
        c30 = _mm256_fmadd_ps(av, b00, c30);
        c31 = _mm256_fmadd_ps(av, b01, c31);

        const __m256 b10 = _mm256_load_ps(&k_t[k + 1][col + 0]);
        const __m256 b11 = _mm256_load_ps(&k_t[k + 1][col + 8]);
        av = _mm256_set1_ps(q_tile[0][k + 1]);
        c00 = _mm256_fmadd_ps(av, b10, c00);
        c01 = _mm256_fmadd_ps(av, b11, c01);
        av = _mm256_set1_ps(q_tile[1][k + 1]);
        c10 = _mm256_fmadd_ps(av, b10, c10);
        c11 = _mm256_fmadd_ps(av, b11, c11);
        av = _mm256_set1_ps(q_tile[2][k + 1]);
        c20 = _mm256_fmadd_ps(av, b10, c20);
        c21 = _mm256_fmadd_ps(av, b11, c21);
        av = _mm256_set1_ps(q_tile[3][k + 1]);
        c30 = _mm256_fmadd_ps(av, b10, c30);
        c31 = _mm256_fmadd_ps(av, b11, c31);
      }
      _mm256_store_ps(&p_tile[0][col + 0], c00);
      _mm256_store_ps(&p_tile[0][col + 8], c01);
      _mm256_store_ps(&p_tile[1][col + 0], c10);
      _mm256_store_ps(&p_tile[1][col + 8], c11);
      _mm256_store_ps(&p_tile[2][col + 0], c20);
      _mm256_store_ps(&p_tile[2][col + 8], c21);
      _mm256_store_ps(&p_tile[3][col + 0], c30);
      _mm256_store_ps(&p_tile[3][col + 8], c31);
    }

    Softmax64Avx2(4, &p_tile[0][0]);

    // Attn*V computed in 2 chunks of 4x16 (11 YMMs per chunk).
    for (size_t col = 0; col < 32; col += 16) {
      __m256 o00 = _mm256_setzero_ps(), o01 = _mm256_setzero_ps();
      __m256 o10 = _mm256_setzero_ps(), o11 = _mm256_setzero_ps();
      __m256 o20 = _mm256_setzero_ps(), o21 = _mm256_setzero_ps();
      __m256 o30 = _mm256_setzero_ps(), o31 = _mm256_setzero_ps();
      for (size_t k = 0; k < 64; k += 2) {
        const __m256 v00 = _mm256_load_ps(&v_pack[k + 0][col + 0]);
        const __m256 v01 = _mm256_load_ps(&v_pack[k + 0][col + 8]);
        __m256 pv;
        pv = _mm256_set1_ps(p_tile[0][k + 0]);
        o00 = _mm256_fmadd_ps(pv, v00, o00);
        o01 = _mm256_fmadd_ps(pv, v01, o01);
        pv = _mm256_set1_ps(p_tile[1][k + 0]);
        o10 = _mm256_fmadd_ps(pv, v00, o10);
        o11 = _mm256_fmadd_ps(pv, v01, o11);
        pv = _mm256_set1_ps(p_tile[2][k + 0]);
        o20 = _mm256_fmadd_ps(pv, v00, o20);
        o21 = _mm256_fmadd_ps(pv, v01, o21);
        pv = _mm256_set1_ps(p_tile[3][k + 0]);
        o30 = _mm256_fmadd_ps(pv, v00, o30);
        o31 = _mm256_fmadd_ps(pv, v01, o31);

        const __m256 v10 = _mm256_load_ps(&v_pack[k + 1][col + 0]);
        const __m256 v11 = _mm256_load_ps(&v_pack[k + 1][col + 8]);
        pv = _mm256_set1_ps(p_tile[0][k + 1]);
        o00 = _mm256_fmadd_ps(pv, v10, o00);
        o01 = _mm256_fmadd_ps(pv, v11, o01);
        pv = _mm256_set1_ps(p_tile[1][k + 1]);
        o10 = _mm256_fmadd_ps(pv, v10, o10);
        o11 = _mm256_fmadd_ps(pv, v11, o11);
        pv = _mm256_set1_ps(p_tile[2][k + 1]);
        o20 = _mm256_fmadd_ps(pv, v10, o20);
        o21 = _mm256_fmadd_ps(pv, v11, o21);
        pv = _mm256_set1_ps(p_tile[3][k + 1]);
        o30 = _mm256_fmadd_ps(pv, v10, o30);
        o31 = _mm256_fmadd_ps(pv, v11, o31);
      }
      float* dst0 = attn_board + (r + 0) * d_model + h_off + col;
      float* dst1 = attn_board + (r + 1) * d_model + h_off + col;
      float* dst2 = attn_board + (r + 2) * d_model + h_off + col;
      float* dst3 = attn_board + (r + 3) * d_model + h_off + col;
      _mm256_storeu_ps(dst0 + 0, o00);
      _mm256_storeu_ps(dst0 + 8, o01);
      _mm256_storeu_ps(dst1 + 0, o10);
      _mm256_storeu_ps(dst1 + 8, o11);
      _mm256_storeu_ps(dst2 + 0, o20);
      _mm256_storeu_ps(dst2 + 8, o21);
      _mm256_storeu_ps(dst3 + 0, o30);
      _mm256_storeu_ps(dst3 + 8, o31);
    }
  }
}

void GemmFp32Avx2(size_t row_begin, size_t row_end, size_t col_begin,
                  size_t col_end, size_t outputs, size_t inputs,
                  const float* input, const float* weights_transposed,
                  const float* biases, ActivationFunction activation,
                  float* output) {
  if (row_begin >= row_end || col_begin >= col_end) return;
  switch (activation) {
    case ACTIVATION_NONE:
      GemmFp32Avx2Impl<ACTIVATION_NONE>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_RELU:
      GemmFp32Avx2Impl<ACTIVATION_RELU>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_MISH:
      GemmFp32Avx2Impl<ACTIVATION_MISH>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_SELU:
      GemmFp32Avx2Impl<ACTIVATION_SELU>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    case ACTIVATION_SWISH:
      GemmFp32Avx2Impl<ACTIVATION_SWISH>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
    default:
      GemmFp32Avx2Impl<ACTIVATION_DEFAULT>(
          row_begin, row_end, col_begin, col_end, outputs, inputs, input,
          weights_transposed, biases, activation, output);
      break;
  }
}

void NchwToNhwcAvx2(size_t batch_size, size_t channels, const float* input,
                    float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* source = input + batch * channels * kSquares;
    float* destination = output + batch * kSquares * channels;
    size_t channel = 0;
    for (; channel + 8 <= channels; channel += 8) {
      for (size_t square = 0; square < kSquares; square += 8) {
        Transpose8x8(source + channel * kSquares + square, kSquares,
                     destination + square * channels + channel, channels);
      }
    }
    for (; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        destination[square * channels + channel] =
            source[channel * kSquares + square];
      }
    }
  }
}

void NhwcToNchwAvx2(size_t batch_size, size_t channels, const float* input,
                    float* output) {
  for (size_t batch = 0; batch < batch_size; ++batch) {
    const float* source = input + batch * kSquares * channels;
    float* destination = output + batch * channels * kSquares;
    size_t channel = 0;
    for (; channel + 8 <= channels; channel += 8) {
      for (size_t square = 0; square < kSquares; square += 8) {
        Transpose8x8(source + square * channels + channel, channels,
                     destination + channel * kSquares + square, kSquares);
      }
    }
    for (; channel < channels; ++channel) {
      for (size_t square = 0; square < kSquares; ++square) {
        destination[channel * kSquares + square] =
            source[square * channels + channel];
      }
    }
  }
}

void PrepAttentionInputPeMapAvx2(size_t batch_size, size_t input_channels,
                                 size_t pe_channels, const float* input_nchw,
                                 const float* pos_encoding,
                                 float* output_nhwc) {
  const size_t emb_in = input_channels + pe_channels;
  const size_t rem_pe = pe_channels & 7;
  for (size_t b = 0; b < batch_size; ++b) {
    const float* src = input_nchw + b * kSquares * input_channels;
    float* dst = output_nhwc + b * kSquares * emb_in;
    size_t c = 0;
    for (; c + 8 <= input_channels; c += 8) {
      for (size_t sq = 0; sq < kSquares; sq += 8) {
        Transpose8x8(src + c * kSquares + sq, kSquares, dst + sq * emb_in + c,
                     emb_in);
      }
    }
    for (; c < input_channels; ++c) {
      for (size_t sq = 0; sq < kSquares; ++sq) {
        dst[sq * emb_in + c] = src[c * kSquares + sq];
      }
    }
    for (size_t sq = 0; sq < kSquares; ++sq) {
      const float* pe_src = pos_encoding + sq * pe_channels;
      float* pe_dst = dst + sq * emb_in + input_channels;
      size_t j = 0;
      for (; j + 8 <= pe_channels; j += 8) {
        _mm256_storeu_ps(pe_dst + j, _mm256_loadu_ps(pe_src + j));
      }
      if (rem_pe) {
        StorePartialPsAvx2(pe_dst + j, LoadPartialPsAvx2(pe_src + j, rem_pe),
                           rem_pe);
      }
    }
  }
}

void ApplyInputGatingAvx2(size_t batch_size, size_t embedding_size,
                          float* flow_nhwc, const float* mult_nhwc,
                          const float* add_nhwc) {
  const size_t board_stride = kSquares * embedding_size;
  for (size_t b = 0; b < batch_size; ++b) {
    float* board = flow_nhwc + b * board_stride;
    size_t idx = 0;
    for (; idx + 8 <= board_stride; idx += 8) {
      const __m256 f = _mm256_loadu_ps(board + idx);
      const __m256 m = _mm256_loadu_ps(mult_nhwc + idx);
      const __m256 a = _mm256_loadu_ps(add_nhwc + idx);
      _mm256_storeu_ps(board + idx, _mm256_fmadd_ps(f, m, a));
    }
    for (; idx < board_stride; ++idx) {
      board[idx] = board[idx] * mult_nhwc[idx] + add_nhwc[idx];
    }
  }
}

void AttentionPolicyPromoAvx2(size_t policy_d_model, const float* k_board,
                              const float* ip4_pol_w, float* logits_board) {
  float promotion_offsets[4][8];
  for (int j = 0; j < 8; ++j) {
    const float* k_row = k_board + (56 + j) * policy_d_model;
    for (int i = 0; i < 4; ++i) {
      promotion_offsets[i][j] =
          DotProductAvx2(k_row, ip4_pol_w + i * policy_d_model, policy_d_model);
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 8; ++j) {
      promotion_offsets[i][j] += promotion_offsets[3][j];
    }
  }
  for (int k = 0; k < 8; ++k) {
    for (int j = 0; j < 8; ++j) {
      const float base = logits_board[(48 + k) * 64 + 56 + j];
      for (int i = 0; i < 3; ++i) {
        logits_board[64 * 64 + 24 * k + 3 * j + i] =
            base + promotion_offsets[i][j];
      }
    }
  }
}

}  // namespace blas_backend
}  // namespace lczero
