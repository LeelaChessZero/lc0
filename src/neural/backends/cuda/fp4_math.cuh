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

// NVFP4: a value is code * scale * a factor of the whole matrix. The codes
// (E2M1) are 0, 1/2, 1, 3/2, 2, 3, 4, 6 with a sign, the scale (UE4M3) is one
// for a block of 16 neighbouring channels.
#pragma once

#include "neural/backends/cuda/fp4_bt6.h"
#include "neural/backends/cuda/int8_bt6_math.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace fp4 {

// The nearest codes to two values divided by their scale, x in the low half of
// a byte. (Between two codes the even one, beyond 6 it is 6.)
__device__ __forceinline__ uint32_t code_pair(float x, float y) {
  uint32_t two;
  asm("{\n.reg .b8 b;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
      "cvt.u32.u8 %0, b;\n}"
      : "=r"(two)
      : "f"(x), "f"(y));
  return two;
}
// The same for four and for eight values. An instruction puts its byte beside
// those that are there: so there is nothing left to do for the word.
__device__ __forceinline__ uint16_t code_pairs(const float (&x)[4]) {
  uint16_t codes;
  asm("{\n.reg .b8 b0; .reg .b8 b1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "mov.b16 %0, {b0, b1};\n}"
      : "=h"(codes)
      : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]));
  return codes;
}
__device__ __forceinline__ uint32_t code_word(const float (&x)[8]) {
  uint32_t codes;
  asm("{\n.reg .b8 b0; .reg .b8 b1; .reg .b8 b2; .reg .b8 b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(codes)
      : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]), "f"(x[4]), "f"(x[5]),
        "f"(x[6]), "f"(x[7]));
  return codes;
}
__device__ __forceinline__ uint32_t code_word(const half2 (&x)[4]) {
#if __CUDACC_VER_MAJOR__ < 13
  // There the conversion takes floats only. The codes are the same.
  float values[8];
  for (int i = 0; i < 4; ++i) {
    values[2 * i] = __low2float(x[i]);
    values[2 * i + 1] = __high2float(x[i]);
  }
  return code_word(values);
#else
  const uint32_t(&bits)[4] = reinterpret_cast<const uint32_t(&)[4]>(x);
  uint32_t codes;
  asm("{\n.reg .b8 b0; .reg .b8 b1; .reg .b8 b2; .reg .b8 b3;\n"
      "cvt.rn.satfinite.e2m1x2.f16x2 b0, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f16x2 b1, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f16x2 b2, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f16x2 b3, %4;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(codes)
      : "r"(bits[0]), "r"(bits[1]), "r"(bits[2]), "r"(bits[3]));
  return codes;
#endif
}
// Two positive scales, x in the low byte.
__device__ __forceinline__ uint32_t scale_pair(float x, float y) {
  uint16_t two;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(two) : "f"(x), "f"(y));
  return two;
}
// The value of a scale that is not a denormal: the exponent is in bits 3 to 6.
__device__ __forceinline__ float scale_value(uint32_t code) {
  return __uint_as_float((code << 20) + ((127 - 7) << 23));
}
// A positive number as UE4M3: with three bits of mantissa, not below 2^-6, the
// smallest scale that is no denormal.
__device__ __forceinline__ float round_scale(float x) {
  const uint32_t u = __float_as_uint(fmaxf(x, 0.015625f));
  return __uint_as_float((u + 0x7ffffu + (u >> 20 & 1u)) & 0xfff00000u);
}
// Where the scale of a block of a tensor of activations with M rows lies.
__device__ __forceinline__ size_t scale_place(int M, size_t row, int block) {
  return (static_cast<size_t>(block / 8) * M + row / 64 * 64) * 8 +
         Fp4ScalePlaceA(row % 64, block % 8);
}
// The scale for a block of activations with this largest magnitude, which
// becomes 6.
__device__ __forceinline__ float scale_of(float top) {
  return round_scale(top * (1.0f / 6.0f));
}
// The same for a block in the four lanes of a quad; top: the largest magnitude
// of the lane.
__device__ __forceinline__ float scale_of_quad(float top) {
  top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
  top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
  return scale_of(top);
}

}  // namespace fp4
}  // namespace NS_BACKEND
}  // namespace lczero
