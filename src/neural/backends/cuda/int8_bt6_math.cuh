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

// What the kernels for BT6 networks have in common: products and conversions.
#pragma once

#include "neural/backends/cuda/int8_attention.cuh"

namespace lczero {
namespace NS_BACKEND {
namespace int8 {

constexpr float kLog2E = 1.44269504f;

// An integer sum that starts at these bits is, read as a float, kMagic + sum,
// for sums below 2^22. So the conversion of an integer costs nothing: FMAs
// whose constant term makes up for kMagic take it. In the other direction the
// low bits of x + kMagic are those of the integer nearest to x.
constexpr float kMagic = 12582912.0f;
constexpr int kMagicBits = 0x4B400000;

// These kernels need more shared memory than a thread block has on sm_75, so
// Int8Bt6Body does not take such a GPU. But a build for it compiles them too:
// what sm_75 lacks is made up for here, as in int8_gemm.cuh.

// d = c + a b^T, as mma_s8(), which begins with d. With kUnsigned a is
// unsigned.
template <bool kUnsigned = false>
__device__ __forceinline__ void mma_8bit(int (&d)[4], const uint32_t (&a)[4],
                                         const uint32_t (&b)[2],
                                         const int (&c)[4]) {
  if constexpr (!kCpAsync) {
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = c[i];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (kUnsigned) {
        asm volatile(
            "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
            "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d[i % 2 * 2]), "+r"(d[i % 2 * 2 + 1])
            : "r"(a[i]), "r"(b[i / 2]));
      } else {
        asm volatile(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
            "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
            : "+r"(d[i % 2 * 2]), "+r"(d[i % 2 * 2 + 1])
            : "r"(a[i]), "r"(b[i / 2]));
      }
    }
  } else if constexpr (kUnsigned) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
  }
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* d, const void* p) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 {%0,%1,%2,%3}, "
      "[%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(shared_address(p))
      : "memory");
}
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
  int d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// Functions by the instruction alone. Those of the library add code for a
// correct last bit or for denormals. The unit for them is narrow, 16 lanes per
// clock and SM: sigmoid(x) = (1 + tanh(x / 2)) / 2 needs it once, 1 / (1 +
// exp(-x)) twice.
__device__ __forceinline__ float fast_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fast_rsqrt(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float fast_tanh(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// The low bytes of four words as one.
__device__ __forceinline__ uint32_t pack4(uint32_t a, uint32_t b, uint32_t c,
                                          uint32_t d) {
  return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040),
                     0x5410);
}
// The bits of which the low byte is x / scale as INT8, for inv = 1 / scale.
__device__ __forceinline__ uint32_t code_bits(float x, float inv) {
  return __float_as_uint(__fmaf_rn(x, inv, kMagic));
}

// Vectors of 16 bytes from the registers of a warp through shared memory st,
// for stores of whole vectors. Lanes with the words q = lane % 4 of the vectors
// v put them in; then each lane takes the vector 32 i + lane. The words are
// arranged so that an ldmatrix can do that, in a fifth of the time of plain
// vector loads, and without conflicts between the memory banks.
__device__ __forceinline__ void put_word(uint8_t* st, int v, int q,
                                         uint32_t word) {
  reinterpret_cast<uint32_t*>(st)[v / 32 * 128 + q * 32 + (v % 32 ^ q * 8)] =
      word;
}
// The same for v = first * 8 + e * 32 + n with first and n below 8. So the
// address is a number of the lane and a constant.
__device__ __forceinline__ void put_word(uint8_t* st, int first, int e, int n,
                                         int q, uint32_t word) {
  reinterpret_cast<uint32_t*>(
      st)[first / 4 * 128 + q * 32 + (first % 4 ^ q) * 8 + (e * 128 + n)] =
      word;
}
__device__ __forceinline__ void take_vector(const uint8_t* st, int i,
                                            uint32_t (&x)[4]) {
  const int w = threadIdx.x % 32 / 8;
  const int row = threadIdx.x % 8 ^ w * 2;
  ldmatrix_x4(x, st + i * 512 + w * 128 + row * 16);
}

// 16 bytes from global to shared memory, past the L1 cache. They are there for
// the thread after async_commit() and async_wait().
__device__ __forceinline__ void async_copy16(void* dst, const void* src) {
  if constexpr (kCpAsync) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :
                 : "l"(__cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
  } else {
    copyAs<uint4>(dst, src);
  }
}
__device__ __forceinline__ void async_commit() {
  if constexpr (kCpAsync) {
    asm volatile("cp.async.commit_group;" : : : "memory");
  }
}
__device__ __forceinline__ void async_wait() {
  if constexpr (kCpAsync) {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
  }
}
// The 128 bytes at p have been read for the last time: until they are written
// again nobody asks for them. The L2 cache holds only so much that differs from
// the memory (about a third of it); what is beyond that it writes back, also
// what nobody needs any more. That was the greater part of all traffic to the
// memory.
__device__ __forceinline__ void discard_line(const void* p) {
  if constexpr (kCpAsync) {
    asm volatile("discard.global.L2 [%0], 128;" : : "l"(p) : "memory");
  }
}

// The pair of squares `at` of 4,096, and with it all that the lanes of a warp
// store into the 256 words of Bt6Edge from at / 64 * 256.
__device__ __forceinline__ void edge_pair(int at, int& i, int& j) {
  i = at / 512 * 8 + at / 4 % 8;
  j = at / 64 % 8 * 8 + at % 4 * 2 + at / 32 % 2;
}
// The 16 channels x of pair `at` of a position's codes as INT8.
__device__ __forceinline__ void store_edge_codes(const half* x,
                                                 const float* inv, int at,
                                                 uint32_t* codes) {
  uint32_t* dst = codes + at / 64 * 256 + at % 64;
#pragma unroll
  for (int c = 0; c < 16; c += 4) {
    dst[(c / 8 * 2 + c / 4 % 2) * 64] =
        pack4(code_bits(__half2float(x[c]), inv[c]),
              code_bits(__half2float(x[c + 1]), inv[c + 1]),
              code_bits(__half2float(x[c + 2]), inv[c + 2]),
              code_bits(__half2float(x[c + 3]), inv[c + 3]));
  }
}

}  // namespace int8
}  // namespace NS_BACKEND
}  // namespace lczero
