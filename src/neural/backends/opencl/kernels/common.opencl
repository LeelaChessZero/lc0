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

// Activations are stored in single precision. The macros below hide how n
// consecutive elements are loaded from and stored to a tensor.
typedef float real_t;
#define LOAD1(p, i) ((p)[(i)])
#define LOAD4(p, i) vload4(0, (p) + (i))
#define LOAD8(p, i) vload8(0, (p) + (i))
#define LOAD16(p, i) vload16(0, (p) + (i))
#define STORE1(v, p, i) ((p)[(i)] = (v))
#define STORE4(v, p, i) vstore4((v), 0, (p) + (i))
#define STORE8(v, p, i) vstore8((v), 0, (p) + (i))
#define STORE16(v, p, i) vstore16((v), 0, (p) + (i))

float hsum4(const float4 v) { return (v.x + v.y) + (v.z + v.w); }
float hsum8(const float8 v) { return hsum4(v.lo + v.hi); }
float hsum16(const float16 v) { return hsum8(v.lo + v.hi); }

float hmax4(const float4 v) { return fmax(fmax(v.x, v.y), fmax(v.z, v.w)); }
float hmax8(const float8 v) { return hmax4(fmax(v.lo, v.hi)); }
float hmax16(const float16 v) { return hmax8(fmax(v.lo, v.hi)); }

// Vector width used for the explicitly vectorized inner loops. VW is set by
// the host (-DVW=n) to suit the device.
#if VW == 16
typedef float16 vec_t;
#define VLOAD(p, i) LOAD16(p, i)
#define VLOAD_HALF(p, i) vload_half16(0, (p) + (i))
#define VSTORE(v, p, i) STORE16(v, p, i)
#define HSUM(v) hsum16(v)
#define HMAX(v) hmax16(v)
#define vstore_vec vstore16
#define vload_vec vload16
#elif VW == 8
typedef float8 vec_t;
#define VLOAD(p, i) LOAD8(p, i)
#define VLOAD_HALF(p, i) vload_half8(0, (p) + (i))
#define VSTORE(v, p, i) STORE8(v, p, i)
#define HSUM(v) hsum8(v)
#define HMAX(v) hmax8(v)
#define vstore_vec vstore8
#define vload_vec vload8
#elif VW == 4
typedef float4 vec_t;
#define VLOAD(p, i) LOAD4(p, i)
#define VLOAD_HALF(p, i) vload_half4(0, (p) + (i))
#define VSTORE(v, p, i) STORE4(v, p, i)
#define HSUM(v) hsum4(v)
#define HMAX(v) hmax4(v)
#define vstore_vec vstore4
#define vload_vec vload4
#elif VW == 1
typedef float vec_t;
#define VLOAD(p, i) LOAD1(p, i)
#define VLOAD_HALF(p, i) vload_half((i), (p))
#define VSTORE(v, p, i) STORE1(v, p, i)
#define HSUM(v) (v)
#define HMAX(v) (v)
#define vstore_vec(v, o, p) ((p)[(o)] = (v))
#define vload_vec(o, p) ((p)[(o)])
#else
#error "Unsupported vector width VW"
#endif

// Fused multiply-add where it is known to be fast (the host defines LC0_FMA
// for a CPU that reports CL_FP_FMA), mad() otherwise, which leaves the choice
// between the fused and the plain form to the compiler. Not every compiler
// for CPUs contracts mad() to a fused instruction by itself, and not every
// GPU that supports fma() runs it at full speed.
#if defined(LC0_FMA) || defined(FP_FAST_FMAF)
#define MAD(a, b, c) fma(a, b, c)
#else
#define MAD(a, b, c) mad(a, b, c)
#endif

// The values match lczero::ActivationFunction.
#define ACT_MISH 1
#define ACT_RELU 2
#define ACT_NONE 3
#define ACT_TANH 4
#define ACT_SIGMOID 5
#define ACT_SELU 6
#define ACT_SWISH 7
#define ACT_RELU_2 8

// The arguments of exp() are clamped so that no infinities are generated; the
// kernels are compiled with -cl-fast-relaxed-math, which lets the compiler
// assume that there are none.
float activate(float x, const int act) {
  switch (act) {
    case ACT_RELU:
      return fmax(x, 0.0f);
    case ACT_RELU_2:
      x = fmax(x, 0.0f);
      return x * x;
    case ACT_MISH: {
      const float e = exp(fmin(x, 30.0f));
      const float n = e * e + 2.0f * e;
      const float d = x / (n + 2.0f);
      return x <= -0.6f ? n * d : x - 2.0f * d;
    }
    case ACT_SWISH:
      return x / (1.0f + exp(fmin(-x, 80.0f)));
    case ACT_SELU:
      return x > 0.0f ? 1.05070098f * x
                      : 1.05070098f * 1.67326324f * (exp(x) - 1.0f);
    case ACT_TANH:
      return tanh(x);
    case ACT_SIGMOID:
      return 1.0f / (1.0f + exp(fmin(-x, 80.0f)));
    default:
      return x;
  }
}

// Vector version of activate().
vec_t activate_v(vec_t x, const int act) {
  switch (act) {
    case ACT_RELU:
      return fmax(x, 0.0f);
    case ACT_RELU_2:
      x = fmax(x, 0.0f);
      return x * x;
    case ACT_MISH: {
      const vec_t e = exp(fmin(x, 30.0f));
      const vec_t n = e * e + 2.0f * e;
      const vec_t d = x / (n + 2.0f);
      return select(x - 2.0f * d, n * d, x <= (vec_t)(-0.6f));
    }
    case ACT_SWISH:
      return x / (1.0f + exp(fmin(-x, 80.0f)));
    case ACT_SELU:
      return select(1.05070098f * 1.67326324f * (exp(fmin(x, 0.0f)) - 1.0f),
                    1.05070098f * x, x > (vec_t)(0.0f));
    case ACT_TANH:
      return tanh(x);
    case ACT_SIGMOID:
      return 1.0f / (1.0f + exp(fmin(-x, 80.0f)));
    default:
      return x;
  }
}

// Loads n consecutive elements as a vector; if n < VW the rest of the vector
// is zero. Used for the leftover when a size is not a multiple of VW.
vec_t load_partial(__global const real_t* p, const int n) {
  if (n >= VW) return VLOAD(p, 0);
#if VW > 1
  float tmp[VW];
  for (int j = 0; j < VW; j++) tmp[j] = j < n ? LOAD1(p, j) : 0.0f;
  return vload_vec(0, tmp);
#else
  return 0.0f;
#endif
}

// Stores the first n elements of a vector.
void store_partial(const vec_t v, __global real_t* p, const int n) {
  if (n >= VW) {
    VSTORE(v, p, 0);
    return;
  }
#if VW > 1
  float tmp[VW];
  vstore_vec(v, 0, tmp);
  for (int j = 0; j < n; j++) STORE1(tmp[j], p, j);
#endif
}

#define SQUARES 64
#define INPUT_PLANES 112

// Dot product of two rows of n elements.
float dot_rows(__global const real_t* a, __global const real_t* b,
               const int n) {
  vec_t acc = (vec_t)(0.0f);
  int i = 0;
  for (; i + VW <= n; i += VW) acc = MAD(VLOAD(a, i), VLOAD(b, i), acc);
  float sum = HSUM(acc);
#if VW > 1
  for (; i < n; i++) sum += LOAD1(a, i) * LOAD1(b, i);
#endif
  return sum;
}

// End of the C++11 raw string literal.
)"
