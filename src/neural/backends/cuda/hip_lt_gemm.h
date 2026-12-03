/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2024 The LCZero Authors
  Copyright (c) 2026 Advanced Micro Devices, Inc.

  Author: Jeff Daily <jeff.daily@amd.com>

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

// hipBLASLt path for the HIP backend's FP16 GEMMs (optional, opt-in).
//
// Background: hipBLAS FP16 GEMMs are served by rocBLAS. With a rocBLAS that was
// built without hipBLASLt, they can end up on generic Tensile kernels that do
// not use the matrix cores (gfx1201 with the CachyOS/Arch rocBLAS 5.8.0: about
// 12 TFLOPS), while hipBLASLt runs the same GEMMs on WMMA kernels (100-180
// TFLOPS). GEMMs are about 90% of the GPU time for transformer nets, so this
// matters end to end (t3-512x15x16h, Radeon AI PRO R9700: 2.8k -> 10.6k nps).
//
// Behavior:
//  * Opt-in at run time with LC0_HIP_LT=1.
//  * FP16 inputs and outputs, FP32 accumulation, top heuristic algorithm.
//  * Every entry point returns false when it cannot or should not handle a call
//    (disabled, unsupported shape, unaligned pointer, no algorithm, launch
//    failure). The caller then makes the original hipBLAS call.
//  * One context per (hipBLAS handle, device): a hipBLASLt handle, a zeroed
//    workspace and a plan cache keyed by problem shape. The heuristic query
//    runs once per shape.
//  * Graph capture: lc0 captures graphs, so these functions can run inside
//    stream capture. Nothing here synchronizes, and nothing is allocated while
//    a stream is being captured (a context is only created outside capture;
//    until then calls fall back to hipBLAS).
//  * Contexts are intentionally never destroyed: destroying HIP objects during
//    static destruction is unsafe, and the process releases them on exit.
//
// Environment variables:
//  LC0_HIP_LT=1                 enable this path (default: off)
//  LC0_HIP_LT_VERBOSE=1         print one line per newly created plan (stderr)
//  LC0_HIP_LT_BATCHED=native    EXPERIMENTAL: use hipBLASLt's own strided-
//                               batched kernels instead of a loop of plain
//                               GEMMs (see GemmStridedBatched)

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

namespace lczero {
namespace hip_backend {
namespace hip_lt {

constexpr size_t kWorkspaceBytes = 32u << 20;

inline bool EnvFlag(const char* name) {
  const char* e = std::getenv(name);
  return e && e[0] && e[0] != '0';
}

inline bool Enabled() {
  static const bool enabled = EnvFlag("LC0_HIP_LT");
  return enabled;
}

inline bool Verbose() {
  static const bool verbose = EnvFlag("LC0_HIP_LT_VERBOSE");
  return verbose;
}

inline bool NativeBatched() {
  static const bool native = [] {
    const char* e = std::getenv("LC0_HIP_LT_BATCHED");
    return e && std::strcmp(e, "native") == 0;
  }();
  return native;
}

struct Key {
  int ta, tb, m, n, k, lda, ldb, ldc, batch;
  long long sa, sb, sc;
  bool operator<(const Key& o) const {
    return std::tie(ta, tb, m, n, k, lda, ldb, ldc, batch, sa, sb, sc) <
           std::tie(o.ta, o.tb, o.m, o.n, o.k, o.lda, o.ldb, o.ldc, o.batch,
                    o.sa, o.sb, o.sc);
  }
};

struct Plan {
  bool ok = false;
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t a = nullptr;
  hipblasLtMatrixLayout_t b = nullptr;
  hipblasLtMatrixLayout_t c = nullptr;
  hipblasLtMatmulAlgo_t algo;
};

struct Context {
  std::mutex mutex;  // protects `plans` and serializes launches on the handle
  hipblasLtHandle_t handle = nullptr;  // nullptr: unusable, always fall back
  void* workspace = nullptr;
  std::map<Key, Plan> plans;
};

// True while the handle's stream is being captured into a graph.
inline bool IsCapturing(hipblasHandle_t handle) {
  hipStream_t stream = nullptr;
  if (hipblasGetStream(handle, &stream) != HIPBLAS_STATUS_SUCCESS) return false;
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &status) != hipSuccess) return false;
  return status != hipStreamCaptureStatusNone;
}

// Returns nullptr if a context would have to be created during capture.
inline Context* GetContext(hipblasHandle_t handle, bool capturing) {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) return nullptr;

  static std::mutex mutex;
  // Intentionally leaked, see the comment at the top of the file.
  static auto* contexts =
      new std::map<std::pair<hipblasHandle_t, int>, Context*>();

  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(handle, device);
  auto it = contexts->find(key);
  if (it != contexts->end()) return it->second;
  // hipMalloc/hipMemset are not allowed while capturing.
  if (capturing) return nullptr;

  Context* ctx = new Context();
  bool good = hipblasLtCreate(&ctx->handle) == HIPBLAS_STATUS_SUCCESS;
  if (good) {
    // Zeroed, so that algorithms keeping counters in the workspace start clean.
    good = hipMalloc(&ctx->workspace, kWorkspaceBytes) == hipSuccess &&
           hipMemset(ctx->workspace, 0, kWorkspaceBytes) == hipSuccess;
  }
  if (!good) {
    if (ctx->workspace) (void)hipFree(ctx->workspace);
    if (ctx->handle) (void)hipblasLtDestroy(ctx->handle);
    ctx->workspace = nullptr;
    ctx->handle = nullptr;
  }
  (*contexts)[key] = ctx;
  return ctx;
}

inline Plan FailedPlan(Plan& p) {
  if (p.a) hipblasLtMatrixLayoutDestroy(p.a);
  if (p.b) hipblasLtMatrixLayoutDestroy(p.b);
  if (p.c) hipblasLtMatrixLayoutDestroy(p.c);
  if (p.desc) hipblasLtMatmulDescDestroy(p.desc);
  p = Plan();
  return p;
}

inline Plan MakePlan(const Context& ctx, hipblasOperation_t ta,
                     hipblasOperation_t tb, int m, int n, int k, int lda,
                     int ldb, int ldc, long long sa, long long sb,
                     long long sc, int batch) {
  Plan p;
  // The matrix-core kernels expect "nice" sizes. Anything else stays on
  // hipBLAS. (n, the number of columns of B and C, may be anything.)
  if ((m | k | lda | ldb | ldc) & 7) return p;
  if ((sa | sb | sc) & 7) return p;

  auto ok = [](hipblasStatus_t s) { return s == HIPBLAS_STATUS_SUCCESS; };
  const bool a_t = ta != HIPBLAS_OP_N;
  const bool b_t = tb != HIPBLAS_OP_N;

  if (!ok(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)))
    return FailedPlan(p);
  if (!ok(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                          &ta, sizeof(ta))))
    return FailedPlan(p);
  if (!ok(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                          &tb, sizeof(tb))))
    return FailedPlan(p);

  // Column-major, as in BLAS: A is (a_t ? k x m : m x k), B is
  // (b_t ? n x k : k x n), C is m x n.
  if (!ok(hipblasLtMatrixLayoutCreate(&p.a, HIP_R_16F, a_t ? k : m, a_t ? m : k,
                                      lda)))
    return FailedPlan(p);
  if (!ok(hipblasLtMatrixLayoutCreate(&p.b, HIP_R_16F, b_t ? n : k, b_t ? k : n,
                                      ldb)))
    return FailedPlan(p);
  if (!ok(hipblasLtMatrixLayoutCreate(&p.c, HIP_R_16F, m, n, ldc)))
    return FailedPlan(p);

  if (batch > 1) {
    int32_t batch_count = batch;
    int64_t strides[3] = {sa, sb, sc};
    hipblasLtMatrixLayout_t layouts[3] = {p.a, p.b, p.c};
    for (int i = 0; i < 3; ++i) {
      if (!ok(hipblasLtMatrixLayoutSetAttribute(
              layouts[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count,
              sizeof(batch_count))))
        return FailedPlan(p);
      if (!ok(hipblasLtMatrixLayoutSetAttribute(
              layouts[i], HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
              &strides[i], sizeof(int64_t))))
        return FailedPlan(p);
    }
  }

  hipblasLtMatmulPreference_t pref;
  if (!ok(hipblasLtMatmulPreferenceCreate(&pref))) return FailedPlan(p);
  size_t workspace = kWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
      sizeof(workspace));

  hipblasLtMatmulHeuristicResult_t result;
  int returned = 0;
  const hipblasStatus_t status = hipblasLtMatmulAlgoGetHeuristic(
      ctx.handle, p.desc, p.a, p.b, p.c, p.c, pref, 1, &result, &returned);
  hipblasLtMatmulPreferenceDestroy(pref);
  if (!ok(status) || returned < 1) return FailedPlan(p);

  p.algo = result.algo;
  p.ok = true;
  return p;
}

// C = alpha * op(A) * op(B) + beta * C, optionally strided-batched
// (batch > 1). Returns true if hipBLASLt executed it, false means "use
// hipBLAS". Strides are in elements.
inline bool GemmImpl(hipblasHandle_t handle, hipblasOperation_t ta,
                     hipblasOperation_t tb, int m, int n, int k, float alpha,
                     const void* A, int lda, long long sa, const void* B,
                     int ldb, long long sb, float beta, void* C, int ldc,
                     long long sc, int batch) {
  if (!Enabled()) return false;
  // Vectorized matrix-core kernels expect 16-byte aligned operands.
  if ((reinterpret_cast<std::uintptr_t>(A) | reinterpret_cast<std::uintptr_t>(B) |
       reinterpret_cast<std::uintptr_t>(C)) &
      15)
    return false;

  Context* ctx = GetContext(handle, IsCapturing(handle));
  if (!ctx || !ctx->handle) return false;

  std::lock_guard<std::mutex> lock(ctx->mutex);
  const Key key{(int)ta, (int)tb, m, n, k, lda, ldb, ldc, batch, sa, sb, sc};
  auto it = ctx->plans.find(key);
  if (it == ctx->plans.end()) {
    Plan plan =
        MakePlan(*ctx, ta, tb, m, n, k, lda, ldb, ldc, sa, sb, sc, batch);
    if (Verbose()) {
      fprintf(stderr,
              "[hipblaslt] %s ta=%d tb=%d m=%d n=%d k=%d lda=%d ldb=%d "
              "ldc=%d batch=%d\n",
              plan.ok ? "USING   " : "FALLBACK", (int)ta, (int)tb, m, n, k, lda,
              ldb, ldc, batch);
    }
    it = ctx->plans.emplace(key, plan).first;
  }
  const Plan& p = it->second;
  if (!p.ok) return false;

  hipStream_t stream = nullptr;
  if (hipblasGetStream(handle, &stream) != HIPBLAS_STATUS_SUCCESS) return false;
  return hipblasLtMatmul(ctx->handle, p.desc, &alpha, A, p.a, B, p.b, &beta, C,
                         p.c, C, p.c, &p.algo, ctx->workspace, kWorkspaceBytes,
                         stream) == HIPBLAS_STATUS_SUCCESS;
}

// Plain GEMM.
inline bool Gemm(hipblasHandle_t handle, hipblasOperation_t ta,
                 hipblasOperation_t tb, int m, int n, int k, float alpha,
                 const void* A, int lda, const void* B, int ldb, float beta,
                 void* C, int ldc) {
  return GemmImpl(handle, ta, tb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta,
                  C, ldc, 0, 1);
}

// Strided-batched GEMM (lc0 uses it for the QKV projection: batch 3, with the
// input shared between the batches, i.e. sb == 0).
//
// By default this is run as a loop of plain GEMMs, which only needs the plain
// kernels. With LC0_HIP_LT_BATCHED=native, hipBLASLt's own strided-batched
// kernels are used instead (experimental).
//
// The loop is only used for beta == 0, so that if it fails part-way the
// hipBLAS fallback can safely redo the whole call.
inline bool GemmStridedBatched(hipblasHandle_t handle, hipblasOperation_t ta,
                               hipblasOperation_t tb, int m, int n, int k,
                               float alpha, const void* A, int lda,
                               long long sa, const void* B, int ldb,
                               long long sb, float beta, void* C, int ldc,
                               long long sc, int batch) {
  if (!Enabled()) return false;
  if (NativeBatched()) {
    return GemmImpl(handle, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb,
                    beta, C, ldc, sc, batch);
  }
  if (beta != 0.0f) return false;
  constexpr long long kHalfBytes = sizeof(__half);
  for (int i = 0; i < batch; ++i) {
    const auto Ai = static_cast<const char*>(A) + i * sa * kHalfBytes;
    const auto Bi = static_cast<const char*>(B) + i * sb * kHalfBytes;
    const auto Ci = static_cast<char*>(C) + i * sc * kHalfBytes;
    if (!Gemm(handle, ta, tb, m, n, k, alpha, Ai, lda, Bi, ldb, beta, Ci, ldc))
      return false;
  }
  return true;
}

}  // namespace hip_lt
}  // namespace hip_backend
}  // namespace lczero
