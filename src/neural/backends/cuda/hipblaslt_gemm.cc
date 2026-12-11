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

#if defined(USE_HIP) && defined(USE_HIPBLASLT)

#include "neural/backends/cuda/hipblaslt_gemm.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace lczero {
namespace hip_backend {
namespace {

constexpr size_t kWorkspaceBytes = 32 * 1024 * 1024;
constexpr int kMaxHeuristicAlgos = 16;

// RAII guard that temporarily switches the calling thread's HIP stream capture
// mode to Relaxed so one-time initialization / autotuning on a private stream
// can run safely even if the caller's compute stream is currently capturing a
// HIP graph.
class ScopedRelaxedCapture {
 public:
  ScopedRelaxedCapture() {
    mode_ = hipStreamCaptureModeRelaxed;
    active_ = (hipThreadExchangeStreamCaptureMode(&mode_) == hipSuccess);
  }
  ~ScopedRelaxedCapture() {
    if (active_) {
      (void)hipThreadExchangeStreamCaptureMode(&mode_);
    }
  }

 private:
  hipStreamCaptureMode mode_ = hipStreamCaptureModeGlobal;
  bool active_ = false;
};

size_t ElementSize(hipDataType dt) {
  switch (dt) {
    case HIP_R_16F:
    case HIP_R_16BF:
      return 2;
    case HIP_R_32F:
      return 4;
    default:
      return 0;
  }
}

bool AutotuneEnabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("LC0_HIPBLASLT_AUTOTUNE");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

struct GemmKey {
  int device;
  int transa;
  int transb;
  int m;
  int n;
  int k;
  int aType;
  int lda;
  long long int strideA;
  int bType;
  int ldb;
  long long int strideB;
  int cType;
  int ldc;
  long long int strideC;
  int batchCount;
  int epilogue;
  int biasType;

  bool operator==(const GemmKey& o) const {
    return device == o.device && transa == o.transa && transb == o.transb &&
           m == o.m && n == o.n && k == o.k && aType == o.aType &&
           lda == o.lda && strideA == o.strideA && bType == o.bType &&
           ldb == o.ldb && strideB == o.strideB && cType == o.cType &&
           ldc == o.ldc && strideC == o.strideC && batchCount == o.batchCount &&
           epilogue == o.epilogue && biasType == o.biasType;
  }
};

struct GemmKeyHash {
  size_t operator()(const GemmKey& key) const {
    size_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
      h ^= static_cast<size_t>(v);
      h *= 1099511628211ULL;
    };
    mix(key.device);
    mix((static_cast<uint64_t>(key.transa) << 8) | key.transb);
    mix((static_cast<uint64_t>(key.m) << 32) | static_cast<uint32_t>(key.n));
    mix((static_cast<uint64_t>(key.k) << 32) |
        static_cast<uint32_t>(key.batchCount));
    mix((static_cast<uint64_t>(key.aType) << 16) |
        (static_cast<uint64_t>(key.bType) << 8) | key.cType);
    mix((static_cast<uint64_t>(key.lda) << 32) | static_cast<uint32_t>(key.ldb));
    mix((static_cast<uint64_t>(key.ldc) << 32) |
        static_cast<uint32_t>(key.epilogue));
    mix(static_cast<uint64_t>(key.strideA));
    mix(static_cast<uint64_t>(key.strideB));
    mix(static_cast<uint64_t>(key.strideC));
    mix(static_cast<uint64_t>(key.biasType));
    return h;
  }
};

struct CachedPlan {
  bool valid = false;
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t layA = nullptr;
  hipblasLtMatrixLayout_t layB = nullptr;
  hipblasLtMatrixLayout_t layC = nullptr;
};

hipblasStatus_t CreateMatrixLayout(hipblasLtMatrixLayout_t* layout,
                                   hipDataType dtype, uint64_t rows,
                                   uint64_t cols, int64_t ld, int batchCount,
                                   int64_t stride) {
  hipblasStatus_t st = hipblasLtMatrixLayoutCreate(layout, dtype, rows, cols, ld);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  if (batchCount > 1) {
    st = hipblasLtMatrixLayoutSetAttribute(
        *layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount,
        sizeof(batchCount));
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
    st = hipblasLtMatrixLayoutSetAttribute(
        *layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
        sizeof(stride));
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
  }
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t CreateMatmulDesc(hipblasLtMatmulDesc_t* desc,
                                 hipblasOperation_t transa,
                                 hipblasOperation_t transb,
                                 hipblasLtEpilogue_t epilogue,
                                 const void* bias, hipDataType biasType) {
  hipblasStatus_t st =
      hipblasLtMatmulDescCreate(desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  st = hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                       &transa, sizeof(transa));
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  st = hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                       &transb, sizeof(transb));
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  if (epilogue != HIPBLASLT_EPILOGUE_DEFAULT) {
    st = hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_EPILOGUE,
                                         &epilogue, sizeof(epilogue));
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
  }
  if (bias != nullptr) {
    st = hipblasLtMatmulDescSetAttribute(
        *desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
    st = hipblasLtMatmulDescSetAttribute(
        *desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType,
        sizeof(biasType));
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
  }
  return HIPBLAS_STATUS_SUCCESS;
}

struct DeviceState {
  int device = 0;
  hipblasLtHandle_t lt_handle = nullptr;
  hipStream_t tune_stream = nullptr;
  hipEvent_t ev_start = nullptr;
  hipEvent_t ev_stop = nullptr;
  void* tune_ws = nullptr;

  // Scratch buffers used exclusively for one-time algorithm autotuning.
  void* tune_buf = nullptr;
  size_t tune_buf_bytes = 0;
  std::mutex tune_mutex;

  // Per-stream workspace buffers (allows concurrent multi_stream execution).
  std::mutex ws_mutex;
  std::unordered_map<hipStream_t, void*> stream_workspaces;

  bool Init(int dev) {
    ScopedRelaxedCapture relaxed;
    device = dev;
    if (hipSetDevice(dev) != hipSuccess) return false;
    if (hipblasLtCreate(&lt_handle) != HIPBLAS_STATUS_SUCCESS) return false;
    if (hipStreamCreateWithFlags(&tune_stream, hipStreamNonBlocking) !=
        hipSuccess) {
      return false;
    }
    if (hipEventCreate(&ev_start) != hipSuccess) return false;
    if (hipEventCreate(&ev_stop) != hipSuccess) return false;
    if (hipMalloc(&tune_ws, kWorkspaceBytes) != hipSuccess) return false;
    return true;
  }

  void* GetWorkspace(hipStream_t stream) {
    {
      std::lock_guard<std::mutex> lock(ws_mutex);
      auto it = stream_workspaces.find(stream);
      if (it != stream_workspaces.end()) return it->second;
    }
    ScopedRelaxedCapture relaxed;
    void* ws = nullptr;
    if (hipMalloc(&ws, kWorkspaceBytes) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lock(ws_mutex);
    auto [it, inserted] = stream_workspaces.emplace(stream, ws);
    if (!inserted) {
      (void)hipFree(ws);
      return it->second;
    }
    return ws;
  }

  bool EnsureTuneBuffer(size_t bytes) {
    if (bytes <= tune_buf_bytes) return true;
    if (tune_buf != nullptr) {
      (void)hipFree(tune_buf);
      tune_buf = nullptr;
      tune_buf_bytes = 0;
    }
    if (hipMalloc(&tune_buf, bytes) != hipSuccess) return false;
    if (hipMemsetAsync(tune_buf, 0, bytes, tune_stream) != hipSuccess) {
      return false;
    }
    tune_buf_bytes = bytes;
    return true;
  }
};

class HipblasLtManager {
 public:
  // Intentionally leaked singleton so HIP/hipBLASLt teardown never races with
  // static destruction after main() exits.
  static HipblasLtManager& Instance() {
    static HipblasLtManager* instance = new HipblasLtManager();
    return *instance;
  }

  DeviceState* GetDeviceState(int device) {
    {
      std::shared_lock<std::shared_mutex> lock(dev_mutex_);
      auto it = devices_.find(device);
      if (it != devices_.end()) return it->second.get();
    }
    std::unique_lock<std::shared_mutex> lock(dev_mutex_);
    auto it = devices_.find(device);
    if (it != devices_.end()) return it->second.get();
    auto state = std::make_unique<DeviceState>();
    if (!state->Init(device)) return nullptr;
    DeviceState* ptr = state.get();
    devices_.emplace(device, std::move(state));
    return ptr;
  }

  const CachedPlan* GetOrBuildPlan(DeviceState* dev, const GemmKey& key) {
    {
      std::shared_lock<std::shared_mutex> lock(cache_mutex_);
      auto it = plan_cache_.find(key);
      if (it != plan_cache_.end()) return &it->second;
    }

    CachedPlan plan = BuildPlan(dev, key);

    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto [it, inserted] = plan_cache_.emplace(key, plan);
    if (!inserted) {
      // Another thread built the same plan concurrently; free our duplicate.
      if (plan.desc) (void)hipblasLtMatmulDescDestroy(plan.desc);
      if (plan.layA) (void)hipblasLtMatrixLayoutDestroy(plan.layA);
      if (plan.layB) (void)hipblasLtMatrixLayoutDestroy(plan.layB);
      if (plan.layC) (void)hipblasLtMatrixLayoutDestroy(plan.layC);
    }
    return &it->second;
  }

 private:
  CachedPlan BuildPlan(DeviceState* dev, const GemmKey& key) {
    ScopedRelaxedCapture relaxed;
    CachedPlan plan;

    const auto transa = static_cast<hipblasOperation_t>(key.transa);
    const auto transb = static_cast<hipblasOperation_t>(key.transb);
    const auto aType = static_cast<hipDataType>(key.aType);
    const auto bType = static_cast<hipDataType>(key.bType);
    const auto cType = static_cast<hipDataType>(key.cType);
    const auto biasType = static_cast<hipDataType>(key.biasType);
    const auto epilogue = static_cast<hipblasLtEpilogue_t>(key.epilogue);

    const uint64_t rowsA = (transa == HIPBLAS_OP_N) ? key.m : key.k;
    const uint64_t colsA = (transa == HIPBLAS_OP_N) ? key.k : key.m;
    const uint64_t rowsB = (transb == HIPBLAS_OP_N) ? key.k : key.n;
    const uint64_t colsB = (transb == HIPBLAS_OP_N) ? key.n : key.k;

    if (CreateMatrixLayout(&plan.layA, aType, rowsA, colsA, key.lda,
                           key.batchCount, key.strideA) !=
            HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(&plan.layB, bType, rowsB, colsB, key.ldb,
                           key.batchCount, key.strideB) !=
            HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(&plan.layC, cType, key.m, key.n, key.ldc,
                           key.batchCount, key.strideC) !=
            HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(plan);
      return {};
    }

    // For epilogues that require a bias pointer, pass a non-null placeholder
    // during heuristic lookup; execution sets the real bias pointer per call.
    const bool has_bias = (epilogue == HIPBLASLT_EPILOGUE_BIAS ||
                           epilogue == HIPBLASLT_EPILOGUE_RELU_BIAS ||
                           epilogue == HIPBLASLT_EPILOGUE_GELU_BIAS);
    const void* placeholder_bias = has_bias ? dev->tune_ws : nullptr;

    if (CreateMatmulDesc(&plan.desc, transa, transb, epilogue, placeholder_bias,
                         biasType) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(plan);
      return {};
    }

    hipblasLtMatmulPreference_t pref = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(plan);
      return {};
    }
    const size_t max_ws = kWorkspaceBytes;
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
        sizeof(max_ws));

    hipblasLtMatmulHeuristicResult_t results[kMaxHeuristicAlgos];
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        dev->lt_handle, plan.desc, plan.layA, plan.layB, plan.layC, plan.layC,
        pref, kMaxHeuristicAlgos, results, &returned);
    (void)hipblasLtMatmulPreferenceDestroy(pref);

    if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
      DestroyPlan(plan);
      return {};
    }

    int best_idx = 0;
    if (returned > 1 && AutotuneEnabled()) {
      best_idx = Autotune(dev, key, plan, results, returned, has_bias);
    }

    plan.algo = results[best_idx].algo;
    plan.workspace_size = results[best_idx].workspaceSize;
    plan.valid = true;
    return plan;
  }

  int Autotune(DeviceState* dev, const GemmKey& key, const CachedPlan& plan,
               const hipblasLtMatmulHeuristicResult_t* results, int count,
               bool has_bias) {
    std::lock_guard<std::mutex> lock(dev->tune_mutex);

    const auto transa = static_cast<hipblasOperation_t>(key.transa);
    const auto transb = static_cast<hipblasOperation_t>(key.transb);
    const auto aType = static_cast<hipDataType>(key.aType);
    const auto bType = static_cast<hipDataType>(key.bType);
    const auto cType = static_cast<hipDataType>(key.cType);
    const auto biasType = static_cast<hipDataType>(key.biasType);

    const uint64_t rowsA = (transa == HIPBLAS_OP_N) ? key.m : key.k;
    const uint64_t colsA = (transa == HIPBLAS_OP_N) ? key.k : key.m;
    const uint64_t rowsB = (transb == HIPBLAS_OP_N) ? key.k : key.n;
    const uint64_t colsB = (transb == HIPBLAS_OP_N) ? key.n : key.k;

    const size_t elemA = ElementSize(aType);
    const size_t elemB = ElementSize(bType);
    const size_t elemC = ElementSize(cType);
    const size_t elemBias = ElementSize(biasType);
    if (elemA == 0 || elemB == 0 || elemC == 0) return 0;

    // Compact strides keep tuning memory bounded even when the caller spaces
    // strided outputs far apart (e.g. QKV with max_batch_size stride = 128 MB).
    auto compact_stride = [](int64_t orig_stride, int64_t ld, uint64_t cols) {
      if (orig_stride == 0) return static_cast<int64_t>(0);
      int64_t min_elems = ld * static_cast<int64_t>(cols);
      return (min_elems + 255) & ~static_cast<int64_t>(255);
    };

    const int64_t sA =
        key.batchCount > 1 ? compact_stride(key.strideA, key.lda, colsA) : 0;
    const int64_t sB =
        key.batchCount > 1 ? compact_stride(key.strideB, key.ldb, colsB) : 0;
    const int64_t sC =
        key.batchCount > 1 ? compact_stride(key.strideC, key.ldc, key.n) : 0;

    auto align256 = [](size_t v) { return (v + 255) & ~static_cast<size_t>(255); };

    const size_t elemsA =
        (sA > 0 ? static_cast<size_t>(sA) * key.batchCount
                : static_cast<size_t>(key.lda) * colsA);
    const size_t elemsB =
        (sB > 0 ? static_cast<size_t>(sB) * key.batchCount
                : static_cast<size_t>(key.ldb) * colsB);
    const size_t elemsC =
        (sC > 0 ? static_cast<size_t>(sC) * key.batchCount
                : static_cast<size_t>(key.ldc) * key.n);

    const size_t bytesA = align256(elemsA * elemA);
    const size_t bytesB = align256(elemsB * elemB);
    const size_t bytesC = align256(elemsC * elemC);
    const size_t bytesBias = has_bias ? align256(key.m * elemBias) : 0;
    const size_t totalBytes = bytesA + bytesB + bytesC + bytesBias;

    // Guard against huge allocations if an unusually large shape appears.
    constexpr size_t kMaxTuneBytes = 256 * 1024 * 1024;
    if (totalBytes > kMaxTuneBytes || !dev->EnsureTuneBuffer(totalBytes)) {
      return 0;
    }

    auto* base = static_cast<uint8_t*>(dev->tune_buf);
    void* ptrA = base;
    void* ptrB = base + bytesA;
    void* ptrC = base + bytesA + bytesB;
    void* ptrBias = has_bias ? (base + bytesA + bytesB + bytesC) : nullptr;

    hipblasLtMatrixLayout_t layA = plan.layA;
    hipblasLtMatrixLayout_t layB = plan.layB;
    hipblasLtMatrixLayout_t layC = plan.layC;
    bool custom_layouts =
        (key.batchCount > 1 &&
         (sA != key.strideA || sB != key.strideB || sC != key.strideC));
    if (custom_layouts) {
      layA = layB = layC = nullptr;
      if (CreateMatrixLayout(&layA, aType, rowsA, colsA, key.lda,
                             key.batchCount, sA) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(&layB, bType, rowsB, colsB, key.ldb,
                             key.batchCount, sB) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(&layC, cType, key.m, key.n, key.ldc,
                             key.batchCount, sC) != HIPBLAS_STATUS_SUCCESS) {
        if (layA) (void)hipblasLtMatrixLayoutDestroy(layA);
        if (layB) (void)hipblasLtMatrixLayoutDestroy(layB);
        if (layC) (void)hipblasLtMatrixLayoutDestroy(layC);
        return 0;
      }
    }

    hipblasLtMatmulDesc_t desc = plan.desc;
    if (has_bias) {
      desc = nullptr;
      if (CreateMatmulDesc(&desc, transa, transb,
                           static_cast<hipblasLtEpilogue_t>(key.epilogue),
                           ptrBias, biasType) != HIPBLAS_STATUS_SUCCESS) {
        if (custom_layouts) {
          (void)hipblasLtMatrixLayoutDestroy(layA);
          (void)hipblasLtMatrixLayoutDestroy(layB);
          (void)hipblasLtMatrixLayoutDestroy(layC);
        }
        return 0;
      }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    float best_ms = std::numeric_limits<float>::max();
    int best_idx = 0;

    // Warm up the GPU clocks and hipBLASLt module loader before timing
    // candidate 0 so early candidates aren't penalized by cold clocks.
    for (int i = 0; i < count; ++i) {
      if (results[i].state == HIPBLAS_STATUS_SUCCESS &&
          results[i].workspaceSize <= kWorkspaceBytes) {
        (void)hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB,
                              layB, &beta, ptrC, layC, ptrC, layC,
                              &results[i].algo, dev->tune_ws, kWorkspaceBytes,
                              dev->tune_stream);
        (void)hipStreamSynchronize(dev->tune_stream);
        break;
      }
    }

    for (int i = 0; i < count; ++i) {
      if (results[i].state != HIPBLAS_STATUS_SUCCESS) continue;
      if (results[i].workspaceSize > kWorkspaceBytes) continue;

      // 2 warmup + 4 timed iterations reliably separate fast WMMA tiles from
      // suboptimal candidates even for small shapes and dynamic GPU clocks.
      hipblasStatus_t st = HIPBLAS_STATUS_SUCCESS;
      for (int w = 0; w < 2; ++w) {
        st = hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB,
                             layB, &beta, ptrC, layC, ptrC, layC,
                             &results[i].algo, dev->tune_ws, kWorkspaceBytes,
                             dev->tune_stream);
        if (st != HIPBLAS_STATUS_SUCCESS) break;
      }
      if (st != HIPBLAS_STATUS_SUCCESS) continue;

      if (hipEventRecord(dev->ev_start, dev->tune_stream) != hipSuccess) break;
      constexpr int kIters = 4;
      for (int it = 0; it < kIters; ++it) {
        st = hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB,
                             layB, &beta, ptrC, layC, ptrC, layC,
                             &results[i].algo, dev->tune_ws, kWorkspaceBytes,
                             dev->tune_stream);
        if (st != HIPBLAS_STATUS_SUCCESS) break;
      }
      if (st != HIPBLAS_STATUS_SUCCESS) continue;
      if (hipEventRecord(dev->ev_stop, dev->tune_stream) != hipSuccess) break;
      if (hipEventSynchronize(dev->ev_stop) != hipSuccess) break;

      float ms = 0.0f;
      if (hipEventElapsedTime(&ms, dev->ev_start, dev->ev_stop) == hipSuccess &&
          ms > 0.0f && ms < best_ms) {
        best_ms = ms;
        best_idx = i;
      }
    }

    if (has_bias && desc != nullptr) {
      (void)hipblasLtMatmulDescDestroy(desc);
    }
    if (custom_layouts) {
      (void)hipblasLtMatrixLayoutDestroy(layA);
      (void)hipblasLtMatrixLayoutDestroy(layB);
      (void)hipblasLtMatrixLayoutDestroy(layC);
    }
    return best_idx;
  }

  static void DestroyPlan(CachedPlan& plan) {
    if (plan.desc) (void)hipblasLtMatmulDescDestroy(plan.desc);
    if (plan.layA) (void)hipblasLtMatrixLayoutDestroy(plan.layA);
    if (plan.layB) (void)hipblasLtMatrixLayoutDestroy(plan.layB);
    if (plan.layC) (void)hipblasLtMatrixLayoutDestroy(plan.layC);
    plan = {};
  }

  std::shared_mutex dev_mutex_;
  std::unordered_map<int, std::unique_ptr<DeviceState>> devices_;

  std::shared_mutex cache_mutex_;
  std::unordered_map<GemmKey, CachedPlan, GemmKeyHash> plan_cache_;
};

}  // namespace

hipblasStatus_t HipblasLtGemm(
    hipblasHandle_t handle, hipblasOperation_t transa,
    hipblasOperation_t transb, int m, int n, int k, float alpha, const void* A,
    hipDataType aType, int lda, long long int strideA, const void* B,
    hipDataType bType, int ldb, long long int strideB, float beta, void* C,
    hipDataType cType, int ldc, long long int strideC, int batchCount,
    const void* bias, hipDataType biasType, hipblasLtEpilogue_t epilogue) {
  if (m <= 0 || n <= 0 || k <= 0 || batchCount <= 0) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }
  if (ElementSize(aType) == 0 || ElementSize(bType) == 0 ||
      ElementSize(cType) == 0) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }

  hipStream_t stream = nullptr;
  hipblasStatus_t st = hipblasGetStream(handle, &stream);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;

  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) return HIPBLAS_STATUS_INTERNAL_ERROR;

  auto& mgr = HipblasLtManager::Instance();
  DeviceState* dev = mgr.GetDeviceState(device);
  if (dev == nullptr) return HIPBLAS_STATUS_NOT_INITIALIZED;

  const GemmKey key{
      device,  static_cast<int>(transa), static_cast<int>(transb),
      m,       n,                        k,
      static_cast<int>(aType),           lda,
      batchCount > 1 ? strideA : 0,      static_cast<int>(bType),
      ldb,     batchCount > 1 ? strideB : 0,
      static_cast<int>(cType),           ldc,
      batchCount > 1 ? strideC : 0,      batchCount,
      static_cast<int>(epilogue),        static_cast<int>(biasType),
  };

  const CachedPlan* plan = mgr.GetOrBuildPlan(dev, key);
  if (plan == nullptr || !plan->valid) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }

  void* ws = nullptr;
  size_t ws_size = 0;
  if (plan->workspace_size > 0) {
    ws = dev->GetWorkspace(stream);
    if (ws == nullptr) return HIPBLAS_STATUS_ALLOC_FAILED;
    ws_size = kWorkspaceBytes;
  }

  if (bias != nullptr) {
    hipblasLtMatmulDesc_t desc = nullptr;
    st = CreateMatmulDesc(&desc, transa, transb, epilogue, bias, biasType);
    if (st != HIPBLAS_STATUS_SUCCESS) return st;
    st = hipblasLtMatmul(dev->lt_handle, desc, &alpha, A, plan->layA, B,
                         plan->layB, &beta, C, plan->layC, C, plan->layC,
                         &plan->algo, ws, ws_size, stream);
    (void)hipblasLtMatmulDescDestroy(desc);
    return st;
  }

  return hipblasLtMatmul(dev->lt_handle, plan->desc, &alpha, A, plan->layA, B,
                         plan->layB, &beta, C, plan->layC, C, plan->layC,
                         &plan->algo, ws, ws_size, stream);
}

}  // namespace hip_backend
}  // namespace lczero

#endif  // defined(USE_HIP) && defined(USE_HIPBLASLT)
