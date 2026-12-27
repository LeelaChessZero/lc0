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

#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lczero {
namespace hip_backend {
namespace {

constexpr size_t kWorkspaceBytes = 32 * 1024 * 1024;
constexpr size_t kMaxWorkspaceBytes = 256 * 1024 * 1024;
constexpr int kMaxHeuristicAlgos = 128;

template <typename Handle, typename Status, Status (*Destroy)(Handle)>
class ScopedHandle {
 public:
  ScopedHandle() = default;
  ~ScopedHandle() { Reset(); }
  ScopedHandle(const ScopedHandle&) = delete;
  ScopedHandle& operator=(const ScopedHandle&) = delete;

  Handle* GetAddress() { return &handle_; }
  Handle Get() const { return handle_; }
  explicit operator bool() const { return handle_ != nullptr; }
  void Reset() {
    if (handle_ != nullptr) {
      (void)Destroy(handle_);
      handle_ = nullptr;
    }
  }

 private:
  Handle handle_ = nullptr;
};

using ScopedLtHandle =
    ScopedHandle<hipblasLtHandle_t, hipblasStatus_t, hipblasLtDestroy>;
using ScopedMatmulDesc = ScopedHandle<hipblasLtMatmulDesc_t, hipblasStatus_t,
                                      hipblasLtMatmulDescDestroy>;
using ScopedMatrixLayout =
    ScopedHandle<hipblasLtMatrixLayout_t, hipblasStatus_t,
                 hipblasLtMatrixLayoutDestroy>;
using ScopedMatmulPreference =
    ScopedHandle<hipblasLtMatmulPreference_t, hipblasStatus_t,
                 hipblasLtMatmulPreferenceDestroy>;
using ScopedStream = ScopedHandle<hipStream_t, hipError_t, hipStreamDestroy>;
using ScopedEvent = ScopedHandle<hipEvent_t, hipError_t, hipEventDestroy>;

class ScopedDeviceMemory {
 public:
  ScopedDeviceMemory() = default;
  ~ScopedDeviceMemory() { Reset(); }
  ScopedDeviceMemory(const ScopedDeviceMemory&) = delete;
  ScopedDeviceMemory& operator=(const ScopedDeviceMemory&) = delete;

  hipError_t Allocate(size_t bytes) {
    Reset();
    return hipMalloc(&ptr_, bytes);
  }
  void* Get() const { return ptr_; }
  void Reset() {
    if (ptr_ != nullptr) {
      (void)hipFree(ptr_);
      ptr_ = nullptr;
    }
  }

 private:
  void* ptr_ = nullptr;
};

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

// Drain pending HIP errors and restore global capture mode. A single
// synchronize/getLastError leaves a sticky capture error behind after
// BuildPlan/autotune (hipError 901); loop until clean or exhausted.
// Synchronizing a capturing stream is illegal (hipError 900) and leaves a
// sticky 901 for the next launch; only clear the last error in that case.
void DrainHipState(hipStream_t stream = nullptr) {
  if (stream != nullptr) {
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) == hipSuccess &&
        status == hipStreamCaptureStatusActive) {
      (void)hipGetLastError();
      return;
    }
  }
  hipStreamCaptureMode mode = hipStreamCaptureModeGlobal;
  (void)hipThreadExchangeStreamCaptureMode(&mode);
  for (int i = 0; i < 10; ++i) {
    hipError_t e1 = stream != nullptr ? hipStreamSynchronize(stream)
                                      : hipDeviceSynchronize();
    hipError_t e2 = hipGetLastError();
    if (e1 == hipSuccess && e2 == hipSuccess) break;
  }
}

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

  bool operator==(const GemmKey& o) const = default;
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
    mix((static_cast<uint64_t>(key.ldc) << 32));
    mix(key.strideA);
    mix(key.strideB);
    mix(key.strideC);
    return h;
  }
};

struct MatrixDims {
  uint64_t rowsA, colsA;
  uint64_t rowsB, colsB;
};

inline MatrixDims ComputeDims(const GemmKey& key) {
  const auto transa = static_cast<hipblasOperation_t>(key.transa);
  const auto transb = static_cast<hipblasOperation_t>(key.transb);
  return {
      (transa == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.m)
                               : static_cast<uint64_t>(key.k),
      (transa == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.k)
                               : static_cast<uint64_t>(key.m),
      (transb == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.k)
                               : static_cast<uint64_t>(key.n),
      (transb == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.n)
                               : static_cast<uint64_t>(key.k),
  };
}

struct CachedPlan {
  int device = -1;
  bool valid = false;
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
  std::vector<hipblasLtMatmulAlgo_t> candidates;
  std::vector<size_t> candidate_workspace_sizes;
  ScopedMatmulDesc desc;
  ScopedMatrixLayout layA;
  ScopedMatrixLayout layB;
  ScopedMatrixLayout layC;

  ~CachedPlan() {
    if (device >= 0) (void)hipSetDevice(device);
    layC.Reset();
    layB.Reset();
    layA.Reset();
    desc.Reset();
  }
};

hipblasStatus_t CreateMatrixLayout(hipblasLtMatrixLayout_t* layout,
                                   hipDataType dtype, uint64_t rows,
                                   uint64_t cols, int64_t ld, int batchCount,
                                   int64_t stride) {
  hipblasStatus_t st = hipblasLtMatrixLayoutCreate(layout, dtype, rows, cols, ld);
  if (st != HIPBLAS_STATUS_SUCCESS || batchCount <= 1) return st;

  st = hipblasLtMatrixLayoutSetAttribute(
      *layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount,
      sizeof(batchCount));
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  return hipblasLtMatrixLayoutSetAttribute(
      *layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
      sizeof(stride));
}

hipblasStatus_t CreateMatmulDesc(hipblasLtMatmulDesc_t* desc,
                                 hipblasOperation_t transa,
                                 hipblasOperation_t transb) {
  hipblasStatus_t st =
      hipblasLtMatmulDescCreate(desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;

  st = hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                       &transa, sizeof(transa));
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  return hipblasLtMatmulDescSetAttribute(*desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                         &transb, sizeof(transb));
}

struct DeviceState {
  int device = -1;
  ScopedLtHandle lt_handle;
  ScopedDeviceMemory tune_ws;
  std::mutex handle_mutex;
  hipStream_t handle_stream = nullptr;
  bool handle_active = false;

  ~DeviceState() {
    if (device >= 0) {
      (void)hipSetDevice(device);
      (void)hipDeviceSynchronize();
    }
    tune_ws.Reset();
    lt_handle.Reset();
  }

  bool Init(int dev) {
    ScopedRelaxedCapture relaxed;
    device = dev;
    if (hipSetDevice(dev) != hipSuccess) return false;
    if (hipblasLtCreate(lt_handle.GetAddress()) != HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
    // tune_ws is allocated lazily (see EnsureTuneWorkspace): hipMalloc
    // during stream capture poisons the capture (901) for the next
    // hipblasLtMatmul, even though the heuristic still reports success.
    return true;
  }

  bool EnsureTuneWorkspace(hipStream_t stream = nullptr) {
    if (tune_ws.Get() != nullptr) return true;
    if (stream != nullptr) {
      hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(stream, &status) == hipSuccess &&
          status == hipStreamCaptureStatusActive) {
        return false;
      }
    }
    return tune_ws.Allocate(kWorkspaceBytes) == hipSuccess;
  }

  hipblasStatus_t Matmul(
      hipblasLtMatmulDesc_t desc, const void* alpha, const void* A,
      hipblasLtMatrixLayout_t Adesc, const void* B,
      hipblasLtMatrixLayout_t Bdesc, const void* beta, const void* C,
      hipblasLtMatrixLayout_t Cdesc, void* D,
      hipblasLtMatrixLayout_t Ddesc, const hipblasLtMatmulAlgo_t* algo,
      void* workspace, size_t workspaceSize, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(handle_mutex);
    if (handle_active && handle_stream != stream) {
      DrainHipState(stream);
    }
    hipblasStatus_t status =
        hipblasLtMatmul(lt_handle.Get(), desc, alpha, A, Adesc, B, Bdesc, beta,
                        C, Cdesc, D, Ddesc, algo, workspace, workspaceSize,
                        stream);
    handle_active = true;
    handle_stream = stream;
    return status;
  }

  hipblasStatus_t GetHeuristic(
      hipblasLtMatmulDesc_t desc, hipblasLtMatrixLayout_t Adesc,
      hipblasLtMatrixLayout_t Bdesc, hipblasLtMatrixLayout_t Cdesc,
      hipblasLtMatrixLayout_t Ddesc, hipblasLtMatmulPreference_t pref,
      int requestedAlgoCount,
      hipblasLtMatmulHeuristicResult_t heuristicResultsArray[],
      int* returnAlgoCount, hipStream_t stream = nullptr) {
    std::lock_guard<std::mutex> lock(handle_mutex);
    if (handle_active) {
      // Caller stream: if capturing, DrainHipState only clears the last
      // error; hipDeviceSynchronize during capture returns 900 and
      // poisons the next hipblasLtMatmul launch.
      DrainHipState(stream);
      handle_active = false;
    }
    return hipblasLtMatmulAlgoGetHeuristic(
        lt_handle.Get(), desc, Adesc, Bdesc, Cdesc, Ddesc, pref,
        requestedAlgoCount, heuristicResultsArray, returnAlgoCount);
  }
};

bool IsUsableResult(const hipblasLtMatmulHeuristicResult_t& result) {
  return result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= kWorkspaceBytes;
}

class HipblasLtManager {
 public:
  static HipblasLtManager& Instance() {
    static HipblasLtManager instance;
    return instance;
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

  const CachedPlan* GetOrBuildPlan(DeviceState* dev, const GemmKey& key,
                                   hipStream_t stream = nullptr) {
    {
      std::shared_lock<std::shared_mutex> lock(cache_mutex_);
      auto it = plan_cache_.find(key);
      if (it != plan_cache_.end()) return it->second.get();
    }

    auto ptr = BuildPlan(dev, key, stream);
    if (!ptr || !ptr->valid) return nullptr;

    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto [it, inserted] = plan_cache_.emplace(key, std::move(ptr));
    return it->second.get();
  }

 private:
  std::unique_ptr<CachedPlan> BuildPlan(DeviceState* dev, const GemmKey& key,
                                        hipStream_t stream = nullptr) {
    ScopedRelaxedCapture relaxed;
    auto plan = std::make_unique<CachedPlan>();
    plan->device = dev->device;

    const auto dims = ComputeDims(key);
    const auto transa = static_cast<hipblasOperation_t>(key.transa);
    const auto transb = static_cast<hipblasOperation_t>(key.transb);

    if (CreateMatrixLayout(plan->layA.GetAddress(),
                           static_cast<hipDataType>(key.aType), dims.rowsA,
                           dims.colsA, key.lda, key.batchCount,
                           key.strideA) != HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(plan->layB.GetAddress(),
                           static_cast<hipDataType>(key.bType), dims.rowsB,
                           dims.colsB, key.ldb, key.batchCount,
                           key.strideB) != HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(plan->layC.GetAddress(),
                           static_cast<hipDataType>(key.cType), key.m, key.n,
                           key.ldc, key.batchCount,
                           key.strideC) != HIPBLAS_STATUS_SUCCESS) {
      return plan;
    }

    if (CreateMatmulDesc(plan->desc.GetAddress(), transa, transb) !=
        HIPBLAS_STATUS_SUCCESS) {
      return plan;
    }

    ScopedMatmulPreference pref;
    if (hipblasLtMatmulPreferenceCreate(pref.GetAddress()) !=
        HIPBLAS_STATUS_SUCCESS) {
      return plan;
    }
    // Default max_workspace_bytes is 0 (no workspace allowed); allow
    // workspace so the heuristic can select algorithms for small odd n.
    {
      uint64_t max_ws = kMaxWorkspaceBytes;
      (void)hipblasLtMatmulPreferenceSetAttribute(
          pref.Get(), HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
          sizeof(max_ws));
    }

    std::vector<hipblasLtMatmulHeuristicResult_t> results(kMaxHeuristicAlgos);
    int returned = 0;
    hipblasStatus_t st = dev->GetHeuristic(
        plan->desc.Get(), plan->layA.Get(), plan->layB.Get(), plan->layC.Get(),
        plan->layC.Get(), pref.Get(), kMaxHeuristicAlgos, results.data(),
        &returned, stream);
    if ((st != HIPBLAS_STATUS_SUCCESS || returned <= 0 ||
         returned > kMaxHeuristicAlgos) && key.n <= 8) {
      // Empty preference can fail for small odd n; retry with no preference.
      st = dev->GetHeuristic(plan->desc.Get(), plan->layA.Get(),
                             plan->layB.Get(), plan->layC.Get(),
                             plan->layC.Get(), nullptr, kMaxHeuristicAlgos,
                             results.data(), &returned, stream);
    }
    if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0 ||
        returned > kMaxHeuristicAlgos) {
      return plan;
    }

    int best_idx = -1;
    for (int i = 0; i < returned; ++i) {
      if (IsUsableResult(results[i])) {
        best_idx = i;
        break;
      }
    }
    if (best_idx < 0 || !IsUsableResult(results[best_idx])) return plan;
    plan->algo = results[best_idx].algo;
    plan->workspace_size = results[best_idx].workspaceSize;
    // Keep every usable candidate (preferred first) so a Matmul that hits
    // a sticky capture error on one algo can retry the next one.
    std::vector<int> order;
    order.push_back(best_idx);
    for (int i = 0; i < returned; ++i) {
      if (i != best_idx && IsUsableResult(results[i])) order.push_back(i);
    }
    plan->candidates.reserve(order.size());
    plan->candidate_workspace_sizes.reserve(order.size());
    for (int idx : order) {
      plan->candidates.push_back(results[idx].algo);
      plan->candidate_workspace_sizes.push_back(results[idx].workspaceSize);
    }
    plan->valid = true;

    return plan;
  }

  std::shared_mutex dev_mutex_;
  std::unordered_map<int, std::unique_ptr<DeviceState>> devices_;

  std::shared_mutex cache_mutex_;
  std::unordered_map<GemmKey, std::unique_ptr<CachedPlan>, GemmKeyHash>
      plan_cache_;
};

}  // namespace

hipblasStatus_t HipblasLtGemm(hipblasHandle_t handle, hipblasOperation_t transa,
                              hipblasOperation_t transb, int m, int n, int k,
                              float alpha, const void* A, hipDataType aType,
                              int lda, long long int strideA, const void* B,
                              hipDataType bType, int ldb, long long int strideB,
                              float beta, void* C, hipDataType cType, int ldc,
                              long long int strideC, int batchCount) {
  if (m <= 0 || n <= 0 || k <= 0 || batchCount <= 0 ||
      ElementSize(aType) == 0 || ElementSize(bType) == 0 ||
      ElementSize(cType) == 0) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }

  hipStream_t stream = nullptr;
  hipblasStatus_t st = hipblasGetStream(handle, &stream);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;

  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return HIPBLAS_STATUS_INTERNAL_ERROR;
  }

  auto& mgr = HipblasLtManager::Instance();
  DeviceState* dev = mgr.GetDeviceState(device);
  if (dev == nullptr) return HIPBLAS_STATUS_NOT_INITIALIZED;

  const GemmKey key{device,
                    static_cast<int>(transa),
                    static_cast<int>(transb),
                    m,
                    n,
                    k,
                    static_cast<int>(aType),
                    lda,
                    batchCount > 1 ? strideA : 0,
                    static_cast<int>(bType),
                    ldb,
                    batchCount > 1 ? strideB : 0,
                    static_cast<int>(cType),
                    ldc,
                    batchCount > 1 ? strideC : 0,
                    batchCount};

  const CachedPlan* plan = mgr.GetOrBuildPlan(dev, key, stream);
  if (plan == nullptr || !plan->valid) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }

  // Drain pending errors (sticky capture errors need more than one clear)
  // before each caller-stream Matmul, and try candidates until one
  // succeeds. Workspace candidates reuse the persistent tune_ws buffer
  // with their exact workspaceSize, instead of a per-GEMM
  // hipMallocAsync(kWorkspaceBytes) that fails during capture.
  const auto& cand_algos = plan->candidates.empty()
                              ? std::vector<hipblasLtMatmulAlgo_t>{plan->algo}
                              : plan->candidates;
  const auto& cand_ws = plan->candidate_workspace_sizes.empty()
                            ? std::vector<size_t>{plan->workspace_size}
                            : plan->candidate_workspace_sizes;
  hipblasStatus_t last = HIPBLAS_STATUS_INTERNAL_ERROR;
  ScopedRelaxedCapture relaxed;
  for (size_t ci = 0; ci < cand_algos.size(); ++ci) {
    void* ws = nullptr;
    size_t ws_size = 0;
    if (ci < cand_ws.size() && cand_ws[ci] > 0) {
      if (!dev->EnsureTuneWorkspace(stream)) continue;
      ws = dev->tune_ws.Get();
      ws_size = cand_ws[ci];
      if (ws == nullptr) continue;
    }
    DrainHipState(stream);
    last = dev->Matmul(plan->desc.Get(), &alpha, A, plan->layA.Get(), B,
                       plan->layB.Get(), &beta, C, plan->layC.Get(), C,
                       plan->layC.Get(), &cand_algos[ci], ws, ws_size, stream);
    if (last == HIPBLAS_STATUS_SUCCESS) return last;
  }
  return last;
}

}  // namespace hip_backend
}  // namespace lczero

#endif  // defined(USE_HIP) && defined(USE_HIPBLASLT)
