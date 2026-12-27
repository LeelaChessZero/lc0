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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace lczero {
namespace hip_backend {
namespace {

constexpr size_t kWorkspaceBytes = 32 * 1024 * 1024;
constexpr size_t kMaxTuneBytes = 256 * 1024 * 1024;
constexpr int kMaxHeuristicAlgos = 128;
constexpr int kWideScreenThreshold = 32;
constexpr int kWideScreenKeep = 32;
constexpr int kTuneWarmupIters = 3;
constexpr int kTuneScreenIters = 3;
constexpr int kTuneFinalists = 4;
constexpr int kTuneTimedIters = 15;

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

inline size_t Align256(size_t v) {
  return (v + 255u) & ~static_cast<size_t>(255u);
}

inline int64_t CompactStride(int64_t orig_stride, int64_t ld, uint64_t cols) {
  if (orig_stride == 0) return 0;
  const int64_t min_elems = ld * static_cast<int64_t>(cols);
  return (min_elems + 255) & ~static_cast<int64_t>(255);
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

bool AutotuneEnabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("LC0_HIPBLASLT_AUTOTUNE");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool ShouldAutotune(int /*m*/, int /*n*/, int /*k*/, int /*batchCount*/) {
  // Autotune on the tune stream leaves a capture error that breaks the
  // following caller-stream Matmul for small odd n (e.g. n=5); use the
  // first usable heuristic algo instead.
  return false;
}

std::string AutotuneCachePath() {
  static const std::string path = []() {
    if (const char* env = std::getenv("LC0_HIPBLASLT_AUTOTUNE_CACHE")) {
      if (env[0] == '0' && env[1] == '\0') return std::string();
      return std::string(env);
    }
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    const char* home = std::getenv("HOME");
    std::string base;
    if (xdg != nullptr && xdg[0] != '\0') {
      base = xdg;
    } else if (home != nullptr && home[0] != '\0') {
      base = std::string(home) + "/.cache";
    } else {
      base = "/tmp";
    }
    return base + "/lc0/hipblaslt-algos-v1.bin";
  }();
  return path;
}

constexpr uint64_t kCacheMagic = 0x4C4330484C5441ULL;
constexpr uint64_t kCacheVersion = 1;

struct CacheRecord {
  uint64_t gpu_hash;
  int64_t fields[15];
  hipblasLtMatmulAlgo_t algo{};
  uint64_t workspace_size;
};
static_assert(std::is_trivially_copyable_v<CacheRecord>);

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

  bool operator==(const GemmKey& o) const {
    return device == o.device && transa == o.transa && transb == o.transb &&
           m == o.m && n == o.n && k == o.k && aType == o.aType &&
           lda == o.lda && strideA == o.strideA && bType == o.bType &&
           ldb == o.ldb && strideB == o.strideB && cType == o.cType &&
           ldc == o.ldc && strideC == o.strideC && batchCount == o.batchCount;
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
  uint64_t gpu_hash = 0;
  ScopedLtHandle lt_handle;
  ScopedStream tune_stream;
  ScopedEvent ev_start;
  ScopedEvent ev_stop;
  ScopedDeviceMemory tune_ws;
  ScopedDeviceMemory tune_buf;
  size_t tune_buf_bytes = 0;
  std::mutex tune_mutex;
  std::mutex handle_mutex;
  hipStream_t handle_stream = nullptr;
  bool handle_active = false;

  ~DeviceState() {
    if (device >= 0) {
      (void)hipSetDevice(device);
      (void)hipDeviceSynchronize();
    }
    tune_buf.Reset();
    tune_ws.Reset();
    ev_stop.Reset();
    ev_start.Reset();
    tune_stream.Reset();
    lt_handle.Reset();
  }

  bool Init(int dev) {
    ScopedRelaxedCapture relaxed;
    device = dev;
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    uint64_t h = 14695981039346656037ULL;
    for (const char* p = prop.name; *p != '\0'; ++p) {
      h ^= static_cast<uint8_t>(*p);
      h *= 1099511628211ULL;
    }
    gpu_hash = h;
    if (hipblasLtCreate(lt_handle.GetAddress()) != HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
    if (hipStreamCreateWithFlags(tune_stream.GetAddress(),
                                 hipStreamNonBlocking) != hipSuccess) {
      return false;
    }
    if (hipEventCreate(ev_start.GetAddress()) != hipSuccess) return false;
    if (hipEventCreate(ev_stop.GetAddress()) != hipSuccess) return false;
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

  bool EnsureTuneBuffer(size_t bytes) {
    if (bytes <= tune_buf_bytes) return true;
    if (tune_stream) (void)hipStreamSynchronize(tune_stream.Get());
    tune_buf.Reset();
    tune_buf_bytes = 0;
    if (tune_buf.Allocate(bytes) != hipSuccess) return false;
    if (hipMemsetAsync(tune_buf.Get(), 0, bytes, tune_stream.Get()) !=
        hipSuccess) {
      tune_buf.Reset();
      return false;
    }
    tune_buf_bytes = bytes;
    return true;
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

bool EnsureCacheDirectory(const std::string& path) {
  try {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    return true;
  } catch (...) {
    return false;
  }
}

class CacheFileLock {
 public:
  explicit CacheFileLock(const std::string& path) {
    const std::string lock_path = path + ".lock";
#if defined(_WIN32)
    handle_ = CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                          OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) return;
    OVERLAPPED overlapped{};
    if (!LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD,
                    &overlapped)) {
      CloseHandle(handle_);
      handle_ = INVALID_HANDLE_VALUE;
    }
#else
    const int fd = open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0) return;
    if (flock(fd, LOCK_EX) == 0) {
      fd_ = fd;
    } else {
      close(fd);
    }
#endif
  }
  ~CacheFileLock() {
#if defined(_WIN32)
    if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
    if (fd_ >= 0) close(fd_);
#endif
  }
  CacheFileLock(const CacheFileLock&) = delete;
  CacheFileLock& operator=(const CacheFileLock&) = delete;
  bool locked() const {
#if defined(_WIN32)
    return handle_ != INVALID_HANDLE_VALUE;
#else
    return fd_ >= 0;
#endif
  }

 private:
#if defined(_WIN32)
  HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
  int fd_ = -1;
#endif
};

bool ReplaceFile(const std::string& from, const std::string& to) {
#if defined(_WIN32)
  return MoveFileExA(from.c_str(), to.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
  return std::rename(from.c_str(), to.c_str()) == 0;
#endif
}

struct CachedAlgo {
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
};

struct AutotuneContext {
  DeviceState* dev;
  hipblasLtMatmulDesc_t desc;
  void* ptrA;
  void* ptrB;
  void* ptrC;
  hipblasLtMatrixLayout_t layA;
  hipblasLtMatrixLayout_t layB;
  hipblasLtMatrixLayout_t layC;
  const hipblasLtMatmulHeuristicResult_t* results;
  int count;
};

bool IsUsableResult(const hipblasLtMatmulHeuristicResult_t& result) {
  return result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= kWorkspaceBytes;
}

hipblasStatus_t RunAutotuneMatmul(AutotuneContext& ctx,
                                  const hipblasLtMatmulAlgo_t& algo) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  return ctx.dev->Matmul(
      ctx.desc, &alpha, ctx.ptrA, ctx.layA, ctx.ptrB, ctx.layB, &beta, ctx.ptrC,
      ctx.layC, ctx.ptrC, ctx.layC, &algo, ctx.dev->tune_ws.Get(),
      kWorkspaceBytes, ctx.dev->tune_stream.Get());
}

float TimeAlgoMedian(AutotuneContext& ctx,
                     const hipblasLtMatmulAlgo_t& algo, int iters) {
  std::vector<float> samples;
  samples.reserve(iters);
  for (int it = 0; it < iters; ++it) {
    if (hipEventRecord(ctx.dev->ev_start.Get(), ctx.dev->tune_stream.Get()) !=
            hipSuccess ||
        RunAutotuneMatmul(ctx, algo) != HIPBLAS_STATUS_SUCCESS ||
        hipEventRecord(ctx.dev->ev_stop.Get(), ctx.dev->tune_stream.Get()) !=
            hipSuccess ||
        hipEventSynchronize(ctx.dev->ev_stop.Get()) != hipSuccess) {
      break;
    }
    float ms = 0.0f;
    if (hipEventElapsedTime(&ms, ctx.dev->ev_start.Get(),
                            ctx.dev->ev_stop.Get()) == hipSuccess &&
        ms > 0.0f) {
      samples.push_back(ms);
    }
  }
  if (samples.empty()) return -1.0f;
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

std::vector<int> SelectCandidates(AutotuneContext& ctx) {
  std::vector<int> candidates;
  candidates.reserve(ctx.count);
  if (ctx.count > kWideScreenThreshold) {
    std::vector<std::pair<float, int>> pre;
    pre.reserve(ctx.count);
    for (int i = 0; i < ctx.count; ++i) {
      if (!IsUsableResult(ctx.results[i])) continue;
      const float med = TimeAlgoMedian(ctx, ctx.results[i].algo, 3);
      if (med > 0.0f) pre.emplace_back(med, i);
    }
    std::sort(pre.begin(), pre.end());
    const int keep = std::min(kWideScreenKeep, static_cast<int>(pre.size()));
    for (int i = 0; i < keep; ++i) candidates.push_back(pre[i].second);
  } else {
    for (int i = 0; i < ctx.count; ++i) candidates.push_back(i);
  }
  return candidates;
}

class HipblasLtManager {
 public:
  static HipblasLtManager& Instance() {
    static HipblasLtManager instance;
    return instance;
  }

  HipblasLtManager() { LoadCache(); }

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
  static GemmKey FileKey(const GemmKey& key) {
    GemmKey gk = key;
    gk.device = 0;
    return gk;
  }

  void ReadCacheFile(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return;
    uint64_t hdr[2] = {0, 0};
    if (std::fread(hdr, sizeof(hdr), 1, f) == 1 &&
        hdr[0] == kCacheMagic && hdr[1] == kCacheVersion) {
      CacheRecord rec{};
      while (std::fread(&rec, sizeof(rec), 1, f) == 1) {
        if (rec.workspace_size > kWorkspaceBytes) continue;
        const GemmKey gk{
            0,   static_cast<int>(rec.fields[0]),
            static_cast<int>(rec.fields[1]),
            static_cast<int>(rec.fields[2]),
            static_cast<int>(rec.fields[3]),
            static_cast<int>(rec.fields[4]),
            static_cast<int>(rec.fields[5]),
            static_cast<int>(rec.fields[6]),
            rec.fields[7],  static_cast<int>(rec.fields[8]),
            static_cast<int>(rec.fields[9]),
            rec.fields[10], static_cast<int>(rec.fields[11]),
            static_cast<int>(rec.fields[12]),
            rec.fields[13], static_cast<int>(rec.fields[14])};
        algo_cache_[rec.gpu_hash][gk] = CachedAlgo{rec.algo,
                                                   rec.workspace_size};
      }
    }
    (void)std::fclose(f);
  }

  bool WriteCacheFile(const std::string& path) {
    const std::string temp_path = path + ".tmp";
    FILE* f = std::fopen(temp_path.c_str(), "wb");
    if (f == nullptr) return false;
    const uint64_t hdr[2] = {kCacheMagic, kCacheVersion};
    bool ok = std::fwrite(hdr, sizeof(hdr), 1, f) == 1;
    for (const auto& [gpu_hash, entries] : algo_cache_) {
      for (const auto& [key, cached] : entries) {
        CacheRecord rec{};
        rec.gpu_hash = gpu_hash;
        const int64_t vals[15] = {
            key.transa, key.transb, key.m,       key.n,
            key.k,      key.aType,  key.lda,     key.strideA,
            key.bType,  key.ldb,     key.strideB, key.cType,
            key.ldc,    key.strideC, key.batchCount};
        std::memcpy(rec.fields, vals, sizeof(vals));
        rec.algo = cached.algo;
        rec.workspace_size = cached.workspace_size;
        if (ok && std::fwrite(&rec, sizeof(rec), 1, f) != 1) ok = false;
      }
    }
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok || !ReplaceFile(temp_path, path)) {
      (void)std::remove(temp_path.c_str());
      return false;
    }
    return true;
  }

  void LoadCache() {
    const std::string path = AutotuneCachePath();
    if (path.empty() || !EnsureCacheDirectory(path)) return;
    std::lock_guard<std::mutex> lock(cache_file_mutex_);
    CacheFileLock file_lock(path);
    if (!file_lock.locked()) return;
    ReadCacheFile(path);
  }

  std::optional<CachedAlgo> FindCachedAlgo(uint64_t gpu_hash,
                                           const GemmKey& key) {
    std::lock_guard<std::mutex> lock(cache_file_mutex_);
    auto git = algo_cache_.find(gpu_hash);
    if (git == algo_cache_.end()) return std::nullopt;
    auto it = git->second.find(FileKey(key));
    if (it == git->second.end()) return std::nullopt;
    return it->second;
  }

  void SaveCachedAlgo(uint64_t gpu_hash, const GemmKey& key,
                      const hipblasLtMatmulAlgo_t& algo, size_t ws) {
    std::lock_guard<std::mutex> lock(cache_file_mutex_);
    const std::string path = AutotuneCachePath();
    if (path.empty() || !EnsureCacheDirectory(path)) {
      algo_cache_[gpu_hash][FileKey(key)] = CachedAlgo{algo, ws};
      return;
    }
    CacheFileLock file_lock(path);
    if (!file_lock.locked()) {
      algo_cache_[gpu_hash][FileKey(key)] = CachedAlgo{algo, ws};
      return;
    }
    ReadCacheFile(path);
    algo_cache_[gpu_hash][FileKey(key)] = CachedAlgo{algo, ws};
    (void)WriteCacheFile(path);
  }

  std::mutex cache_file_mutex_;
  std::unordered_map<uint64_t, std::unordered_map<GemmKey, CachedAlgo,
                                                  GemmKeyHash>>
      algo_cache_;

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
      uint64_t max_ws = kMaxTuneBytes;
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
    if (best_idx < 0) return plan;

    bool cache_hit = false;
    if (AutotuneEnabled()) {
      auto cached = FindCachedAlgo(dev->gpu_hash, key);
      if (cached) {
        for (int i = 0; i < returned; ++i) {
          if (IsUsableResult(results[i]) &&
              std::memcmp(results[i].algo.data, cached->algo.data,
                          sizeof(cached->algo.data)) == 0) {
            best_idx = i;
            cache_hit = true;
            break;
          }
        }
      }
    }

    if (!cache_hit && returned > 1 &&
        ShouldAutotune(key.m, key.n, key.k, key.batchCount)) {
      const int tuned = Autotune(dev, key, dims, *plan, results.data(), returned);
      if (tuned >= 0 && tuned < returned && IsUsableResult(results[tuned])) {
        best_idx = tuned;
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

    if (!cache_hit && AutotuneEnabled()) {
      SaveCachedAlgo(dev->gpu_hash, key, plan->algo, plan->workspace_size);
    }
    return plan;
  }

  int Autotune(DeviceState* dev, const GemmKey& key, const MatrixDims& dims,
               const CachedPlan& plan,
               const hipblasLtMatmulHeuristicResult_t* results, int count) {
    if (hipSetDevice(dev->device) != hipSuccess) return -1;
    std::lock_guard<std::mutex> lock(dev->tune_mutex);

    const auto aType = static_cast<hipDataType>(key.aType);
    const auto bType = static_cast<hipDataType>(key.bType);
    const auto cType = static_cast<hipDataType>(key.cType);

    const size_t elemA = ElementSize(aType);
    const size_t elemB = ElementSize(bType);
    const size_t elemC = ElementSize(cType);
    if (elemA == 0 || elemB == 0 || elemC == 0) return -1;

    const int64_t sA =
        key.batchCount > 1 ? CompactStride(key.strideA, key.lda, dims.colsA) : 0;
    const int64_t sB =
        key.batchCount > 1 ? CompactStride(key.strideB, key.ldb, dims.colsB) : 0;
    const int64_t sC =
        key.batchCount > 1 ? CompactStride(key.strideC, key.ldc, key.n) : 0;

    const size_t elemsA =
        (sA > 0 ? static_cast<size_t>(sA) * key.batchCount
                : static_cast<size_t>(key.lda) * dims.colsA);
    const size_t elemsB =
        (sB > 0 ? static_cast<size_t>(sB) * key.batchCount
                : static_cast<size_t>(key.ldb) * dims.colsB);
    const size_t elemsC =
        (sC > 0 ? static_cast<size_t>(sC) * key.batchCount
                : static_cast<size_t>(key.ldc) * key.n);

    const size_t bytesA = Align256(elemsA * elemA);
    const size_t bytesB = Align256(elemsB * elemB);
    const size_t bytesC = Align256(elemsC * elemC);
    const size_t totalBytes = bytesA + bytesB + bytesC;

    if (totalBytes > kMaxTuneBytes || !dev->EnsureTuneBuffer(totalBytes) ||
        !dev->EnsureTuneWorkspace(dev->tune_stream.Get())) {
      return -1;
    }

    auto* base = static_cast<uint8_t*>(dev->tune_buf.Get());
    AutotuneContext ctx{
        dev, plan.desc.Get(), base, base + bytesA, base + bytesA + bytesB,
        plan.layA.Get(), plan.layB.Get(), plan.layC.Get(), results, count};

    ScopedMatrixLayout customA;
    ScopedMatrixLayout customB;
    ScopedMatrixLayout customC;
    const bool custom_layouts =
        (key.batchCount > 1 &&
         (sA != key.strideA || sB != key.strideB || sC != key.strideC));
    if (custom_layouts) {
      if (CreateMatrixLayout(customA.GetAddress(), aType, dims.rowsA, dims.colsA,
                             key.lda, key.batchCount,
                             sA) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(customB.GetAddress(), bType, dims.rowsB, dims.colsB,
                             key.ldb, key.batchCount,
                             sB) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(customC.GetAddress(), cType, key.m, key.n, key.ldc,
                             key.batchCount,
                             sC) != HIPBLAS_STATUS_SUCCESS) {
        return -1;
      }
      ctx.layA = customA.Get();
      ctx.layB = customB.Get();
      ctx.layC = customC.Get();
    }

    const std::vector<int> candidates = SelectCandidates(ctx);
    std::vector<std::pair<float, int>> screened;
    for (const int i : candidates) {
      if (!IsUsableResult(results[i])) continue;
      bool ok = true;
      for (int it = 0; it < kTuneWarmupIters; ++it) {
        if (RunAutotuneMatmul(ctx, results[i].algo) != HIPBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      const float med = TimeAlgoMedian(ctx, results[i].algo, kTuneScreenIters);
      if (med > 0.0f) screened.emplace_back(med, i);
    }
    if (screened.empty()) return -1;

    std::sort(screened.begin(), screened.end());
    const int finalists = std::min(kTuneFinalists,
                                   static_cast<int>(screened.size()));
    float best_ms = std::numeric_limits<float>::max();
    int best_idx = -1;
    for (int f = 0; f < finalists; ++f) {
      const float med = TimeAlgoMedian(ctx, results[screened[f].second].algo,
                                       kTuneTimedIters);
      if (med <= 0.0f) continue;
      if (med < best_ms) {
        best_ms = med;
        best_idx = screened[f].second;
      }
    }
    if (best_idx < 0) best_idx = screened[0].second;
    return best_idx;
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
