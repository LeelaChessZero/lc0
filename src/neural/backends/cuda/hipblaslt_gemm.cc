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
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace lczero {
namespace hip_backend {
namespace {

constexpr size_t kWorkspaceBytes = 32 * 1024 * 1024;
constexpr size_t kMaxTuneBytes = 256 * 1024 * 1024;
// Upper bound on hipBLASLt heuristic candidates. The old cap of 32 meant the
// batch-16 dip diagnosis only ever saw the first 32 algos, so "the fastest
// available algos are genuinely slower" was never established. Widening the
// request lets the tuner see the whole candidate list.
constexpr int kMaxHeuristicAlgos = 256;
// Default request width: past the old 32-entry cap but bounded enough to keep
// first-run tuning practical. Override with LC0_HIPBLASLT_TUNE_ALGOS.
constexpr int kDefaultMaxAlgos = 128;
// When the heuristic list is longer than kWideScreenThreshold, a cheap
// two-iteration pre-screen narrows it to kWideScreenKeep before the normal
// screen, so tuning time stays bounded at the wider width.
constexpr int kWideScreenThreshold = 32;
constexpr int kWideScreenKeep = 32;
constexpr uint64_t kMinAutotuneElems = 32768;

// Autotune timing quality: untimed warmup iterations followed by individually
// timed iterations; the median of the timed samples is used for selection so a
// single noisy sample cannot pick a bad algo.
constexpr int kTuneWarmupIters = 3;
// Two-stage selection: stage 1 screens every heuristic candidate with a few
// timed iterations, then stage 2 re-times the top finalists with many more so
// noisy screen samples cannot decide the winner.
constexpr int kTuneScreenIters = 3;
constexpr int kTuneFinalists = 4;
constexpr int kTuneTimedIters = 15;

// Runtime-overridable tuning configuration (env vars, read once). Defaults are
// the two-stage values above; setting FINALISTS >= ALGOS with
// SCREEN_ITERS == TIMED_ITERS reproduces the original single-stage behavior.
struct TuneConfig {
  int max_algos;
  int screen_iters;
  int finalists;
  int timed_iters;
};

TuneConfig TuneCfg() {
  static const TuneConfig cfg = []() {
    auto get = [](const char* name, int def) {
      const char* v = std::getenv(name);
      if (v == nullptr || v[0] == '\0') return def;
      char* end = nullptr;
      const long x = std::strtol(v, &end, 10);
      return (end != nullptr && *end == '\0' && x > 0)
                 ? static_cast<int>(x)
                 : def;
    };
    return TuneConfig{
        std::clamp(get("LC0_HIPBLASLT_TUNE_ALGOS", kDefaultMaxAlgos), 1,
                   kMaxHeuristicAlgos),
        get("LC0_HIPBLASLT_TUNE_SCREEN_ITERS", kTuneScreenIters),
        get("LC0_HIPBLASLT_TUNE_FINALISTS", kTuneFinalists),
        get("LC0_HIPBLASLT_TUNE_TIMED_ITERS", kTuneTimedIters)};
  }();
  return cfg;
}

// Tune-buffer fill pattern.
//
// Zero-filled tuning buffers are the DEFAULT. Measured on gfx1201 (R9700,
// hip-fp16, BT4-1024 net, 32 batch sizes x 30 batches, interleaved A/B over 4
// rounds with 0 discarded): tuning with random/realistic data selects
// algorithms that run 1.31% SLOWER on real network activations than algorithms
// selected with zero-filled buffers (median geomean 2913.1 vs 2951.7 nps;
// per-side spread only 0.18-0.27%, so the gap is well outside noise). Re-run
// end-to-end with fresh private caches after landing the default flip, the
// default beat opt-in random fill by 1.04% (2938.2 vs 2907.8).
//
// Why: a random-data search draws more power, so the GPU throttles partway
// through the candidate sweep and later candidates are timed at lower clocks,
// which distorts the ranking. Zero-filled tuning keeps the search at a stable
// clock and picks genuinely faster algos.
//
// LC0_HIPBLASLT_TUNE_RANDOM_FILL=1 opts back into random fill for A/B
// attribution. (The former LC0_HIPBLASLT_TUNE_ZERO_FILL=1 switch selected what
// is now the default and has been removed.)
bool RandomFillTuneBuffers() {
  static const bool random = []() {
    const char* env = std::getenv("LC0_HIPBLASLT_TUNE_RANDOM_FILL");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  return random;
}

// Packs the tuning configuration into one value so a cache written under
// different settings is not silently reused (e.g. after changing the search
// width with LC0_HIPBLASLT_TUNE_ALGOS, or the tune-buffer fill pattern).
uint64_t TuneProfile() {
  const auto c = TuneCfg();
  auto p = [](int v) {
    return static_cast<uint64_t>(static_cast<uint32_t>(v));
  };
  // Bit 57 records the fill pattern: zero-fill and random fill select different
  // algos, so a cache tuned under one must not be reused under the other.
  // max_algos reaches kMaxHeuristicAlgos (256 = 0x100), so it needs bits
  // 48-56 and bit 57 is the first free one.
  const uint64_t fill = RandomFillTuneBuffers() ? (uint64_t{1} << 57) : 0;
  return (p(c.max_algos) << 48) | (p(c.screen_iters) << 32) |
         (p(c.finalists) << 16) | p(c.timed_iters) | fill;
}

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

bool HasBiasEpilogue(hipblasLtEpilogue_t epilogue) {
  return epilogue == HIPBLASLT_EPILOGUE_BIAS ||
         epilogue == HIPBLASLT_EPILOGUE_RELU_BIAS ||
         epilogue == HIPBLASLT_EPILOGUE_GELU_BIAS;
}

bool AutotuneEnabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("LC0_HIPBLASLT_AUTOTUNE");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool ShouldAutotune(int m, int n, int k, int batchCount) {
  if (!AutotuneEnabled() || m <= 4 || n <= 2) return false;
  const uint64_t elems = static_cast<uint64_t>(m) *
                          static_cast<uint64_t>(n) *
                          static_cast<uint64_t>(k) *
                          static_cast<uint64_t>(std::max(1, batchCount));
  return elems >= kMinAutotuneElems;
}

// ---------------------------------------------------------------------------
// Persistent autotune cache.
//
// Tuned (and heuristic-selected) algo IDs are appended to a small binary file
// keyed by GPU name hash + full GEMM key, so subsequent runs skip both the
// hipblasLtMatmulAlgoGetHeuristic query and the timing loop. The cache is only
// consulted/written when autotuning is enabled, keeping LC0_HIPBLASLT_AUTOTUNE=0
// a complete bypass for A/B testing.
//
// Env vars:
//   LC0_HIPBLASLT_AUTOTUNE_CACHE=<path>  explicit cache file path
//   LC0_HIPBLASLT_AUTOTUNE_CACHE=0       disable the persistent cache
// Default: $XDG_CACHE_HOME/lc0/hipblaslt-algos-v3.bin (or ~/.cache fallback).
// ---------------------------------------------------------------------------

constexpr uint64_t kCacheMagic = 0x4C4330484C5441ULL;  // "LC0HLTA"
// v2: the algo search width grew from 32 to 128 and records now carry the
// tuning profile that produced them. v1 entries were selected from a
// 32-candidate list, so they are ignored rather than reused.
// v3: the tune-buffer fill pattern flipped from random to zero (zero-fill is
// ~1.3% faster on gfx1201). v2 records were tuned under the random-fill default
// and carry no fill bit, so they would silently MATCH the new zero-fill default
// and keep the slower algos; the version bump forces a clean retune instead.
// A stale file is truncated and rewritten on first save, not appended to.
constexpr uint64_t kCacheVersion = 3;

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
    return base + "/lc0/hipblaslt-algos-v3.bin";
  }();
  return path;
}

// Fixed-layout on-disk record. The device index is deliberately not stored;
// entries are keyed by the GPU name hash instead so cache reordering across
// boots does not invalidate them.
struct CacheRecord {
  uint64_t gpu_hash;
  int64_t fields[17];  // transa,transb,m,n,k,aType,lda,strideA,bType,ldb,
                       // strideB,cType,ldc,strideC,batchCount,epilogue,biasType
  hipblasLtMatmulAlgo_t algo{};  // Trivially serializable per hipBLASLt docs.
  uint64_t workspace_size;
  uint64_t tune_profile;  // Tuning config that produced `algo` (TuneProfile()).
};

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
    mix(key.strideA);
    mix(key.strideB);
    mix(key.strideC);
    mix(key.biasType);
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
  bool valid = false;
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
  mutable std::mutex bias_mutex;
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
                                 hipblasOperation_t transb,
                                 hipblasLtEpilogue_t epilogue,
                                 const void* bias, hipDataType biasType) {
  hipblasStatus_t st =
      hipblasLtMatmulDescCreate(desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;

  auto set_attr = [&](hipblasLtMatmulDescAttributes_t attr, const void* val,
                      size_t sz) {
    if (st == HIPBLAS_STATUS_SUCCESS) {
      st = hipblasLtMatmulDescSetAttribute(*desc, attr, val, sz);
    }
  };

  set_attr(HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
  set_attr(HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
  if (epilogue != HIPBLASLT_EPILOGUE_DEFAULT) {
    set_attr(HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
  }
  if (bias != nullptr) {
    set_attr(HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    set_attr(HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType));
  }
  return st;
}

struct DeviceState {
  int device = 0;
  uint64_t gpu_hash = 0;  // FNV-1a hash of the GPU name (cache key)
  hipblasLtHandle_t lt_handle = nullptr;
  hipStream_t tune_stream = nullptr;
  hipEvent_t ev_start = nullptr;
  hipEvent_t ev_stop = nullptr;
  void* tune_ws = nullptr;

  void* tune_buf = nullptr;
  size_t tune_buf_bytes = 0;
  std::mutex tune_mutex;

  std::mutex ws_mutex;
  std::unordered_map<hipStream_t, void*> stream_workspaces;

  bool Init(int dev) {
    ScopedRelaxedCapture relaxed;
    device = dev;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
      uint64_t h = 14695981039346656037ULL;
      for (const char* p = prop.name; *p != '\0'; ++p) {
        h ^= static_cast<uint8_t>(*p);
        h *= 1099511628211ULL;
      }
      gpu_hash = h;
    }
    return hipSetDevice(dev) == hipSuccess &&
           hipblasLtCreate(&lt_handle) == HIPBLAS_STATUS_SUCCESS &&
           hipStreamCreateWithFlags(&tune_stream, hipStreamNonBlocking) ==
               hipSuccess &&
           hipEventCreate(&ev_start) == hipSuccess &&
           hipEventCreate(&ev_stop) == hipSuccess &&
           hipMalloc(&tune_ws, kWorkspaceBytes) == hipSuccess;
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

  // Fills the tuning buffer. Zero-fill (memset) is the default because it keeps
  // the autotune search at a stable clock; see RandomFillTuneBuffers() for the
  // measurement that established this. Random fill is opt-in for A/B work.
  bool FillTuneBuffer(size_t bytes) {
    if (!RandomFillTuneBuffers()) {
      return hipMemsetAsync(tune_buf, 0, bytes, tune_stream) == hipSuccess;
    }
    // Deterministic pseudo-random FP16 pattern: values are kept at O(1)
    // magnitude (exponent field 12..15, i.e. 2^-3..2^0) so they are realistic
    // post-LayerNorm activations, never subnormal/Inf/NaN, and cannot overflow
    // FP16 when accumulated across k. A fixed seed keeps runs comparable.
    constexpr size_t kPatternHalves = 1u << 18;  // 512 KiB of FP16
    std::vector<uint16_t> pattern(kPatternHalves);
    uint32_t rng = 0x1234567u;
    for (auto& h : pattern) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      const uint32_t sign = (rng >> 31) & 1u;
      const uint32_t exp = 12u + ((rng >> 16) & 0x3u);
      const uint32_t mant = (rng >> 6) & 0x3FFu;
      h = static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
    }
    const size_t pat_bytes = pattern.size() * sizeof(uint16_t);
    size_t done = 0;
    while (done < bytes) {
      const size_t chunk = std::min(pat_bytes, bytes - done);
      if (hipMemcpyAsync(static_cast<uint8_t*>(tune_buf) + done, pattern.data(),
                         chunk, hipMemcpyHostToDevice, tune_stream) !=
          hipSuccess) {
        return false;
      }
      done += chunk;
    }
    // The pattern vector must outlive the async copies.
    return hipStreamSynchronize(tune_stream) == hipSuccess;
  }

  bool EnsureTuneBuffer(size_t bytes) {
    if (bytes <= tune_buf_bytes) return true;
    if (tune_buf != nullptr) {
      (void)hipFree(tune_buf);
      tune_buf = nullptr;
      tune_buf_bytes = 0;
    }
    if (hipMalloc(&tune_buf, bytes) != hipSuccess) return false;
    if (!FillTuneBuffer(bytes)) return false;
    tune_buf_bytes = bytes;
    return true;
  }
};

class HipblasLtManager {
 public:
  static HipblasLtManager& Instance() {
    static HipblasLtManager* instance = new HipblasLtManager();
    return *instance;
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

  const CachedPlan* GetOrBuildPlan(DeviceState* dev, const GemmKey& key) {
    {
      std::shared_lock<std::shared_mutex> lock(cache_mutex_);
      auto it = plan_cache_.find(key);
      if (it != plan_cache_.end()) return it->second.get();
    }

    auto ptr = BuildPlan(dev, key);

    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto [it, inserted] = plan_cache_.emplace(key, std::move(ptr));
    if (!inserted && it->second != nullptr) {
      return it->second.get();
    }
    return it->second.get();
  }

 private:
  struct CachedAlgo {
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_size = 0;
  };

  // GemmKey with device index zeroed; the persistent cache is keyed by GPU
  // name hash instead of the (boot-dependent) device index.
  static GemmKey FileKey(const GemmKey& key) {
    GemmKey gk = key;
    gk.device = 0;
    return gk;
  }

  void LoadCache() {
    const std::string path = AutotuneCachePath();
    if (path.empty()) return;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return;
    uint64_t magic = 0, version = 0;
    const bool header_ok =
        std::fread(&magic, sizeof(magic), 1, f) == 1 &&
        std::fread(&version, sizeof(version), 1, f) == 1 &&
        magic == kCacheMagic;
    // A file written with an older layout cannot be parsed. Flag it so the
    // first save truncates and rewrites instead of appending a second header.
    cache_file_stale_ = header_ok && version != kCacheVersion;
    const uint64_t profile = TuneProfile();
    if (header_ok && version == kCacheVersion) {
      CacheRecord rec{};
      while (std::fread(&rec, sizeof(rec), 1, f) == 1) {
        // Entries tuned under a different configuration are not comparable.
        if (rec.tune_profile != profile) continue;
        const GemmKey gk{0,   static_cast<int>(rec.fields[0]),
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
                         rec.fields[13], static_cast<int>(rec.fields[14]),
                         static_cast<int>(rec.fields[15]),
                         static_cast<int>(rec.fields[16])};
        CachedAlgo ca;
        ca.algo = rec.algo;
        ca.workspace_size = static_cast<size_t>(rec.workspace_size);
        algo_cache_[rec.gpu_hash][gk] = ca;
      }
    }
    (void)std::fclose(f);
  }

  const CachedAlgo* FindCachedAlgo(uint64_t gpu_hash, const GemmKey& key) {
    std::lock_guard<std::mutex> lock(cache_file_mutex_);
    auto git = algo_cache_.find(gpu_hash);
    if (git == algo_cache_.end()) return nullptr;
    auto it = git->second.find(FileKey(key));
    return it == git->second.end() ? nullptr : &it->second;
  }

  void SaveCachedAlgo(uint64_t gpu_hash, const GemmKey& key,
                      const hipblasLtMatmulAlgo_t& algo, size_t ws) {
    std::lock_guard<std::mutex> lock(cache_file_mutex_);
    algo_cache_[gpu_hash][FileKey(key)] = CachedAlgo{algo, ws};

    const std::string path = AutotuneCachePath();
    if (path.empty()) return;
    try {
      std::filesystem::create_directories(
          std::filesystem::path(path).parent_path());
    } catch (...) {
    }
    FILE* f = std::fopen(path.c_str(),
                         (cache_file_stale_ && !cache_file_truncated_) ? "wb"
                                                                      : "ab");
    if (f == nullptr) return;
    cache_file_stale_ = false;
    cache_file_truncated_ = true;
    CacheRecord rec{};
    rec.gpu_hash = gpu_hash;
    const int64_t vals[17] = {key.transa, key.transb,  key.m,
                              key.n,      key.k,       key.aType,
                              key.lda,    key.strideA, key.bType,
                              key.ldb,    key.strideB, key.cType,
                              key.ldc,    key.strideC, key.batchCount,
                              key.epilogue, key.biasType};
    std::memcpy(rec.fields, vals, sizeof(vals));
    rec.algo = algo;
    rec.workspace_size = static_cast<uint64_t>(ws);
    rec.tune_profile = TuneProfile();
    if (ftello(f) == 0) {
      const uint64_t hdr[2] = {kCacheMagic, kCacheVersion};
      std::fwrite(hdr, sizeof(hdr), 1, f);
    }
    std::fwrite(&rec, sizeof(rec), 1, f);
    (void)std::fclose(f);
  }

  std::mutex cache_file_mutex_;
  // Set when the on-disk file predates the current layout; the first save
  // truncates it so a stale header is never followed by appended records.
  bool cache_file_stale_ = false;
  bool cache_file_truncated_ = false;
  std::unordered_map<uint64_t, std::unordered_map<GemmKey, CachedAlgo,
                                                  GemmKeyHash>>
      algo_cache_;

  std::unique_ptr<CachedPlan> BuildPlan(DeviceState* dev, const GemmKey& key) {
    ScopedRelaxedCapture relaxed;
    auto plan = std::make_unique<CachedPlan>();

    const auto dims = ComputeDims(key);
    const auto transa = static_cast<hipblasOperation_t>(key.transa);
    const auto transb = static_cast<hipblasOperation_t>(key.transb);
    const auto epilogue = static_cast<hipblasLtEpilogue_t>(key.epilogue);
    const auto biasType = static_cast<hipDataType>(key.biasType);

    if (CreateMatrixLayout(&plan->layA, static_cast<hipDataType>(key.aType),
                           dims.rowsA, dims.colsA, key.lda, key.batchCount,
                           key.strideA) != HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(&plan->layB, static_cast<hipDataType>(key.bType),
                           dims.rowsB, dims.colsB, key.ldb, key.batchCount,
                           key.strideB) != HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(&plan->layC, static_cast<hipDataType>(key.cType),
                           key.m, key.n, key.ldc, key.batchCount,
                           key.strideC) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(*plan);
      return plan;
    }

    const bool has_bias = HasBiasEpilogue(epilogue);
    const void* placeholder_bias = has_bias ? dev->tune_ws : nullptr;
    if (CreateMatmulDesc(&plan->desc, transa, transb, epilogue, placeholder_bias,
                         biasType) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(*plan);
      return plan;
    }

    hipblasLtMatmulPreference_t pref = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(*plan);
      return plan;
    }
    const size_t max_ws = kWorkspaceBytes;
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
        sizeof(max_ws));

    // Heuristic results are heap-allocated: at the widened cap this is ~20 KB,
    // and BuildPlan can run concurrently on several eval threads.
    const int want_algos = std::min(TuneCfg().max_algos, kMaxHeuristicAlgos);
    std::vector<hipblasLtMatmulHeuristicResult_t> results(want_algos);
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        dev->lt_handle, plan->desc, plan->layA, plan->layB, plan->layC, plan->layC,
        pref, want_algos, results.data(), &returned);
    (void)hipblasLtMatmulPreferenceDestroy(pref);

    if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
      DestroyPlan(*plan);
      return plan;
    }

    // Fast path: reuse a previously tuned algo from the persistent cache.
    // ROCm's hipBLASLt has no AlgoCheck API, so validate by matching the
    // cached algo against the fresh heuristic results (a tuned algo always
    // comes from this list).
    int best_idx = 0;
    bool cache_hit = false;
    if (AutotuneEnabled()) {
      const CachedAlgo* cached = FindCachedAlgo(dev->gpu_hash, key);
      if (cached != nullptr) {
        for (int i = 0; i < returned; ++i) {
          if (std::memcmp(results[i].algo.data, cached->algo.data,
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
      best_idx = Autotune(dev, key, dims, *plan, results.data(), returned,
                          has_bias);
    }

    plan->algo = results[best_idx].algo;
    plan->workspace_size = results[best_idx].workspaceSize;
    plan->valid = true;

    if (!cache_hit && AutotuneEnabled()) {
      SaveCachedAlgo(dev->gpu_hash, key, plan->algo, plan->workspace_size);
    }
    return plan;
  }

  int Autotune(DeviceState* dev, const GemmKey& key, const MatrixDims& dims,
               const CachedPlan& plan,
               const hipblasLtMatmulHeuristicResult_t* results, int count,
               bool has_bias) {
    if (hipSetDevice(dev->device) != hipSuccess) return 0;
    std::lock_guard<std::mutex> lock(dev->tune_mutex);

    const auto aType = static_cast<hipDataType>(key.aType);
    const auto bType = static_cast<hipDataType>(key.bType);
    const auto cType = static_cast<hipDataType>(key.cType);
    const auto biasType = static_cast<hipDataType>(key.biasType);

    const size_t elemA = ElementSize(aType);
    const size_t elemB = ElementSize(bType);
    const size_t elemC = ElementSize(cType);
    const size_t elemBias = ElementSize(biasType);
    if (elemA == 0 || elemB == 0 || elemC == 0) return 0;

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
    const size_t bytesBias = has_bias ? Align256(key.m * elemBias) : 0;
    const size_t totalBytes = bytesA + bytesB + bytesC + bytesBias;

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
    const bool custom_layouts =
        (key.batchCount > 1 &&
         (sA != key.strideA || sB != key.strideB || sC != key.strideC));
    if (custom_layouts) {
      layA = layB = layC = nullptr;
      if (CreateMatrixLayout(&layA, aType, dims.rowsA, dims.colsA, key.lda,
                             key.batchCount, sA) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(&layB, bType, dims.rowsB, dims.colsB, key.ldb,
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
      if (CreateMatmulDesc(&desc, static_cast<hipblasOperation_t>(key.transa),
                           static_cast<hipblasOperation_t>(key.transb),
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

    // Time one candidate with individually timed iterations and return the
    // median, or -1.0 if no valid sample was collected.
    auto TimeAlgoMedian = [&](const hipblasLtMatmulAlgo_t& algo, int iters) {
      std::vector<float> samples;
      samples.reserve(iters);
      for (int it = 0; it < iters; ++it) {
        if (hipEventRecord(dev->ev_start, dev->tune_stream) != hipSuccess ||
            hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB,
                            layB, &beta, ptrC, layC, ptrC, layC, &algo,
                            dev->tune_ws, kWorkspaceBytes,
                            dev->tune_stream) != HIPBLAS_STATUS_SUCCESS ||
            hipEventRecord(dev->ev_stop, dev->tune_stream) != hipSuccess ||
            hipEventSynchronize(dev->ev_stop) != hipSuccess) {
          break;
        }
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, dev->ev_start, dev->ev_stop) ==
                hipSuccess &&
            ms > 0.0f) {
          samples.push_back(ms);
        }
      }
      if (samples.empty()) return -1.0f;
      std::sort(samples.begin(), samples.end());
      return samples[samples.size() / 2];
    };

    // Diagnostic instrumentation: per-candidate medians for headroom analysis.
    // Enable with LC0_HIPBLASLT_TUNE_LOG=1.
    const bool tune_log = std::getenv("LC0_HIPBLASLT_TUNE_LOG") != nullptr;
    std::vector<std::pair<float, int>> screened;      // stage-1 medians
    std::vector<std::pair<float, int>> cand_medians;  // stage-2 finalist medians

    // Stage 0 (wide pre-screen): only when the heuristic list is long. Three
    // timed iterations per candidate is enough to drop the clearly slow ones, so
    // the expensive screen below stays bounded even at 128-256 candidates.
    std::vector<int> candidates;
    candidates.reserve(count);
    int pre_screened = 0;
    if (count > kWideScreenThreshold) {
      std::vector<std::pair<float, int>> pre;
      pre.reserve(count);
      for (int i = 0; i < count; ++i) {
        if (results[i].state != HIPBLAS_STATUS_SUCCESS ||
            results[i].workspaceSize > kWorkspaceBytes) {
          continue;
        }
        // Median of three samples: discards the first-launch outlier and is
        // far more stable than a two-sample max when ranking 128 candidates.
        const float med = TimeAlgoMedian(results[i].algo, 3);
        if (med > 0.0f) pre.emplace_back(med, i);
      }
      std::sort(pre.begin(), pre.end());
      pre_screened = static_cast<int>(pre.size());
      const int keep =
          std::min(kWideScreenKeep, static_cast<int>(pre.size()));
      for (int i = 0; i < keep; ++i) candidates.push_back(pre[i].second);
    } else {
      for (int i = 0; i < count; ++i) candidates.push_back(i);
    }

    // Stage 1: screen the surviving candidates with a few timed iterations. The
    // screen only needs to be good enough to admit the true winner into the
    // finalist set; heavy timing happens in stage 2.
    for (const int i : candidates) {
      if (results[i].state != HIPBLAS_STATUS_SUCCESS ||
          results[i].workspaceSize > kWorkspaceBytes) {
        continue;
      }

      if (hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB, layB,
                          &beta, ptrC, layC, ptrC, layC, &results[i].algo,
                          dev->tune_ws, kWorkspaceBytes,
                          dev->tune_stream) != HIPBLAS_STATUS_SUCCESS) {
        continue;
      }

      // Untimed warmup to stabilize clocks and page/cache state.
      bool ok = true;
      for (int it = 0; it < kTuneWarmupIters; ++it) {
        if (hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB,
                            layB, &beta, ptrC, layC, ptrC, layC,
                            &results[i].algo, dev->tune_ws, kWorkspaceBytes,
                            dev->tune_stream) != HIPBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;

      const float med =
          TimeAlgoMedian(results[i].algo, TuneCfg().screen_iters);
      if (med > 0.0f) screened.emplace_back(med, i);
    }

    // Stage 2: re-time the top finalists with many more iterations so a noisy
    // screen sample cannot decide the winner.
    float best_ms = std::numeric_limits<float>::max();
    int best_idx = 0;
    if (!screened.empty()) {
      std::sort(screened.begin(), screened.end());
      const int finalists =
          std::min(TuneCfg().finalists, static_cast<int>(screened.size()));
      for (int f = 0; f < finalists; ++f) {
        const float med = TimeAlgoMedian(
            results[screened[f].second].algo, TuneCfg().timed_iters);
        if (med <= 0.0f) continue;
        cand_medians.emplace_back(med, screened[f].second);
        if (med < best_ms) {
          best_ms = med;
          best_idx = screened[f].second;
        }
      }
      if (cand_medians.empty()) best_idx = screened[0].second;
    }

    if (tune_log && !screened.empty()) {
      std::sort(screened.begin(), screened.end());
      std::sort(cand_medians.begin(), cand_medians.end());
      const float ref = cand_medians.empty()
                            ? screened[0].first
                            : cand_medians.front().first;
      fprintf(stderr,
              "[tune] m=%d n=%d k=%d batch=%d epi=%d bias=%d count=%d "
              "prescreen=%d\n",
              key.m, key.n, key.k, key.batchCount, static_cast<int>(key.epilogue),
              has_bias ? 1 : 0, count, pre_screened);
      for (const auto& [ms, idx] : screened) {
        fprintf(stderr, "   [%2d] %9.1f us  %+6.2f%%\n", idx, ms * 1000.0f,
                (ref / ms - 1.0f) * 100.0f);
      }
      for (const auto& [ms, idx] : cand_medians) {
        fprintf(stderr, " * [%2d] %9.1f us  %+6.2f%%\n", idx, ms * 1000.0f,
                (ref / ms - 1.0f) * 100.0f);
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
    if (plan.desc) {
      (void)hipblasLtMatmulDescDestroy(plan.desc);
      plan.desc = nullptr;
    }
    if (plan.layA) {
      (void)hipblasLtMatrixLayoutDestroy(plan.layA);
      plan.layA = nullptr;
    }
    if (plan.layB) {
      (void)hipblasLtMatrixLayoutDestroy(plan.layB);
      plan.layB = nullptr;
    }
    if (plan.layC) {
      (void)hipblasLtMatrixLayoutDestroy(plan.layC);
      plan.layC = nullptr;
    }
    plan.algo = {};
    plan.workspace_size = 0;
    plan.valid = false;
  }

  std::shared_mutex dev_mutex_;
  std::unordered_map<int, std::unique_ptr<DeviceState>> devices_;

  std::shared_mutex cache_mutex_;
  std::unordered_map<GemmKey, std::unique_ptr<CachedPlan>, GemmKeyHash>
      plan_cache_;
};

}  // namespace

hipblasStatus_t HipblasLtGemm(
    hipblasHandle_t handle, hipblasOperation_t transa,
    hipblasOperation_t transb, int m, int n, int k, float alpha, const void* A,
    hipDataType aType, int lda, long long int strideA, const void* B,
    hipDataType bType, int ldb, long long int strideB, float beta, void* C,
    hipDataType cType, int ldc, long long int strideC, int batchCount,
    const void* bias, hipDataType biasType, hipblasLtEpilogue_t epilogue) {
  if (m <= 0 || n <= 0 || k <= 0 || batchCount <= 0 ||
      ElementSize(aType) == 0 || ElementSize(bType) == 0 ||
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

  if (bias != nullptr && HasBiasEpilogue(epilogue)) {
    std::lock_guard<std::mutex> lock(plan->bias_mutex);
    if (hipblasLtMatmulDescSetAttribute(
            plan->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
            sizeof(bias)) == HIPBLAS_STATUS_SUCCESS) {
      st = hipblasLtMatmul(dev->lt_handle, plan->desc, &alpha, A, plan->layA, B,
                           plan->layB, &beta, C, plan->layC, C, plan->layC,
                           &plan->algo, ws, ws_size, stream);
      const void* null_bias = nullptr;
      (void)hipblasLtMatmulDescSetAttribute(
          plan->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &null_bias,
          sizeof(null_bias));
      return st;
    }
  }

  return hipblasLtMatmul(dev->lt_handle, plan->desc, &alpha, A, plan->layA, B,
                         plan->layB, &beta, C, plan->layC, C, plan->layC,
                         &plan->algo, ws, ws_size, stream);
}

}  // namespace hip_backend
}  // namespace lczero

#endif  // defined(USE_HIP) && defined(USE_HIPBLASLT)
