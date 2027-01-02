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

#include "neural/backends/opencl/opencl_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

#include "utils/exception.h"
#include "utils/filesystem.h"
#include "utils/fp16_utils.h"
#include "utils/logging.h"

namespace lczero {
namespace opencl_backend {

namespace {

const std::string kCommonSource =
#include "kernels/common.opencl"
    ;
const std::string kGemmSource =
#include "kernels/gemm.opencl"
    ;
const std::string kConvolutionSource =
#include "kernels/convolution.opencl"
    ;
const std::string kAttentionSource =
#include "kernels/attention.opencl"
    ;

// -cl-fast-relaxed-math lets the compiler assume finite values; the kernels
// are written so that they don't produce infinities.
const char* const kBuildOptions =
    "-cl-mad-enable -cl-no-signed-zeros -cl-fast-relaxed-math";
const char* const kFmaOption = " -DLC0_FMA";

std::string PlatformString(cl_platform_id platform, cl_platform_info param) {
  size_t size = 0;
  if (clGetPlatformInfo(platform, param, 0, nullptr, &size) != CL_SUCCESS ||
      size == 0) {
    return {};
  }
  std::string result(size, '\0');
  clGetPlatformInfo(platform, param, size, result.data(), nullptr);
  result.resize(result.find('\0'));
  return result;
}

std::string DeviceString(cl_device_id device, cl_device_info param) {
  size_t size = 0;
  if (clGetDeviceInfo(device, param, 0, nullptr, &size) != CL_SUCCESS ||
      size == 0) {
    return {};
  }
  std::string result(size, '\0');
  clGetDeviceInfo(device, param, size, result.data(), nullptr);
  result.resize(result.find('\0'));
  // Some drivers pad the names with spaces.
  const auto first = result.find_first_not_of(' ');
  const auto last = result.find_last_not_of(' ');
  if (first == std::string::npos) return {};
  return result.substr(first, last - first + 1);
}

template <typename T>
T DeviceValue(cl_device_id device, cl_device_info param) {
  T value{};
  clGetDeviceInfo(device, param, sizeof(T), &value, nullptr);
  return value;
}

const char* DeviceTypeString(cl_device_type type) {
  if (type & CL_DEVICE_TYPE_GPU) return "GPU";
  if (type & CL_DEVICE_TYPE_ACCELERATOR) return "Accelerator";
  if (type & CL_DEVICE_TYPE_CPU) return "CPU";
  return "Unknown";
}

// Ranks devices for the automatic selection: any GPU beats any accelerator,
// which beats any CPU; among GPUs the usual discrete vendors go first, then
// the one with more memory.
int64_t DeviceScore(cl_device_id device) {
  const auto type = DeviceValue<cl_device_type>(device, CL_DEVICE_TYPE);
  std::string vendor = DeviceString(device, CL_DEVICE_VENDOR);
  std::transform(vendor.begin(), vendor.end(), vendor.begin(), ::tolower);
  int64_t score = 0;
  if (type & CL_DEVICE_TYPE_GPU) {
    score += 1000000;
    if (vendor.find("nvidia") != std::string::npos ||
        vendor.find("advanced micro devices") != std::string::npos ||
        vendor.find("amd") != std::string::npos) {
      score += 200000;
    } else if (vendor.find("intel") != std::string::npos) {
      score += 100000;
    }
  } else if (type & CL_DEVICE_TYPE_ACCELERATOR) {
    score += 500000;
  }
  // Up to 64 GiB counts, in MiB.
  const auto mem = DeviceValue<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE);
  score += std::min<int64_t>(mem >> 20, 65536);
  return score;
}

// Tile sizes kernels/gemm.opencl has code for.
bool IsTileSize(int size) {
  return size == 1 || size == 2 || size == 4 || size == 8;
}

bool IsValidGemmConfig(const GemmConfig& config) {
  return IsTileSize(config.tb) && IsTileSize(config.to) &&
         (config.vw == 1 || config.vw == 4 || config.vw == 8 ||
          config.vw == 16) &&
         (config.kb == 0 || config.kb == 8 || config.kb == 16 ||
          config.kb == 32 || config.kb == 64) &&
         (config.group == 8 || config.group == 16 || config.group == 32 ||
          config.group == 64) &&
         (config.group_o == 0 || config.group_o == 4 || config.group_o == 8 ||
          config.group_o == 16 || config.group_o == 32 ||
          config.group_o == 64) &&
         config.mode >= 0 && config.mode <= (config.kb > 0 ? 3 : 0);
}

// Describes a tile for the log.
std::string GemmConfigString(const GemmConfig& config) {
  std::ostringstream text;
  text << config.tb << " rows x " << config.to << " vectors of " << config.vw;
  if (config.kb > 0) {
    text << ", " << config.kb << " columns at a time in local memory, groups "
         << "of " << config.group_rows() << "x" << config.group_outs();
    if (config.mode & 1) text << ", tiles first";
    if (config.mode & 2) text << ", copies spread";
  }
  return text.str();
}

bool SameGemmConfig(const GemmConfig& a, const GemmConfig& b) {
  return a.tb == b.tb && a.to == b.to && a.vw == b.vw && a.kb == b.kb &&
         a.group == b.group && a.group_outs() == b.group_outs() &&
         a.mode == b.mode;
}

size_t RoundUp(size_t value, size_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

}  // namespace

std::vector<float> PackGemmWeights(const std::vector<float>& weights, int batch,
                                   int out_size, int in_size, int width) {
  const int tiles = (out_size + width - 1) / width;
  std::vector<float> packed(static_cast<size_t>(batch) * tiles * in_size *
                            width);
  for (int m = 0; m < batch; m++) {
    const float* src = &weights[static_cast<size_t>(m) * out_size * in_size];
    float* dst = &packed[static_cast<size_t>(m) * tiles * in_size * width];
    for (int o = 0; o < out_size; o++) {
      float* block =
          dst + static_cast<size_t>(o / width) * in_size * width + o % width;
      for (int i = 0; i < in_size; i++) {
        block[static_cast<size_t>(i) * width] = *src++;
      }
    }
  }
  return packed;
}

std::vector<float> PadGemmBias(const std::vector<float>& bias,
                               const GemmConfig& config) {
  std::vector<float> padded(bias);
  // A kernel may run with tiles of another width than the packed ones
  // (see PACK_WIDTH), up to 64 outputs, and loads the bias a tile at a
  // time.
  padded.resize(RoundUp(
      bias.size(), static_cast<size_t>(std::max(64, config.tile_width()))));
  return padded;
}

const char* ClErrorString(cl_int error) {
  switch (error) {
#define LC0_CL_ERROR(x) \
  case x:               \
    return #x;
    LC0_CL_ERROR(CL_SUCCESS)
    LC0_CL_ERROR(CL_DEVICE_NOT_FOUND)
    LC0_CL_ERROR(CL_DEVICE_NOT_AVAILABLE)
    LC0_CL_ERROR(CL_COMPILER_NOT_AVAILABLE)
    LC0_CL_ERROR(CL_MEM_OBJECT_ALLOCATION_FAILURE)
    LC0_CL_ERROR(CL_OUT_OF_RESOURCES)
    LC0_CL_ERROR(CL_OUT_OF_HOST_MEMORY)
    LC0_CL_ERROR(CL_MEM_COPY_OVERLAP)
    LC0_CL_ERROR(CL_BUILD_PROGRAM_FAILURE)
    LC0_CL_ERROR(CL_MISALIGNED_SUB_BUFFER_OFFSET)
    LC0_CL_ERROR(CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST)
    LC0_CL_ERROR(CL_INVALID_VALUE)
    LC0_CL_ERROR(CL_INVALID_DEVICE_TYPE)
    LC0_CL_ERROR(CL_INVALID_PLATFORM)
    LC0_CL_ERROR(CL_INVALID_DEVICE)
    LC0_CL_ERROR(CL_INVALID_CONTEXT)
    LC0_CL_ERROR(CL_INVALID_QUEUE_PROPERTIES)
    LC0_CL_ERROR(CL_INVALID_COMMAND_QUEUE)
    LC0_CL_ERROR(CL_INVALID_HOST_PTR)
    LC0_CL_ERROR(CL_INVALID_MEM_OBJECT)
    LC0_CL_ERROR(CL_INVALID_BINARY)
    LC0_CL_ERROR(CL_INVALID_BUILD_OPTIONS)
    LC0_CL_ERROR(CL_INVALID_PROGRAM)
    LC0_CL_ERROR(CL_INVALID_PROGRAM_EXECUTABLE)
    LC0_CL_ERROR(CL_INVALID_KERNEL_NAME)
    LC0_CL_ERROR(CL_INVALID_KERNEL_DEFINITION)
    LC0_CL_ERROR(CL_INVALID_KERNEL)
    LC0_CL_ERROR(CL_INVALID_ARG_INDEX)
    LC0_CL_ERROR(CL_INVALID_ARG_VALUE)
    LC0_CL_ERROR(CL_INVALID_ARG_SIZE)
    LC0_CL_ERROR(CL_INVALID_KERNEL_ARGS)
    LC0_CL_ERROR(CL_INVALID_WORK_DIMENSION)
    LC0_CL_ERROR(CL_INVALID_WORK_GROUP_SIZE)
    LC0_CL_ERROR(CL_INVALID_WORK_ITEM_SIZE)
    LC0_CL_ERROR(CL_INVALID_GLOBAL_OFFSET)
    LC0_CL_ERROR(CL_INVALID_EVENT_WAIT_LIST)
    LC0_CL_ERROR(CL_INVALID_EVENT)
    LC0_CL_ERROR(CL_INVALID_OPERATION)
    LC0_CL_ERROR(CL_INVALID_BUFFER_SIZE)
    LC0_CL_ERROR(CL_INVALID_GLOBAL_WORK_SIZE)
#undef LC0_CL_ERROR
    case -1001:
      return "CL_PLATFORM_NOT_FOUND_KHR";
    default:
      return "unknown OpenCL error";
  }
}

void ClCheck(cl_int error, const char* what) {
  if (error == CL_SUCCESS) return;
  throw Exception(std::string("OpenCL error: ") + what + " failed with " +
                  ClErrorString(error) + " (" + std::to_string(error) + ")");
}

OpenCLRuntime::OpenCLRuntime(const OptionsDict& options, bool fp16,
                             int tune_width, bool tune_conv)
    : fp16_(fp16) {
  SelectDevice(options.GetOrDefault<int>("gpu", -1));
  if (options.GetOrDefault<bool>("profile", false)) profile_ = 1;
  if (options.GetOrDefault<bool>("profile_wait", false)) profile_ = 2;

  // GPU drivers may submit everything that is queued between two flushes as
  // a single job, and reset the context when a job runs for too long (amdgpu
  // does after a few seconds). Flushing once in a while keeps the jobs short
  // even when a whole evaluation is not; flushing after every kernel launch
  // would cost a round trip to the driver each time.
  flush_work_ = options.GetOrDefault<int>("flush_work", is_cpu_ ? 0 : 4);
  if (flush_work_ < 0.0) {
    throw Exception("OpenCL: flush_work must not be negative.");
  }
  // The driver takes about as long to queue a kernel launch as a small one
  // takes to run, and until the queue is flushed the device has nothing to
  // do. So an evaluation is also flushed this many times in all, however
  // small it is; a flush costs a call into the driver, so not after every
  // launch either.
  flushes_ = std::max(0, options.GetOrDefault<int>("flushes", is_cpu_ ? 0 : 8));
  gpu_kernels_ = options.GetOrDefault<bool>("gpu_kernels", !is_cpu_);
  // Search threads could evaluate their batches concurrently, each with a
  // command queue of its own. A single GPU gains nothing from that, it runs
  // the jobs one after the other anyway (a Radeon RX 470 was measured a
  // fifth slower that way on a 20x256 network and no faster on BT4), and it
  // is a part of OpenCL drivers that sees little use: Mesa's radeonsi
  // crashes there
  // (https://gitlab.freedesktop.org/mesa/mesa/-/work_items/17574). A CPU
  // device uses all its cores for one evaluation already, and two side by
  // side were measured no faster in all than the same positions one batch
  // after the other (PoCL built with OpenMP runs one kernel launch at a time
  // whatever the queues). So let one evaluation at a time talk to the device.
  serialize_ = options.GetOrDefault<bool>("serialize", true);

  cl_int error;
  context_ = ClContext(
      clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &error));
  ClCheck(error, "clCreateContext");

  // The gemm tile shape: explicit options, then the tuning file, then the
  // tuner.
  gemm_config_.vw = native_vector_width_ >= 16  ? 16
                    : native_vector_width_ >= 8 ? 8
                                                : 4;
  gemm_config_.tb = 4;
  gemm_config_.to = is_cpu_ ? 2 : 4;
  // Read here so that they are known options whether the tuner runs or not.
  const bool force_tune = options.GetOrDefault<bool>("force_tune", false);
  const bool tune_verbose = options.GetOrDefault<bool>("tune_verbose", false);
  bool tuned_small = false;
  GemmBatchConfigs batch_configs;
  bool tuned_batch = false;
  if (options.Exists<int>("gemm_tb") || options.Exists<int>("gemm_to") ||
      options.Exists<int>("gemm_vw") || options.Exists<int>("gemm_kb") ||
      options.Exists<int>("gemm_group")) {
    gemm_config_.tb = options.GetOrDefault<int>("gemm_tb", gemm_config_.tb);
    gemm_config_.to = options.GetOrDefault<int>("gemm_to", gemm_config_.to);
    gemm_config_.vw = options.GetOrDefault<int>("gemm_vw", gemm_config_.vw);
    gemm_config_.kb = options.GetOrDefault<int>("gemm_kb", gemm_config_.kb);
    gemm_config_.group =
        options.GetOrDefault<int>("gemm_group", gemm_config_.group);
    if (!IsValidGemmConfig(gemm_config_)) {
      throw Exception(
          "OpenCL: gemm_tb and gemm_to must be 1, 2, 4 or 8, gemm_vw 1, 4, 8 "
          "or 16, gemm_kb 0, 8, 16, 32 or 64 and gemm_group 8, 16, 32 or 64.");
    }
  } else if (options.GetOrDefault<bool>("tune", true)) {
    std::string tuner_file;
    if (options.Exists<std::string>("tuner_file")) {
      tuner_file = options.Get<std::string>("tuner_file");
    } else {
      std::string cache_dir = GetUserCacheDirectory();
      if (!cache_dir.empty()) {
        cache_dir += "lc0/";
        CreateDirectory(cache_dir);
      }
      tuner_file = cache_dir + "opencl_gemm_tuning";
    }
    tune_width = std::clamp(tune_width, 16, 1024);
    std::ostringstream key;
    key << device_name_ << ";" << device_vendor_ << ";" << driver_version_
        << ";" << (fp16_ ? "fp16" : "fp32") << ";" << tune_width << ";"
        << (tune_conv ? "conv" : "dense") << ";v27";
    tuned_batch = options.GetOrDefault<bool>("batch_tiles", true);
    if (force_tune || !LoadTuning(tuner_file, key.str(), &gemm_config_,
                                  &gemm_small_config_, &batch_configs)) {
      gemm_config_ =
          TuneGemm(tune_width, tune_conv, tune_verbose, &gemm_small_config_,
                   &batch_configs, &batch_candidates_);
      SaveTuning(tuner_file, key.str(), gemm_config_, gemm_small_config_,
                 batch_configs);
      tuner_file_ = tuner_file;
      tuner_key_ = key.str();
      if (!tuned_batch) batch_candidates_ = {};
    }
    tuned_small = true;
  }
  // Layers with only a few rows per position get a tile that doesn't go
  // through local memory: the tuned one, or else the same tile.
  if (!tuned_small || gemm_config_.kb == 0) {
    gemm_small_config_ = gemm_config_;
    gemm_small_config_.kb = 0;
    gemm_small_config_.mode = 0;
  }
  // On a GPU those layers have next to nothing to compute but up to a few
  // thousand columns to walk, and a few work items that do it alone. The
  // smallest tile gives them the most work items and the most columns per
  // iteration.
  if (gpu_kernels_) gemm_small_config_ = GemmConfig{1, 1, 4, 0, 8};
  const bool separate_small = gemm_small_config_.tb != gemm_config_.tb ||
                              gemm_small_config_.to != gemm_config_.to ||
                              gemm_small_config_.vw != gemm_config_.vw ||
                              gemm_config_.kb > 0;
  CERR << "OpenCL: gemm tile " << GemmConfigString(gemm_config_) << ".";

  gemm_program_ =
      BuildProgram(kCommonSource + kGemmSource, GemmBuildOptions(gemm_config_));
  if (separate_small) {
    CERR << "OpenCL: gemm tile of the small layers "
         << GemmConfigString(gemm_small_config_) << ".";
    gemm_small_program_ = BuildProgram(kCommonSource + kGemmSource,
                                       GemmBuildOptions(gemm_small_config_));
  }
  // The kernels for small batches, see gemm_variant().
  batch_configs_.fill(gemm_config_);
  if (tuned_batch) batch_configs_ = batch_configs;
  BuildVariants();
  LogBatchConfigs();
  // GPUs usually report a native width of 1; four element vectors still
  // help them by coalescing the loads and stores.
  vector_width_ = native_vector_width_ >= 16  ? 16
                  : native_vector_width_ >= 8 ? 8
                                              : 4;
  vector_width_ = options.GetOrDefault<int>("vector_width", vector_width_);
  if (vector_width_ != 4 && vector_width_ != 8 && vector_width_ != 16) {
    throw Exception("OpenCL: vector_width must be 4, 8 or 16.");
  }
  // conv_tail needs the 16 tiles of a position in one work group, and local
  // memory for the 64 squares of the channels of the group.
  const size_t tail_bytes = 64 * vector_width_ * sizeof(float);
  tail_vectors_ = options.GetOrDefault<int>("tail_vectors", 16);
  if (tail_vectors_ != 1 && tail_vectors_ != 2 && tail_vectors_ != 4 &&
      tail_vectors_ != 8 && tail_vectors_ != 16) {
    throw Exception("OpenCL: tail_vectors must be 1, 2, 4, 8 or 16.");
  }
  while (tail_vectors_ > 1 && (tail_vectors_ * 16 > max_work_group_size_ ||
                               tail_vectors_ > max_work_item_sizes_[1] ||
                               tail_vectors_ * tail_bytes > local_mem_size_)) {
    tail_vectors_ /= 2;
  }
  const bool can_fuse = max_work_group_size_ >= 16 &&
                        max_work_item_sizes_[0] >= 16 &&
                        tail_bytes <= local_mem_size_;
  fuse_ = options.GetOrDefault<bool>("fuse", gpu_kernels_) && can_fuse;
  std::ostringstream layer_options;
  layer_options << kBuildOptions << " -DVW=" << vector_width_;
  layer_options << " -DTAIL_VECTORS=" << tail_vectors_;
  if (gpu_kernels_) layer_options << " -DLC0_GPU_LOOPS";
  if (has_fma_) layer_options << kFmaOption;
  layers_program_ =
      BuildProgram(kCommonSource + kConvolutionSource + kAttentionSource,
                   layer_options.str());
  // See scalar_program(). The batch sizes to use it for are chosen in the
  // network after tuning and read from the tuning file otherwise.
  if (fuse_ && gpu_kernels_) {
    std::ostringstream scalar_options;
    scalar_options << kBuildOptions
                   << " -DVW=1 -DTAIL_VECTORS=" << tail_vectors_
                   << " -DLC0_GPU_LOOPS";
    if (has_fma_) scalar_options << kFmaOption;
    scalar_program_ = BuildProgram(kCommonSource + kConvolutionSource,
                                   scalar_options.str(), false);
  }
  if (!scalar_program_) {
    tail_scalar_steps_.fill(0);
  } else {
    select_tail_scalar_ = tuned_now();
  }
  if (!select_tail_scalar_) LogTailScalar();
}

void OpenCLRuntime::SelectDevice(int gpu_id) {
  cl_uint num_platforms = 0;
  cl_int error = clGetPlatformIDs(0, nullptr, &num_platforms);
  if (error != CL_SUCCESS || num_platforms == 0) {
    throw Exception(std::string("OpenCL: no platforms found (") +
                    ClErrorString(error) +
                    "). Is an OpenCL driver (ICD) installed?");
  }
  std::vector<cl_platform_id> platforms(num_platforms);
  ClCheck(clGetPlatformIDs(num_platforms, platforms.data(), nullptr),
          "clGetPlatformIDs");

  int id = 0;
  int64_t best_score = -1;
  for (const auto platform : platforms) {
    cl_uint num_devices = 0;
    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr,
                       &num_devices) != CL_SUCCESS ||
        num_devices == 0) {
      continue;
    }
    std::vector<cl_device_id> devices(num_devices);
    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, num_devices,
                       devices.data(), nullptr) != CL_SUCCESS) {
      continue;
    }
    for (const auto device : devices) {
      const auto type = DeviceValue<cl_device_type>(device, CL_DEVICE_TYPE);
      CERR << "OpenCL device " << id << ": "
           << DeviceString(device, CL_DEVICE_NAME) << " ("
           << DeviceTypeString(type) << ", "
           << DeviceString(device, CL_DEVICE_VERSION) << ", platform "
           << PlatformString(platform, CL_PLATFORM_NAME) << ")";
      const bool available =
          DeviceValue<cl_bool>(device, CL_DEVICE_AVAILABLE) == CL_TRUE;
      const int64_t score = available ? DeviceScore(device) : -1;
      if (gpu_id == id || (gpu_id < 0 && score > best_score)) {
        best_score = score;
        platform_ = platform;
        device_ = device;
      }
      id++;
    }
  }
  if (!device_) {
    if (gpu_id >= 0) {
      throw Exception(
          "OpenCL: invalid device id (gpu=" + std::to_string(gpu_id) + "), " +
          std::to_string(id) + " devices found.");
    }
    throw Exception("OpenCL: no usable device found.");
  }

  const auto type = DeviceValue<cl_device_type>(device_, CL_DEVICE_TYPE);
  is_cpu_ = (type & CL_DEVICE_TYPE_CPU) != 0;
  device_name_ = DeviceString(device_, CL_DEVICE_NAME);
  device_vendor_ = DeviceString(device_, CL_DEVICE_VENDOR);
  driver_version_ = DeviceString(device_, CL_DRIVER_VERSION);
  max_alloc_size_ =
      DeviceValue<cl_ulong>(device_, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
  max_work_group_size_ = std::max<size_t>(
      1, DeviceValue<size_t>(device_, CL_DEVICE_MAX_WORK_GROUP_SIZE));
  local_mem_size_ = DeviceValue<cl_ulong>(device_, CL_DEVICE_LOCAL_MEM_SIZE);
  size_t item_sizes[8] = {};
  const cl_uint item_dims = std::min<cl_uint>(
      8, DeviceValue<cl_uint>(device_, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS));
  clGetDeviceInfo(device_, CL_DEVICE_MAX_WORK_ITEM_SIZES,
                  item_dims * sizeof(size_t), item_sizes, nullptr);
  for (int i = 0; i < 3; i++) {
    max_work_item_sizes_[i] = std::max<size_t>(1, item_sizes[i]);
  }
  compute_units_ = std::max<cl_uint>(
      1, DeviceValue<cl_uint>(device_, CL_DEVICE_MAX_COMPUTE_UNITS));
  native_vector_width_ =
      DeviceValue<cl_uint>(device_, CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT);
  // CL_FP_FMA says that fma() is supported, not that it is fast. A CPU that
  // reports it has a fused instruction, but a GPU may run its fused
  // instruction much slower than a multiplication and an addition (most AMD
  // GPUs before Vega do), so there the kernels use mad() and the choice is
  // left to the compiler of the driver.
  const cl_device_fp_config fp_config =
      DeviceValue<cl_device_fp_config>(device_, CL_DEVICE_SINGLE_FP_CONFIG);
  has_fma_ = is_cpu_ && (fp_config & CL_FP_FMA) != 0;

  CERR << "OpenCL: using " << device_name_ << " (" << device_vendor_
       << "), driver " << driver_version_ << ", "
       << (DeviceValue<cl_ulong>(device_, CL_DEVICE_GLOBAL_MEM_SIZE) >> 20)
       << " MiB, work groups of up to " << max_work_group_size_ << " items, "
       << (local_mem_size_ >> 10) << " KiB of local memory, "
       << (fp16_ ? "half" : "single") << " precision weights.";
}

ClProgram OpenCLRuntime::BuildProgram(const std::string& source,
                                      const std::string& options,
                                      bool throw_on_error) const {
  const char* text = source.c_str();
  const size_t length = source.size();
  cl_int error;
  ClProgram program(
      clCreateProgramWithSource(context(), 1, &text, &length, &error));
  ClCheck(error, "clCreateProgramWithSource");
  error = clBuildProgram(program.get(), 1, &device_, options.c_str(), nullptr,
                         nullptr);
  if (error != CL_SUCCESS) {
    if (!throw_on_error) return {};
    size_t size = 0;
    clGetProgramBuildInfo(program.get(), device_, CL_PROGRAM_BUILD_LOG, 0,
                          nullptr, &size);
    std::string log(size, '\0');
    clGetProgramBuildInfo(program.get(), device_, CL_PROGRAM_BUILD_LOG, size,
                          log.data(), nullptr);
    CERR << "OpenCL kernel build log (options: " << options << "):\n" << log;
    ClCheck(error, "clBuildProgram");
  }
  return program;
}

void OpenCLRuntime::BuildVariants() {
  gemm_variant_configs_.assign(1, gemm_config_);
  gemm_variant_programs_.assign(1, gemm_program_.get());
  gemm_batch_variant_.fill(0);
  for (int step = 0; step < kGemmBatchSteps; step++) {
    const GemmConfig& config = batch_configs_[step];
    // The variants read the weights as they are packed for the main tile.
    const int pack_width = GemmPackWidth(gemm_config_);
    if (!GemmFitsPacking(config, pack_width)) continue;
    int variant = 0;
    while (variant < gemm_variants() &&
           !SameGemmConfig(gemm_variant_configs_[variant], config)) {
      variant++;
    }
    if (variant == gemm_variants()) {
      size_t built = 0;
      while (built < batch_programs_.size() &&
             !SameGemmConfig(batch_programs_[built].first, config)) {
        built++;
      }
      if (built == batch_programs_.size()) {
        batch_programs_.emplace_back(
            config, BuildProgram(kCommonSource + kGemmSource,
                                 GemmBuildOptions(config, pack_width)));
      }
      gemm_variant_configs_.push_back(config);
      gemm_variant_programs_.push_back(batch_programs_[built].second.get());
    }
    gemm_batch_variant_[step] = variant;
  }
}

void OpenCLRuntime::LogBatchConfigs() const {
  for (int step = 0; step < kGemmBatchSteps; step++) {
    // One line per run of batch sizes with the same tile.
    const int variant = gemm_batch_variant_[step];
    if (variant == 0 ||
        (step > 0 && gemm_batch_variant_[step - 1] == variant)) {
      continue;
    }
    int last = step;
    while (last + 1 < kGemmBatchSteps &&
           gemm_batch_variant_[last + 1] == variant) {
      last++;
    }
    const int first = BatchStepFirst(step);
    std::ostringstream sizes;
    sizes << first;
    if (last + 1 == kGemmBatchSteps) {
      sizes << " and more";
    } else if (kGemmBatchBounds[last] > first) {
      sizes << " to " << kGemmBatchBounds[last];
    }
    CERR << "OpenCL: gemm tile for batches of " << sizes.str()
         << (last > 0 ? " positions " : " position ")
         << GemmConfigString(gemm_variant_configs_[variant]) << ".";
  }
}

void OpenCLRuntime::LogTailScalar() const {
  std::ostringstream scalar;
  for (int step = 0; step < kGemmBatchSteps; step++) {
    if (!tail_scalar_steps_[step]) continue;
    const int first = BatchStepFirst(step);
    scalar << (scalar.str().empty() ? " " : ", ") << first;
    if (step + 1 == kGemmBatchSteps) {
      scalar << " and more";
    } else if (kGemmBatchBounds[step] > first) {
      scalar << " to " << kGemmBatchBounds[step];
    }
  }
  if (!scalar.str().empty()) {
    CERR << "OpenCL: conv_tail with a channel per work item for batches of"
         << scalar.str() << " positions.";
  }
}

void OpenCLRuntime::SetBatchConfig(int step, const GemmConfig& config) {
  batch_configs_[step] = config;
  BuildVariants();
}

std::string OpenCLRuntime::DescribeGemmConfig(const GemmConfig& config) {
  return GemmConfigString(config);
}

void OpenCLRuntime::SaveBatchConfigs() const {
  if (tuner_file_.empty()) return;
  SaveTuning(tuner_file_, tuner_key_, gemm_config_, gemm_small_config_,
             batch_configs_);
}

bool OpenCLRuntime::GemmFixedGroup(const GemmConfig& config) const {
  const size_t rows = config.group_rows();
  const size_t outs = config.group_outs();
  const size_t limit =
      std::min(max_work_item_sizes_[0], max_work_item_sizes_[1]);
  return config.kb > 0 && rows <= limit && outs <= limit &&
         rows * outs <= max_work_group_size_;
}

void OpenCLRuntime::GemmWorkSizes(const GemmConfig& config, size_t* global,
                                  size_t* local) const {
  local[0] = config.kb > 0 ? config.group_rows() : 8;
  local[1] = config.kb > 0 ? config.group_outs() : 8;
  local[2] = 1;
  if (GemmFixedGroup(config)) {
    // Full groups, also where the problem is smaller than a group: the
    // items past the end only take part in the copies.
    for (int i = 0; i < 2; i++) global[i] = RoundUp(global[i], local[i]);
  } else {
    FitWorkSizes(3, global, local);
  }
  if (GemmMode(config) & 1) {
    // See GEMM_TILES_FIRST in the kernel.
    std::swap(global[0], global[1]);
    std::swap(local[0], local[1]);
  }
}

int OpenCLRuntime::GemmPackWidth(const GemmConfig& config) const {
  // A tile of 8 outputs is slower on weights that are packed for tiles of
  // 4 than on its own (by a sixth on a Radeon RX 470), a narrow tile on
  // weights for wider ones is not. So the tiles up to 8 wide that go
  // through local memory all read weights that are packed 8 wide, and any
  // of them can stand in for another.
  const int width = config.tile_width();
  return config.kb > 0 && width < 8 && config.group_outs() * width % 8 == 0 &&
                 GemmFixedGroup(config)
             ? 8
             : width;
}

bool OpenCLRuntime::GemmFitsPacking(const GemmConfig& config,
                                    int pack_width) const {
  const int width = config.tile_width();
  if (GemmPackWidth(config) == pack_width) return true;
  // Work items of another width that share the packed tiles, see the
  // kernel: the groups have to cover whole packed tiles.
  return config.kb > 0 && pack_width % 4 == 0 && width <= 64 &&
         config.group_outs() * width % pack_width == 0 &&
         GemmFixedGroup(config);
}

std::string OpenCLRuntime::GemmBuildOptions(const GemmConfig& config,
                                            int pack_width) const {
  std::ostringstream options;
  options << kBuildOptions << " -DTB=" << config.tb << " -DTO=" << config.to
          << " -DVW=" << config.vw;
  if (config.kb > 0) {
    options << " -DKB=" << config.kb << " -DGROUP_R=" << config.group_rows()
            << " -DGROUP_O=" << config.group_outs();
  }
  if (gpu_kernels_) {
    // Columns per iteration, see the kernel: as many as leave the weights of
    // an iteration at about 64 values.
    int ku = 4;
    if (config.kb == 0) {
      ku = 16;
      while (ku > 2 && ku * config.tile_width() > 64) ku /= 2;
    }
    options << " -DKU=" << ku;
  }
  if (GemmFixedGroup(config)) options << " -DGEMM_FIXED_GROUP";
  if (GemmMode(config) & 1) options << " -DGEMM_TILES_FIRST";
  if (GemmMode(config) & 2) options << " -DGEMM_SPREAD";
  if (pack_width == 0) pack_width = GemmPackWidth(config);
  if (pack_width != config.tile_width()) {
    options << " -DPACK_WIDTH=" << pack_width;
  }
  if (fp16_) options << " -DLC0_FP16_WEIGHTS";
  if (has_fma_) options << kFmaOption;
  return options.str();
}

ClMem OpenCLRuntime::CreateBuffer(size_t bytes, const void* host_data) const {
  cl_int error;
  // A zero sized buffer is an error, and so is a null one for some drivers.
  bytes = std::max<size_t>(bytes, 4);
  ClMem buffer(clCreateBuffer(
      context(), CL_MEM_READ_WRITE | (host_data ? CL_MEM_COPY_HOST_PTR : 0),
      bytes, const_cast<void*>(host_data), &error));
  ClCheck(error, "clCreateBuffer");
  return buffer;
}

ClMem OpenCLRuntime::CreateFloatBuffer(const std::vector<float>& data) const {
  return CreateBuffer(data.size() * sizeof(float), data.data());
}

ClMem OpenCLRuntime::CreateGemmWeightsBuffer(
    const std::vector<float>& data) const {
  if (!fp16_) return CreateFloatBuffer(data);
  std::vector<uint16_t> half(data.size());
  for (size_t i = 0; i < data.size(); i++) half[i] = FP32toFP16(data[i]);
  return CreateBuffer(half.size() * sizeof(uint16_t), half.data());
}

size_t OpenCLRuntime::GroupSize(size_t wanted) const {
  const size_t limit = std::min(max_work_group_size_, max_work_item_sizes_[0]);
  size_t size = 1;
  while (size * 2 <= wanted && size * 2 <= limit) size *= 2;
  return size;
}

size_t OpenCLRuntime::AttentionLocalBytes(int depth) {
  // Keys and values of the 64 squares, see the kernel.
  return 2 * 64 * RoundUp(depth, 16) * sizeof(cl_float);
}

bool OpenCLRuntime::AttentionGroup(int depth) const {
  return gpu_kernels_ && max_work_group_size_ >= 64 &&
         max_work_item_sizes_[0] >= 64 &&
         AttentionLocalBytes(depth) <= local_mem_size_;
}

void OpenCLRuntime::FitWorkSizes(int dims, size_t* global,
                                 size_t* local) const {
  size_t total = 1;
  for (int i = 0; i < dims; i++) {
    while (local[i] > max_work_item_sizes_[i]) local[i] /= 2;
    // No point in a group that is (much) larger than the work.
    while (local[i] > 1 && local[i] / 2 >= global[i]) local[i] /= 2;
    local[i] = std::max<size_t>(local[i], 1);
    total *= local[i];
  }
  while (total > max_work_group_size_) {
    const int largest =
        static_cast<int>(std::max_element(local, local + dims) - local);
    if (local[largest] <= 1) break;
    total /= local[largest];
    local[largest] /= 2;
    total *= local[largest];
  }
  for (int i = 0; i < dims; i++) global[i] = RoundUp(global[i], local[i]);
}

// Times the gemm kernel for a set of tile shapes on a matrix typical for the
// network and returns the fastest one. Shapes that fail to build, to run or
// that give wrong results (driver bugs) are skipped.
GemmConfig OpenCLRuntime::TuneGemm(
    int width, bool conv, bool verbose, GemmConfig* small,
    GemmBatchConfigs* batch_configs,
    GemmBatchCandidates* batch_candidates) const {
  static const GemmConfig kPlainCandidates[] = {
      {2, 4, 4},  {4, 2, 4},  {4, 4, 4},  {2, 8, 4},  {4, 8, 4},  {8, 2, 4},
      {8, 4, 4},  {2, 2, 8},  {4, 1, 8},  {4, 2, 8},  {2, 4, 8},  {4, 4, 8},
      {8, 2, 8},  {2, 1, 16}, {4, 1, 16}, {2, 2, 16}, {4, 2, 16}, {8, 1, 16},
      {2, 4, 16}, {4, 4, 16}, {8, 2, 16},
  };
  // The variant that goes through local memory, for GPUs.
  static const GemmConfig kGroupCandidates[] = {
      {4, 4, 4, 32, 8},
      {4, 4, 4, 16, 8},
      {2, 4, 4, 32, 8},
      {4, 2, 4, 32, 8},
      {8, 2, 4, 32, 8},
      {2, 8, 4, 16, 8},
      {4, 8, 4, 16, 8},
      {2, 4, 8, 16, 8},
      {4, 2, 8, 32, 8},
      {4, 4, 4, 16, 16},
      {2, 2, 4, 32, 16},
      {4, 2, 4, 32, 16},
      {2, 4, 4, 16, 16},
      {4, 4, 4, 8, 16},
      {4, 2, 4, 16, 16},
      {4, 2, 4, 64, 8},
      {2, 2, 4, 64, 8},
      {2, 1, 8, 64, 8},
      {4, 1, 8, 32, 16},
      {2, 2, 4, 32, 32},
      {2, 1, 8, 32, 32},
      {4, 2, 4, 32, 32},
      {4, 1, 8, 32, 32},
      {1, 2, 4, 32, 64},
      {2, 2, 4, 32, 64},
      {1, 2, 4, 64, 64},
      // Twice the outputs per group for the same tile.
      {4, 1, 4, 32, 32, 16},
      // 64 columns at a time and one or two waves per group, for the small
      // batches: 16, 32 or 64 rows per group.
      {1, 1, 8, 64, 16, 8},
      {2, 1, 8, 64, 16, 8},
      {2, 2, 4, 64, 16, 8},
      {2, 1, 8, 64, 16, 4},
      {2, 1, 8, 32, 16, 8},
      {1, 1, 8, 64, 32, 4},
      {2, 1, 8, 64, 32, 4},
      {4, 1, 8, 64, 16, 4},
  };
  // Small tiles. A work item with a small tile is done quickly, which is
  // what counts on a GPU when a batch is too small to keep it busy.
  static const GemmConfig kSmallCandidates[] = {
      {1, 2, 4},         {2, 1, 4},         {1, 4, 4},
      {2, 2, 4},         {1, 1, 8},         {1, 2, 8},
      {2, 1, 8},         {1, 1, 16},        {2, 1, 4, 32, 16},
      {1, 2, 4, 32, 16}, {2, 2, 4, 16, 16}, {1, 4, 4, 32, 16},
      {4, 1, 4, 32, 16}, {2, 1, 8, 32, 16},
  };
  std::vector<GemmConfig> configs(std::begin(kPlainCandidates),
                                  std::end(kPlainCandidates));

  if (gpu_kernels_) {
    std::vector<GemmConfig> gpu_configs(std::begin(kGroupCandidates),
                                        std::end(kGroupCandidates));
    gpu_configs.insert(gpu_configs.end(), std::begin(kSmallCandidates),
                       std::end(kSmallCandidates));
    for (const auto& config : gpu_configs) {
      // The two blocks have to fit into the local memory of the device.
      const size_t needed = sizeof(float) * config.kb *
                            (config.group_rows() * config.tb +
                             config.group_outs() * config.tile_width());
      if (needed > local_mem_size_) continue;
      configs.push_back(config);
      // The two ways to launch it that have been the fastest for one tile
      // or another: rows first with the copies in launch order, and tiles
      // first with the copies spread.
      if (config.kb > 0) {
        configs.push_back(config);
        configs.back().mode = 3;
      }
    }
  }
  CERR << "OpenCL: tuning the gemm kernel for this device and network size, "
          "this is only done once...";
  const int in_size = width;
  const int out_size = width;
  // The shape of the test. On a CPU a single matrix with enough rows for a
  // run to take a measurable amount of time (about 32M multiply-adds). On
  // GPUs the shape matters more, so the test is 16 times larger
  // and looks like what the network runs for a batch of 8 to 64 positions:
  // the 16 matrices of a Winograd convolution with 16 rows per position, or
  // one matrix with a row per square. The smaller batches get tiles of
  // their own further down.
  int matrices = 1;
  int rows_per_position = 0;
  int rows;
  if (!gpu_kernels_) {
    rows = static_cast<int>(std::clamp<size_t>(
        RoundUp((size_t{32} << 20) / (static_cast<size_t>(width) * width), 64),
        256, 4096));
  } else {
    matrices = conv ? 16 : 1;
    rows_per_position = conv ? 16 : 64;
    const size_t position_work =
        static_cast<size_t>(matrices) * rows_per_position * width * width;
    const int positions = static_cast<int>(
        std::clamp<size_t>((size_t{32} << 24) / position_work, 8, 64));
    rows = rows_per_position * positions;
  }

  // Pseudo-random data in [-1, 1).
  uint32_t state = 12345;
  auto fill = [&state](std::vector<float>& v) {
    for (auto& x : v) {
      state = state * 1664525u + 1013904223u;
      x = static_cast<int32_t>(state) * (1.0f / 2147483648.0f);
    }
  };
  // The outputs that are checked are in the first matrix.
  std::vector<float> x(static_cast<size_t>(matrices) * rows * in_size);
  std::vector<float> w(static_cast<size_t>(matrices) * out_size * in_size);
  std::vector<float> b(out_size);
  fill(x);
  fill(w);
  fill(b);
  // Reference values for the first and the last output.
  const int checks[2][2] = {{0, 0}, {rows - 1, out_size - 1}};
  float expected[2];
  for (int c = 0; c < 2; c++) {
    double sum = b[checks[c][1]];
    for (int i = 0; i < in_size; i++) {
      sum += static_cast<double>(
                 x[static_cast<size_t>(checks[c][0]) * in_size + i]) *
             w[static_cast<size_t>(checks[c][1]) * in_size + i];
    }
    expected[c] = static_cast<float>(sum);
  }

  const ClMem x_buf = CreateFloatBuffer(x);
  const ClMem y_buf = CreateBuffer(static_cast<size_t>(matrices) * rows *
                                   out_size * sizeof(float));
  cl_int error;
  const ClQueue queue(clCreateCommandQueue(context(), device_, 0, &error));
  ClCheck(error, "clCreateCommandQueue");

  struct Candidate {
    GemmConfig config;
    ClProgram program;
    ClKernel kernel;
    ClMem weights;
    ClMem bias;
    // Launches per timed run.
    int launches = 1;
    double time = std::numeric_limits<double>::max();
  };
  // Runs a candidate @launches times in a row on the first @run_rows rows
  // and returns the time per launch, or a negative number on errors. On a
  // GPU the time of a single launch says little: waiting for it takes
  // longer than most launches do, and a launch that follows an idle device
  // is slower than one in the middle of an evaluation.
  auto run = [&](const Candidate& candidate, int run_rows, int launches) {
    const cl_int rows_arg = run_rows;
    if (clSetKernelArg(candidate.kernel.get(), 4, sizeof(cl_int), &rows_arg) !=
        CL_SUCCESS) {
      return -1.0;
    }
    const GemmConfig& config = candidate.config;
    size_t global[3] = {
        static_cast<size_t>((run_rows + config.tb - 1) / config.tb),
        static_cast<size_t>((out_size + config.tile_width() - 1) /
                            config.tile_width()),
        static_cast<size_t>(matrices)};
    size_t local[3];
    GemmWorkSizes(config, global, local);
    const auto start = std::chrono::steady_clock::now();
    cl_int result = CL_SUCCESS;
    for (int i = 0; i < launches && result == CL_SUCCESS; i++) {
      result =
          clEnqueueNDRangeKernel(queue.get(), candidate.kernel.get(), 3,
                                 nullptr, global, local, 0, nullptr, nullptr);
    }
    // Wait in any case, so that nothing is left in the queue.
    const cl_int finished = clFinish(queue.get());
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    return result == CL_SUCCESS && finished == CL_SUCCESS
               ? elapsed.count() / launches
               : -1.0;
  };
  // The number of launches for a timed run, from the time of a single one:
  // as many as take a few hundredths of a second together. Drivers reset
  // the device when a job takes seconds.
  auto launches_for = [&](double single) {
    if (!gpu_kernels_ || single <= 0.0) return 1;
    return std::clamp(static_cast<int>(0.03 / single), 1, 16);
  };

  // Builds a candidate and checks that it works. One that is narrower than
  // the tiles of @packed reads the weights of that one.
  auto prepare = [&](const GemmConfig& config, const Candidate* packed,
                     Candidate* candidate) {
    candidate->config = config;
    candidate->program = BuildProgram(
        kCommonSource + kGemmSource,
        GemmBuildOptions(config, packed ? GemmPackWidth(packed->config) : 0),
        /* throw_on_error */ false);
    if (!candidate->program) return false;
    cl_int error;
    candidate->kernel =
        ClKernel(clCreateKernel(candidate->program.get(), "gemm", &error));
    if (error != CL_SUCCESS) return false;
    if (!packed) {
      candidate->weights = CreateGemmWeightsBuffer(PackGemmWeights(
          w, matrices, out_size, in_size, GemmPackWidth(config)));
      candidate->bias = CreateFloatBuffer(PadGemmBias(b, config));
    }
    const cl_mem mems[] = {
        x_buf.get(), packed ? packed->weights.get() : candidate->weights.get(),
        packed ? packed->bias.get() : candidate->bias.get(), y_buf.get()};
    const cl_int ints[] = {rows,
                           in_size,
                           out_size,
                           in_size,
                           out_size,
                           /* ACTIVATION_NONE */ 3,
                           /* use_bias */ 1};
    for (cl_uint i = 0; i < 4; i++) {
      error |=
          clSetKernelArg(candidate->kernel.get(), i, sizeof(cl_mem), &mems[i]);
    }
    for (cl_uint i = 0; i < 7; i++) {
      error |= clSetKernelArg(candidate->kernel.get(), 4 + i, sizeof(cl_int),
                              &ints[i]);
    }
    if (error != CL_SUCCESS) return false;
    // Warm-up run (it may include the final code generation), then compare
    // two outputs with the reference.
    if (run(*candidate, rows, 1) < 0.0) return false;
    bool correct = true;
    for (int c = 0; c < 2 && correct; c++) {
      const size_t index =
          static_cast<size_t>(checks[c][0]) * out_size + checks[c][1];
      float value = 0.0f;
      error = clEnqueueReadBuffer(queue.get(), y_buf.get(), CL_TRUE,
                                  index * sizeof(float), sizeof(float), &value,
                                  0, nullptr, nullptr);
      correct = error == CL_SUCCESS &&
                std::abs(value - expected[c]) <=
                    0.02f * std::max(1.0f, std::abs(expected[c]));
    }
    if (!correct) {
      CERR << "OpenCL: gemm tile " << GemmConfigString(config)
           << " gives wrong results on this device, skipping it.";
      return false;
    }
    candidate->launches = launches_for(run(*candidate, rows, 1));
    return true;
  };
  std::vector<Candidate> candidates;
  for (const auto& config : configs) {
    Candidate candidate;
    if (prepare(config, nullptr, &candidate)) {
      candidates.push_back(std::move(candidate));
    }
  }
  if (candidates.empty()) {
    throw Exception("OpenCL: no working gemm kernel found for this device.");
  }

  // Time them, several rounds over all the candidates so that a burst of
  // other activity on the machine doesn't decide the outcome. The minimum
  // of the runs counts.
  const auto tuning_start = std::chrono::steady_clock::now();
  for (int round = 0; round < 50; round++) {
    for (auto& candidate : candidates) {
      const double time = run(candidate, rows, candidate.launches);
      if (time >= 0.0) candidate.time = std::min(candidate.time, time);
    }
    // Three rounds at least, then stop after a few seconds.
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - tuning_start;
    if (round >= 2 && elapsed.count() > 3.0) break;
  }

  // The other two ways to launch the fastest three tiles.
  if (gpu_kernels_) {
    std::vector<size_t> order;
    for (size_t i = 0; i < candidates.size(); i++) {
      if (candidates[i].config.kb > 0) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&candidates](size_t a, size_t b) {
      return candidates[a].time < candidates[b].time;
    });
    std::vector<Candidate> more;
    for (size_t k = 0; k < order.size() && more.size() < 6; k++) {
      for (const int mode : {1, 2}) {
        GemmConfig config = candidates[order[k]].config;
        config.mode = mode;
        bool known = false;
        for (const auto& candidate : candidates) {
          known = known || SameGemmConfig(candidate.config, config);
        }
        for (const auto& candidate : more) {
          known = known || SameGemmConfig(candidate.config, config);
        }
        Candidate candidate;
        if (!known && prepare(config, nullptr, &candidate)) {
          more.push_back(std::move(candidate));
        }
      }
    }
    for (int round = 0; round < 5; round++) {
      for (auto& candidate : more) {
        const double time = run(candidate, rows, candidate.launches);
        if (time >= 0.0) candidate.time = std::min(candidate.time, time);
      }
    }
    for (auto& candidate : more) candidates.push_back(std::move(candidate));
  }

  const double flop = 2.0 * matrices * rows * in_size * out_size;
  // A tile with the tiles first skips the sums of the waves past the end
  // of a batch that does not fill its last group, which is worth 6 to 8%
  // right after a group boundary and nothing at one. That counts as 3%
  // here, where the test fills its groups.
  auto score = [](const Candidate& candidate) {
    return candidate.time * (candidate.config.mode & 1 ? 0.97 : 1.0);
  };
  const Candidate* best = &candidates[0];
  const Candidate* best_plain = nullptr;
  for (const auto& candidate : candidates) {
    if (verbose) {
      std::ostringstream text;
      text << "OpenCL tuner: " << GemmConfigString(candidate.config) << ": "
           << candidate.time * 1e3 << " ms, " << flop / candidate.time * 1e-9
           << " GFLOPS";
      CERR << text.str();
    }
    if (score(candidate) < score(*best)) best = &candidate;
    if (candidate.config.kb == 0 &&
        (!best_plain || candidate.time < best_plain->time)) {
      best_plain = &candidate;
    }
  }
  *small = best_plain ? best_plain->config : best->config;
  small->kb = 0;
  small->mode = 0;

  // Tiles for small batches that are narrower than the packed ones, see
  // the kernel: rows, width, columns at a time, rows of a group and the
  // outputs it covers. They are only timed on the small tests below.
  static const int kNarrowCandidates[][5] = {
      {1, 4, 64, 16, 64}, {1, 4, 64, 16, 32}, {1, 4, 64, 32, 32},
      {2, 4, 64, 16, 64}, {2, 4, 64, 16, 32}, {1, 4, 32, 16, 64},
      {2, 4, 32, 32, 32}, {1, 2, 64, 16, 64}, {1, 2, 64, 16, 32},
      {1, 2, 64, 32, 32}, {2, 2, 64, 16, 32}, {1, 1, 64, 16, 64},
      {1, 1, 64, 16, 32}, {1, 1, 64, 16, 16}, {1, 1, 64, 32, 32},
      {2, 1, 64, 16, 32},
  };
  std::vector<Candidate> narrow;
  if (gpu_kernels_ && best->config.kb > 0) {
    const int pack_width = GemmPackWidth(best->config);
    // The tiles of other widths can run on the weights as they are packed
    // for the winner. Which of them are worth building for that: the
    // fastest three of every small test, with their own packing.
    std::vector<size_t> rebuild;
    for (int step = 0; step + 1 < kGemmBatchSteps; step++) {
      const int run_rows = rows_per_position * kGemmBatchBounds[step];
      if (run_rows >= rows) break;
      std::vector<std::pair<double, size_t>> ranked;
      for (size_t i = 0; i < candidates.size(); i++) {
        const Candidate& candidate = candidates[i];
        if (candidate.config.kb == 0 ||
            GemmPackWidth(candidate.config) == pack_width ||
            !GemmFitsPacking(candidate.config, pack_width)) {
          continue;
        }
        const int launches = launches_for(run(candidate, run_rows, 1));
        double fastest = -1.0;
        for (int round = 0; round < 2; round++) {
          const double time = run(candidate, run_rows, launches);
          if (time >= 0.0 && (fastest < 0.0 || time < fastest)) fastest = time;
        }
        if (fastest >= 0.0) ranked.emplace_back(fastest, i);
      }
      std::sort(ranked.begin(), ranked.end());
      for (size_t k = 0; k < ranked.size() && k < 3; k++) {
        if (std::find(rebuild.begin(), rebuild.end(), ranked[k].second) ==
            rebuild.end()) {
          rebuild.push_back(ranked[k].second);
        }
      }
    }
    for (const size_t i : rebuild) {
      Candidate candidate;
      if (prepare(candidates[i].config, best, &candidate)) {
        narrow.push_back(std::move(candidate));
      }
    }
    for (int both = 0;
         both < 2 * static_cast<int>(std::size(kNarrowCandidates)); both++) {
      const auto& shape = kNarrowCandidates[both / 2];
      GemmConfig config;
      config.mode = both % 2 == 0 ? 3 : 0;
      config.tb = shape[0];
      config.to = shape[1] == 2 ? 2 : 1;
      config.vw = shape[1] == 2 ? 1 : shape[1];
      config.kb = shape[2];
      config.group = shape[3];
      config.group_o = shape[4] / shape[1];
      const size_t needed =
          sizeof(float) * config.kb * (config.group * config.tb + shape[4]);
      bool known = false;
      for (const auto& candidate : candidates) {
        known = known || SameGemmConfig(candidate.config, config);
      }
      for (const auto& candidate : narrow) {
        known = known || SameGemmConfig(candidate.config, config);
      }
      if (known || shape[1] > pack_width || needed > local_mem_size_ ||
          !IsValidGemmConfig(config) || !GemmFitsPacking(config, pack_width)) {
        continue;
      }
      Candidate candidate;
      if (prepare(config, best, &candidate)) {
        narrow.push_back(std::move(candidate));
      }
    }
  }
  // The candidates of the small tests.
  std::vector<const Candidate*> batch_tiles;
  size_t winner = 0;
  for (const auto& candidate : candidates) {
    if (GemmPackWidth(candidate.config) != GemmPackWidth(best->config)) {
      continue;
    }
    if (&candidate == best) winner = batch_tiles.size();
    batch_tiles.push_back(&candidate);
  }
  for (const auto& candidate : narrow) batch_tiles.push_back(&candidate);

  // See gemm_variant(): the fastest tile for the small batch sizes. The
  // winner stays unless another one is clearly faster.
  batch_configs->fill(best->config);
  *batch_candidates = {};
  for (int step = 0; gpu_kernels_ && step + 1 < kGemmBatchSteps; step++) {
    const int positions = kGemmBatchBounds[step];
    const int run_rows = rows_per_position * positions;
    if (run_rows >= rows) break;
    std::vector<double> times(batch_tiles.size(), -1.0);
    std::vector<int> launches(batch_tiles.size(), 0);
    for (int round = 0; round < 4; round++) {
      for (size_t i = 0; i < batch_tiles.size(); i++) {
        const Candidate& candidate = *batch_tiles[i];
        if (launches[i] == 0) {
          launches[i] = launches_for(run(candidate, run_rows, 1));
        }
        const double time = run(candidate, run_rows, launches[i]);
        if (time >= 0.0 && (times[i] < 0.0 || time < times[i])) {
          times[i] = time;
        }
      }
    }
    size_t fastest = winner;
    for (size_t i = 0; i < batch_tiles.size(); i++) {
      if (times[i] < 0.0) continue;
      if (verbose) {
        CERR << "OpenCL tuner: " << positions
             << " positions: " << GemmConfigString(batch_tiles[i]->config)
             << ": " << times[i] * 1e6 << " us";
      }
      if (times[fastest] < 0.0 || times[i] < times[fastest]) fastest = i;
    }
    if (times[winner] < 0.0 || times[fastest] < 0.95 * times[winner]) {
      (*batch_configs)[step] = batch_tiles[fastest]->config;
    }
    // The tiles to choose from on the real network: the winner and the
    // fastest few here.
    std::vector<size_t> order;
    for (size_t i = 0; i < batch_tiles.size(); i++) {
      if (times[i] >= 0.0 && i != winner) order.push_back(i);
    }
    std::sort(order.begin(), order.end(),
              [&times](size_t a, size_t b) { return times[a] < times[b]; });
    // Of the narrow ones and of the others, they differ in how well the
    // time of a row of launches predicts that of the network.
    constexpr int kOfAKind[2] = {5, 3};
    auto& chosen = (*batch_candidates)[step];
    chosen.assign(1, best->config);
    int taken[2] = {0, 0};
    for (const size_t i : order) {
      const GemmConfig& config = batch_tiles[i]->config;
      const int kind = config.tile_width() < best->config.tile_width();
      if (taken[kind]++ < kOfAKind[kind]) chosen.push_back(config);
    }
  }
  // The large batches: the test above is smaller than what a wide network
  // moves for 64 positions, so the fastest few of it are timed in the
  // network as well.
  if (gpu_kernels_) {
    std::vector<const Candidate*> order;
    for (const Candidate* candidate : batch_tiles) {
      if (candidate != best &&
          candidate->time < std::numeric_limits<double>::max()) {
        order.push_back(candidate);
      }
    }
    std::sort(order.begin(), order.end(),
              [](const Candidate* a, const Candidate* b) {
                return a->time < b->time;
              });
    // Four of each launch order: which block a group finds in the caches
    // depends on it, and the test here does not tell.
    auto& chosen = (*batch_candidates)[kGemmBatchSteps - 1];
    chosen.assign(1, best->config);
    int taken[2] = {0, 0};
    for (const Candidate* candidate : order) {
      if (taken[candidate->config.mode & 1]++ < 4) {
        chosen.push_back(candidate->config);
      }
    }
  }
  const double gflops = flop / best->time * 1e-9;
  CERR << "OpenCL: tuning done, " << static_cast<int>(gflops * 10) / 10.0
       << " GFLOPS.";
  return best->config;
}

bool OpenCLRuntime::LoadTuning(const std::string& file, const std::string& key,
                               GemmConfig* config, GemmConfig* small,
                               GemmBatchConfigs* batch_configs) {
  std::ifstream in(file);
  std::string line;
  while (std::getline(in, line)) {
    const auto pos = line.rfind('=');
    if (pos == std::string::npos || line.compare(0, pos, key) != 0) continue;
    // The tile, the one of the small layers and the ones for small batches:
    // seven numbers each. Then for every batch step whether conv_tail handles
    // a channel per item.
    std::vector<int> numbers;
    std::istringstream values(line.substr(pos + 1));
    std::string field;
    bool valid = true;
    while (valid && std::getline(values, field, ',')) {
      char* end = nullptr;
      const long number = std::strtol(field.c_str(), &end, 10);
      valid = !field.empty() && *end == 0 && number >= 0 && number <= 4096;
      numbers.push_back(static_cast<int>(number));
    }
    if (!valid ||
        numbers.size() != 7 * (2 + kGemmBatchSteps) + kGemmBatchSteps) {
      continue;
    }
    std::array<GemmConfig, 2 + kGemmBatchSteps> loaded;
    for (size_t i = 0; i < loaded.size(); i++) {
      loaded[i] =
          GemmConfig{numbers[7 * i],     numbers[7 * i + 1], numbers[7 * i + 2],
                     numbers[7 * i + 3], numbers[7 * i + 4], numbers[7 * i + 5],
                     numbers[7 * i + 6]};
      valid = valid && IsValidGemmConfig(loaded[i]);
    }
    if (!valid) continue;
    *config = loaded[0];
    *small = loaded[1];
    std::copy(loaded.begin() + 2, loaded.end(), batch_configs->begin());
    for (int step = 0; step < kGemmBatchSteps; step++) {
      tail_scalar_steps_[step] =
          numbers[7 * (2 + kGemmBatchSteps) + step] != 0 ? 1 : 0;
    }
    return true;
  }
  return false;
}

void OpenCLRuntime::SaveTuning(const std::string& file, const std::string& key,
                               const GemmConfig& config,
                               const GemmConfig& small,
                               const GemmBatchConfigs& batch_configs) const {
  // Keep the entries of other devices and networks.
  std::vector<std::string> lines;
  {
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
      const auto pos = line.rfind('=');
      if (pos != std::string::npos && line.compare(0, pos, key) == 0) continue;
      lines.push_back(line);
    }
  }
  std::ofstream out(file, std::ios::trunc);
  if (!out) {
    CERR << "OpenCL: could not write the tuning results to " << file << ".";
    return;
  }
  for (const auto& line : lines) out << line << "\n";
  out << key << "=";
  auto write = [&out](const GemmConfig& c) {
    out << c.tb << "," << c.to << "," << c.vw << "," << c.kb << "," << c.group
        << "," << c.group_o << "," << c.mode;
  };
  write(config);
  out << ",";
  write(small);
  for (const auto& batch_config : batch_configs) {
    out << ",";
    write(batch_config);
  }
  for (const int scalar : tail_scalar_steps_) out << "," << scalar;
  out << "\n";
}

}  // namespace opencl_backend
}  // namespace lczero
