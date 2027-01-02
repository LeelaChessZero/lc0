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

#pragma once

#include <array>
#include <cstddef>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "neural/backends/opencl/opencl_common.h"
#include "utils/optionsdict.h"

namespace lczero {
namespace opencl_backend {

// Shape of the register tile of the gemm kernel, see kernels/gemm.opencl.
struct GemmConfig {
  int tb = 4;  // Rows of the activation matrix per work item.
  int to = 4;  // Vectors of outputs per work item.
  int vw = 4;  // Vector width.
  // Columns that the work items of a group copy to local memory at a time
  // (the variant of the kernel for GPUs), 0 to read from global memory.
  int kb = 0;
  // Work group size of that variant, in rows and in output tiles. A group
  // that covers more rows reads fewer weights per row, one that covers more
  // output tiles reads X less often. Without @group_o the groups are 8x8,
  // 16x16, 32x8 or 64x4 items.
  int group = 8;
  int group_o = 0;
  // How that variant is launched, as a sum: 1 if the output tiles are the
  // first dimension of the launch and not the rows (GEMM_TILES_FIRST in
  // the kernel), 2 if the work items share the copies across the launch
  // order (GEMM_SPREAD).
  int mode = 0;
  int group_rows() const { return group; }
  int group_outs() const {
    return group_o > 0 ? group_o : group <= 16 ? group : 256 / group;
  }
  // Number of outputs a work item computes for each of its rows.
  int tile_width() const { return to * vw; }
};

// Reorders [batch][out_size][in_size] weights the way the gemm kernel reads
// them: [batch][output tile][in_size][tile width], zero padded.
std::vector<float> PackGemmWeights(const std::vector<float>& weights, int batch,
                                   int out_size, int in_size, int width);
// Pads the bias to a multiple of the tile width.
std::vector<float> PadGemmBias(const std::vector<float>& bias,
                               const GemmConfig& config);

// Owns the OpenCL context of the selected device and the compiled kernels.
// Shared by all the computations of one network.
class OpenCLRuntime {
 public:
  // @fp16 selects half precision storage of the gemm weights. @tune_width is
  // the typical layer width (filters or embedding size) of the network and
  // @tune_conv tells whether its matrix multiplications are mostly those of
  // 3x3 convolutions; the gemm kernel is tuned for that.
  OpenCLRuntime(const OptionsDict& options, bool fp16, int tune_width,
                bool tune_conv);

  cl_context context() const { return context_.get(); }
  cl_device_id device() const { return device_; }
  cl_program gemm_program() const { return gemm_program_.get(); }
  // The gemm kernel for layers with only a few rows per position, see
  // gemm_small_config().
  cl_program gemm_small_program() const {
    return gemm_small_program_ ? gemm_small_program_.get()
                               : gemm_program_.get();
  }
  cl_program layers_program() const { return layers_program_.get(); }
  // The convolution kernels with one channel per work item, or null. A
  // small batch leaves most of a GPU idle, and what conv_tail takes then
  // is the number of instructions of a work item: a vector of four
  // channels is four times the instructions of a single one. tail_scalar()
  // tells whether to use that conv_tail for a batch of @n; like the gemm
  // tiles it is chosen per batch step by timing the network.
  cl_program scalar_program() const { return scalar_program_.get(); }
  bool tail_scalar(int n) const {
    return tail_scalar_steps_[BatchStep(n)] != 0;
  }
  // Whether tail_scalar() is still to be chosen, and the choice of a step.
  bool select_tail_scalar() const { return select_tail_scalar_; }
  void SetTailScalar(int step, bool scalar) {
    tail_scalar_steps_[step] = scalar ? 1 : 0;
  }
  // Whether the tuner has just run, so that the choices that are made in
  // the network are still to be made.
  bool tuned_now() const { return !tuner_file_.empty(); }

  bool fp16() const { return fp16_; }
  bool is_cpu() const { return is_cpu_; }
  size_t max_alloc_size() const { return max_alloc_size_; }
  int compute_units() const { return compute_units_; }
  const GemmConfig& gemm_config() const { return gemm_config_; }
  // The tile for layers with only a few rows per position. It differs from
  // gemm_config() when that one goes through local memory: stepping through
  // the columns a block at a time only pays off when there is enough work
  // to keep the device busy meanwhile.
  const GemmConfig& gemm_small_config() const { return gemm_small_config_; }
  // On a GPU the tile that gets the most done per second on a large batch
  // is not the fastest on a small one, which neither fills its work groups
  // nor keeps the device busy. The tuner therefore also times the tiles of
  // the same packing on a few small batches. gemm_variant() is the kernel
  // for a batch of @n:
  // 0 is the one of gemm_config(), the others are only there if the tuner
  // found a faster tile for some of those batch sizes.
  // The batch sizes fall into ranges that each have a tile of their own:
  // one tile is not the fastest for 5 and for 8 positions (it was 5% off
  // for one or the other on a Radeon RX 470), so the ranges are short. The
  // last one has all the batches of more than 16 positions.
  static constexpr int kGemmBatchSteps = 8;
  static constexpr int kGemmBatchBounds[kGemmBatchSteps] = {1, 2,  4,  6,
                                                            8, 12, 16, 1 << 30};
  static int BatchStep(int n) {
    int step = 0;
    while (step + 1 < kGemmBatchSteps && n > kGemmBatchBounds[step]) step++;
    return step;
  }
  static int BatchStepFirst(int step) {
    return step == 0 ? 1 : kGemmBatchBounds[step - 1] + 1;
  }
  using GemmBatchConfigs = std::array<GemmConfig, kGemmBatchSteps>;
  int gemm_variant(int n) const { return gemm_batch_variant_[BatchStep(n)]; }
  int gemm_variants() const {
    return static_cast<int>(gemm_variant_configs_.size());
  }
  const GemmConfig& gemm_variant_config(int variant) const {
    return gemm_variant_configs_[variant];
  }
  cl_program gemm_variant_program(int variant) const {
    return gemm_variant_programs_[variant];
  }
  // The tuner times a tile on one kind of launch, in a row of its own kind.
  // For the small batches that says too little: the tiles are close and in
  // an evaluation they rank differently. So when the tuner has just run,
  // the network times evaluations with the best few tiles of every step
  // (batch_candidates(), empty otherwise), keeps the fastest
  // (SetBatchConfig()) and has the choice written to the tuning file
  // (SaveBatchConfigs()).
  using GemmBatchCandidates =
      std::array<std::vector<GemmConfig>, kGemmBatchSteps>;
  const std::vector<GemmConfig>& batch_candidates(int step) const {
    return batch_candidates_[step];
  }
  void SetBatchConfig(int step, const GemmConfig& config);
  // A tile in words, for the log.
  static std::string DescribeGemmConfig(const GemmConfig& config);
  void SaveBatchConfigs() const;
  // Writes the tiles of the batch steps to the log.
  void LogBatchConfigs() const;
  void LogTailScalar() const;
  size_t local_mem_size() const { return local_mem_size_; }
  // Vector width of the kernels other than gemm; they handle this many
  // channels per work item.
  int vector_width() const { return vector_width_; }
  // Whether to collect the time of every kernel launch: 1 from the
  // timestamps of the device, 2 by waiting for every launch (slow).
  int profile() const { return profile_; }
  // The command queue is flushed whenever about this many GFLOP of work
  // have been queued, 0 to only flush at the end of an evaluation.
  double flush_work() const { return flush_work_; }
  // The number of flushes an evaluation gets at least, 0 for none.
  int flushes() const { return flushes_; }
  // Whether to use the kernel variants that are written for GPUs.
  bool gpu_kernels() const { return gpu_kernels_; }
  // Whether attention of heads with @depth channels can share the keys and
  // the values of a head between the 64 work items of a group through local
  // memory (the attention_group kernel), and how much of it that takes.
  bool AttentionGroup(int depth) const;
  static size_t AttentionLocalBytes(int depth);
  // Whether to merge the output transform of a convolution, what follows it
  // and the input transform of the next convolution into one kernel launch
  // (conv_tail). A GPU spends about as long on starting a small kernel as on
  // running it.
  bool fuse() const { return fuse_; }
  // Vectors of channels per work group of conv_tail.
  size_t tail_vectors() const { return tail_vectors_; }
  // Whether only one evaluation at a time may use the device; the others
  // then wait for device_mutex().
  bool serialize() const { return serialize_; }
  std::mutex& device_mutex() const { return device_mutex_; }
  // Whether the gemm kernel of @config is compiled for work groups of
  // exactly the size of the tile's groups, and the work sizes of a launch
  // of it for a problem of @global items.
  bool GemmFixedGroup(const GemmConfig& config) const;
  // The width of the tiles that the weights are packed for when the tile
  // of the kernel is @config.
  int GemmPackWidth(const GemmConfig& config) const;
  // Whether the kernel of @config can read weights that are packed for
  // tiles of @pack_width outputs.
  bool GemmFitsPacking(const GemmConfig& config, int pack_width) const;
  void GemmWorkSizes(const GemmConfig& config, size_t* global,
                     size_t* local) const;
  // Largest power of two work group size up to @wanted that the device
  // supports in the first dimension.
  size_t GroupSize(size_t wanted) const;

  // Creates a device buffer, optionally initialized from host memory.
  ClMem CreateBuffer(size_t bytes, const void* host_data = nullptr) const;
  // Creates a device buffer of floats.
  ClMem CreateFloatBuffer(const std::vector<float>& data) const;
  // Creates a device buffer with weights for the gemm kernel (already packed
  // with PackGemmWeights()), in half precision if so configured.
  ClMem CreateGemmWeightsBuffer(const std::vector<float>& data) const;

  // Clamps the @local work group size to what the device supports and rounds
  // the @global work size up to a multiple of it (the kernels ignore the
  // excess work items). This is done by hand as non-uniform work groups are
  // an optional feature.
  void FitWorkSizes(int dims, size_t* global, size_t* local) const;

 private:
  void SelectDevice(int gpu_id);
  ClProgram BuildProgram(const std::string& source, const std::string& options,
                         bool throw_on_error = true) const;
  std::string GemmBuildOptions(const GemmConfig& config,
                               int pack_width = 0) const;
  // Returns the fastest tile, sets @small to the fastest one that doesn't
  // go through local memory and @batch_configs to the tiles for small
  // batches, see gemm_variant().
  GemmConfig TuneGemm(int width, bool conv, bool verbose, GemmConfig* small,
                      GemmBatchConfigs* batch_configs,
                      GemmBatchCandidates* batch_candidates) const;
  // Sets up the kernels of gemm_variant() for batch_configs_.
  void BuildVariants();
  bool LoadTuning(const std::string& file, const std::string& key,
                  GemmConfig* config, GemmConfig* small,
                  GemmBatchConfigs* batch_configs);
  void SaveTuning(const std::string& file, const std::string& key,
                  const GemmConfig& config, const GemmConfig& small,
                  const GemmBatchConfigs& batch_configs) const;

  const bool fp16_;
  int profile_ = 0;
  double flush_work_ = 0.0;
  int flushes_ = 0;
  bool gpu_kernels_ = false;
  bool fuse_ = false;
  size_t tail_vectors_ = 1;
  bool serialize_ = false;
  mutable std::mutex device_mutex_;
  cl_platform_id platform_ = nullptr;
  cl_device_id device_ = nullptr;
  bool is_cpu_ = false;
  std::string device_name_;
  std::string device_vendor_;
  std::string driver_version_;
  size_t max_alloc_size_ = 0;
  size_t max_work_group_size_ = 1;
  size_t local_mem_size_ = 0;
  size_t max_work_item_sizes_[3] = {1, 1, 1};
  int compute_units_ = 1;
  int native_vector_width_ = 1;
  bool has_fma_ = false;
  int vector_width_ = 4;
  GemmConfig gemm_config_;
  GemmConfig gemm_small_config_;
  std::array<int, kGemmBatchSteps> gemm_batch_variant_ = {};
  std::vector<GemmConfig> gemm_variant_configs_;
  std::vector<cl_program> gemm_variant_programs_;
  // The tile of every batch step, the tiles to choose them from and every
  // tile that has been compiled for a batch step.
  GemmBatchConfigs batch_configs_;
  GemmBatchCandidates batch_candidates_;
  std::vector<std::pair<GemmConfig, ClProgram>> batch_programs_;
  std::string tuner_file_;
  std::string tuner_key_;
  // How a tile is launched, see GemmConfig::mode.
  static int GemmMode(const GemmConfig& config) {
    return config.kb == 0 ? 0 : config.mode;
  }
  ClContext context_;
  ClProgram gemm_program_;
  ClProgram gemm_small_program_;
  ClProgram layers_program_;
  ClProgram scalar_program_;
  std::array<int, kGemmBatchSteps> tail_scalar_steps_ = {};
  bool select_tail_scalar_ = false;
};

}  // namespace opencl_backend
}  // namespace lczero
