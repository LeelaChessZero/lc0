/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018 The LCZero Authors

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

#pragma once

#include <cassert>
#include <memory>
#include <vector>

#include "cuda_common.h"
#include "neural/network.h"
#include "utils/bit.h"

namespace lczero {
namespace NS_BACKEND {

inline void ToType(float& dst, float src) { dst = src; }
inline void ToType(half& dst, float src) {
  auto temp = FP32toFP16(src);
  dst = bit_cast<half>(temp);
}

inline float FromType(float src) { return src; }
inline float FromType(half src) {
  uint16_t temp = bit_cast<uint16_t>(src);
  return FP16toFP32(temp);
}

#if LC0_CUDA_BF16_SUPPORTED
inline void ToType(__nv_bfloat16& dst, float src) {
  dst = __float2bfloat16(src);
}

inline float FromType(__nv_bfloat16 src) {
  return __bfloat162float(src);
}
#endif

template <typename DataType>
struct CudaGraphCapture;

template <typename DataType>
struct CudaGraphExec {
  ~CudaGraphExec() {
    if (graph_exec_ != nullptr) {
      ReportCUDAErrors(cudaGraphExecDestroy(graph_exec_));
    }
  }

  CudaGraphExec& operator=(const CudaGraphCapture<DataType>&);
  explicit operator bool() const { return graph_exec_ != nullptr; }

  void Launch(cudaStream_t stream) {
    ReportCUDAErrors(cudaGraphLaunch(graph_exec_, stream));
  }
  cudaGraphExec_t graph_exec_ = nullptr;
};

template <typename DataType>
struct InputsOutputs {
  InputsOutputs(unsigned maxBatchSize, bool wdl, bool wdl_err, bool moves_left,
                size_t tensor_mem_size = 0, size_t scratch_size = 0,
                [[maybe_unused]] bool cublasDisableTensorCores = false,
                int extra_policy_heads = 0) {
    ReportCUDAErrors(cudaHostAlloc(
        &input_masks_mem_, maxBatchSize * kInputPlanes * sizeof(uint64_t),
        cudaHostAllocMapped));
    ReportCUDAErrors(cudaMalloc(
        &input_masks_mem_gpu_, maxBatchSize * kInputPlanes * sizeof(uint64_t)));

    ReportCUDAErrors(
        cudaHostAlloc(&input_val_mem_,
                      maxBatchSize * kInputPlanes * sizeof(input_val_mem_[0]),
                      cudaHostAllocMapped));
    ReportCUDAErrors(cudaMalloc(
        &input_val_mem_gpu_,
        maxBatchSize * kInputPlanes * sizeof(input_val_mem_gpu_[0])));

    ReportCUDAErrors(cudaHostAlloc(
        &op_policy_mem_,
        maxBatchSize * kNumOutputPolicy * sizeof(op_policy_mem_[0]), 0));

    // Seperate device memory copy for policy output.
    // It's faster to write to device memory and then copy to host memory
    // than having the kernel write directly to it.
    ReportCUDAErrors(cudaMalloc(
        &op_policy_mem_gpu_,
        maxBatchSize * kNumOutputPolicy * sizeof(op_policy_mem_[0])));

    // Output of the extra policy heads. Device only: the blend folds them into
    // the policy output before it is copied out, so their logits never leave
    // the card.
    op_policy_extra_mem_gpu_.assign(extra_policy_heads, nullptr);
    extra_head_offset_pointers_.assign(extra_policy_heads, nullptr);
    for (auto& mem : op_policy_extra_mem_gpu_) {
      ReportCUDAErrors(cudaMalloc(
          &mem, maxBatchSize * kNumOutputPolicy * sizeof(op_policy_mem_[0])));
    }

    ReportCUDAErrors(cudaHostAlloc(
        &op_value_mem_, maxBatchSize * (wdl ? 3 : 1) * sizeof(op_value_mem_[0]),
        cudaHostAllocMapped));
    ReportCUDAErrors(cudaMalloc(
        &op_value_mem_gpu_,
        maxBatchSize * (wdl ? 3 : 1) * sizeof(op_value_mem_gpu_[0])));
    if (wdl && sizeof(DataType) != sizeof(float)) {
      wdl_cpu_softmax_ = std::make_unique<float[]>(maxBatchSize * 2);
    }
    ReportCUDAErrors(
        cudaEventCreateWithFlags(&upload_done_event_, cudaEventDisableTiming));
    ReportCUDAErrors(
        cudaEventCreateWithFlags(&policy_done_event_, cudaEventDisableTiming));
    ReportCUDAErrors(
        cudaEventCreateWithFlags(&value_done_event_, cudaEventDisableTiming));
    ReportCUDAErrors(cudaEventCreateWithFlags(&wdl_download_done_event_,
                                              cudaEventDisableTiming));
    ReportCUDAErrors(cudaEventCreateWithFlags(&download_done_event_,
                                              cudaEventDisableTiming));

    if (wdl_err) {
      ReportCUDAErrors(cudaHostAlloc(
          &op_value_err_mem_, maxBatchSize * sizeof(op_value_err_mem_[0]),
          cudaHostAllocMapped));
      ReportCUDAErrors(
          cudaMalloc(&op_value_err_mem_gpu_,
                     maxBatchSize * sizeof(op_value_err_mem_gpu_[0])));
      ReportCUDAErrors(cudaEventCreateWithFlags(&value_err_done_event_,
                                                cudaEventDisableTiming));
    }
    if (moves_left) {
      ReportCUDAErrors(cudaHostAlloc(
          &op_moves_left_mem_, maxBatchSize * sizeof(op_moves_left_mem_[0]),
          cudaHostAllocMapped));
      ReportCUDAErrors(
          cudaMalloc(&op_moves_left_mem_gpu_,
                     maxBatchSize * sizeof(op_moves_left_mem_gpu_[0])));
      ReportCUDAErrors(cudaEventCreateWithFlags(&moves_left_done_event_,
                                                cudaEventDisableTiming));
    }

    ReportCUDAErrors(
        cudaStreamCreateWithFlags(&exec_stream_, cudaStreamNonBlocking));
    ReportCUDAErrors(
        cudaEventCreateWithFlags(&join_capture_event_, cudaEventDisableTiming));
    cuda_graphs_ = std::make_unique<CudaGraphExec<DataType>[]>(maxBatchSize);

    // memory for network execution managed inside this structure
    if (tensor_mem_size) {
      multi_stream_ = true;
      ReportCUDAErrors(
          cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
      ReportCUDAErrors(
          cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking));
      ReportCUDAErrors(
          cudaStreamCreateWithFlags(&download_stream_, cudaStreamNonBlocking));
      ReportCUDAErrors(cudaMalloc(&scratch_mem_, scratch_size));
      for (auto& mem : tensor_mem_) {
        ReportCUDAErrors(cudaMalloc(&mem, tensor_mem_size));
        ReportCUDAErrors(
            cudaMemsetAsync(mem, 0, tensor_mem_size, compute_stream_));
      }
      ReportCUBLASErrors(cublasCreate(&cublas_));
#if !defined(USE_HIP)
      // See CudaNetwork constructor in network_cuda.cc.
      if (cublasDisableTensorCores)
        ReportCUBLASErrors(cublasSetMathMode(cublas_, CUBLAS_PEDANTIC_MATH));
#if CUDART_VERSION < 11010
      else
        ReportCUBLASErrors(cublasSetMathMode(cublas_, CUBLAS_TENSOR_OP_MATH));
#endif
#endif
      ReportCUBLASErrors(cublasSetStream(cublas_, compute_stream_));
    } else {
      multi_stream_ = false;
    }
  }
  ~InputsOutputs() {
    ReportCUDAErrors(cudaFreeHost(input_masks_mem_));
    ReportCUDAErrors(cudaFree(input_masks_mem_gpu_));
    ReportCUDAErrors(cudaFreeHost(input_val_mem_));
    ReportCUDAErrors(cudaFree(input_val_mem_gpu_));
    ReportCUDAErrors(cudaFreeHost(op_policy_mem_));
    ReportCUDAErrors(cudaFree(op_policy_mem_gpu_));
    for (auto mem : op_policy_extra_mem_gpu_) {
      if (mem) ReportCUDAErrors(cudaFree(mem));
    }
    ReportCUDAErrors(cudaFreeHost(op_value_mem_));
    ReportCUDAErrors(cudaFree(op_value_mem_gpu_));
    ReportCUDAErrors(cudaEventDestroy(upload_done_event_));
    ReportCUDAErrors(cudaEventDestroy(policy_done_event_));
    ReportCUDAErrors(cudaEventDestroy(value_done_event_));
    ReportCUDAErrors(cudaEventDestroy(wdl_download_done_event_));
    ReportCUDAErrors(cudaEventDestroy(download_done_event_));
    if (op_value_err_mem_) {
      ReportCUDAErrors(cudaFreeHost(op_value_err_mem_));
      ReportCUDAErrors(cudaFree(op_value_err_mem_gpu_));
      ReportCUDAErrors(cudaEventDestroy(value_err_done_event_));
    }
    if (op_moves_left_mem_ != nullptr) {
      ReportCUDAErrors(cudaFreeHost(op_moves_left_mem_));
      ReportCUDAErrors(cudaFree(op_moves_left_mem_gpu_));
      ReportCUDAErrors(cudaEventDestroy(moves_left_done_event_));
    }
    ReportCUDAErrors(cudaEventDestroy(join_capture_event_));
    ReportCUDAErrors(cudaStreamDestroy(exec_stream_));

    if (multi_stream_) {
      for (auto mem : tensor_mem_) {
        if (mem) ReportCUDAErrors(cudaFree(mem));
      }
      if (scratch_mem_) ReportCUDAErrors(cudaFree(scratch_mem_));
      if (offset_pointers_) ReportCUDAErrors(cudaFree(offset_pointers_));
      if (head_offset_pointers_) {
        ReportCUDAErrors(cudaFree(head_offset_pointers_));
      }
      for (auto ptrs : extra_head_offset_pointers_) {
        if (ptrs) ReportCUDAErrors(cudaFree(ptrs));
      }
      ReportCUDAErrors(cudaStreamDestroy(compute_stream_));
      ReportCUDAErrors(cudaStreamDestroy(upload_stream_));
      ReportCUDAErrors(cudaStreamDestroy(download_stream_));
      ReportCUBLASErrors(cublasDestroy(cublas_));
    }
  }
  uint64_t* input_masks_mem_;
  DataType* input_val_mem_;
  DataType* op_policy_mem_;
  DataType* op_value_mem_;
  DataType* op_value_err_mem_ = nullptr;
  DataType* op_moves_left_mem_ = nullptr;

  // Copies in VRAM.
  uint64_t* input_masks_mem_gpu_;
  DataType* input_val_mem_gpu_;
  DataType* op_policy_mem_gpu_;
  DataType* op_value_mem_gpu_;
  DataType* op_moves_left_mem_gpu_ = nullptr;
  DataType* op_value_err_mem_gpu_ = nullptr;
  // One per extra policy head of the blend, in the network's blend order.
  std::vector<DataType*> op_policy_extra_mem_gpu_;

  std::unique_ptr<float[]> wdl_cpu_softmax_;

  // memory needed to run the network owned by InputsOutputs when multi_stream
  // is enabled
  bool multi_stream_;
  void* tensor_mem_[3];
  void* scratch_mem_;
  void** offset_pointers_ = nullptr;
  void** head_offset_pointers_ = nullptr;
  // The extra heads keep their own, because their policy encoder blocks may
  // differ in shape from the selected head's.
  std::vector<void**> extra_head_offset_pointers_;

  // cuda stream used to run the network
  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t upload_stream_ = nullptr;
  cudaStream_t download_stream_ = nullptr;

  // cuda events to synchronize between streams
  cudaEvent_t upload_done_event_ = nullptr;
  cudaEvent_t policy_done_event_ = nullptr;
  cudaEvent_t value_done_event_ = nullptr;
  cudaEvent_t value_err_done_event_ = nullptr;
  cudaEvent_t moves_left_done_event_ = nullptr;
  cudaEvent_t wdl_download_done_event_ = nullptr;
  cudaEvent_t download_done_event_ = nullptr;

  // cuda graph support
  cudaStream_t exec_stream_ = nullptr;
  std::unique_ptr<CudaGraphExec<DataType>[]> cuda_graphs_;
  cudaEvent_t join_capture_event_ = nullptr;

  // cublas handle used to run the network
  cublasHandle_t cublas_ = nullptr;
};

template <typename DataType>
struct CudaGraphCapture {
  static constexpr int kMinimumFreeMemory = 100 * 1024 * 1024;

  CudaGraphCapture(InputsOutputs<DataType>& io, cudaStream_t upload_stream,
                   cudaStream_t download_stream)
      : io_(io),
        upload_stream_(upload_stream),
        download_stream_(download_stream) {
    ReportCUDAErrors(cudaStreamBeginCapture(upload_stream_,
                                            cudaStreamCaptureModeThreadLocal));
  }

  ~CudaGraphCapture() {
    if (graph_ != nullptr) {
      ReportCUDAErrors(cudaGraphDestroy(graph_));
    }
  }

  static bool EnsureEnoughFreeMemory() {
    size_t free_mem = 0;
    size_t total_mem = 0;
    ReportCUDAErrors(cudaMemGetInfo(&free_mem, &total_mem));
    return free_mem > kMinimumFreeMemory;
  }

  void EndCapture() {
    ReportCUDAErrors(
        cudaEventRecord(io_.join_capture_event_, download_stream_));
    ReportCUDAErrors(
        cudaStreamWaitEvent(upload_stream_, io_.join_capture_event_, 0));
    ReportCUDAErrors(cudaStreamEndCapture(upload_stream_, &graph_));
  }

  InputsOutputs<DataType>& io_;
  cudaStream_t upload_stream_;
  cudaStream_t download_stream_;

  cudaGraph_t graph_ = nullptr;
};

template <typename DataType>
inline CudaGraphExec<DataType>& CudaGraphExec<DataType>::operator=(
    const CudaGraphCapture<DataType>& graph) {
  assert(graph_exec_ == nullptr);
  if (graph.graph_ == nullptr) {
    throw Exception("Trying to instantiate an nullptr " BACKEND_NAME " graph");
  }
  ReportCUDAErrors(
      cudaGraphInstantiate(&graph_exec_, graph.graph_, nullptr, nullptr, 0));
#if CUDART_VERSION >= 11010
  ReportCUDAErrors(cudaGraphUpload(graph_exec_, graph.io_.exec_stream_));
#endif
  return *this;
}

}  // namespace cudnn_backend
}  // namespace lczero
