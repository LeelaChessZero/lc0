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

#include "cuda_runtime.h"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "utils/exception.h"

namespace lczero {
namespace lc0ex {
namespace {

[[noreturn]] void ThrowCuda(CUresult status, const char* expression,
                            const char* file, int line) {
  const char* name = nullptr;
  const char* description = nullptr;
  cuGetErrorName(status, &name);
  cuGetErrorString(status, &description);

  std::string message = expression;
  message += " failed at ";
  message += file;
  message += ":";
  message += std::to_string(line);
  message += ": ";
  message += name ? name : "unknown CUDA error";
  if (description) {
    message += " (";
    message += description;
    message += ")";
  }
  throw Exception(message);
}

#define LC0EX_CUDA_CHECK(expression)                            \
  do {                                                          \
    const CUresult lc0ex_status = (expression);                 \
    if (lc0ex_status != CUDA_SUCCESS)                           \
      ThrowCuda(lc0ex_status, #expression, __FILE__, __LINE__); \
  } while (false)

void IgnoreCuda(CUresult status) { (void)status; }

std::size_t ElementSize(pblczero::Buffer::DataType type) {
  switch (type) {
    case pblczero::Buffer::DATA_TYPE_F32:
      return sizeof(float);
    case pblczero::Buffer::DATA_TYPE_U8:
      return sizeof(std::uint8_t);
    case pblczero::Buffer::DATA_TYPE_F16:
      return sizeof(std::uint16_t);
    case pblczero::Buffer::DATA_TYPE_U64:
      return sizeof(std::uint64_t);
    case pblczero::Buffer::DATA_TYPE_BF16:
      return sizeof(std::uint16_t);
    case pblczero::Buffer::DATA_TYPE_UNKNOWN:
      break;
  }
  throw Exception("Unsupported or unknown buffer data type.");
}

std::uint64_t BufferSize(const pblczero::Buffer& buffer) {
  std::uint64_t elements = 1;
  for (const auto dimension : buffer.shape()) {
    elements *= dimension;
  }
  return elements * ElementSize(buffer.data_type());
}

BufferInfo MakeBufferInfo(const pblczero::Buffer& buffer) {
  return {std::string(buffer.name()),
          buffer.data_type(),
          std::vector<std::uint64_t>(buffer.shape().begin(),
                                     buffer.shape().end()),
          BufferSize(buffer)};
}

std::array<unsigned int, 3> LaunchDimensions(
    const std::vector<std::uint32_t>& dimensions) {
  std::array<unsigned int, 3> result = {1, 1, 1};
  for (std::size_t i = 0; i < dimensions.size(); ++i) {
    result[i] = dimensions[i];
  }
  return result;
}

std::pair<CUdeviceptr, CUdeviceptr> AllocateDeviceMemory(
    std::uint64_t size_bytes, std::uint64_t alignment_bytes) {
  const auto allocation_size = size_bytes + alignment_bytes - 1;

  CUdeviceptr base = 0;
  LC0EX_CUDA_CHECK(
      cuMemAlloc(&base, static_cast<std::size_t>(allocation_size)));

  const auto base_address = static_cast<std::uint64_t>(base);
  const auto aligned_address =
      (base_address + alignment_bytes - 1) & ~(alignment_bytes - 1);
  return {base, static_cast<CUdeviceptr>(aligned_address)};
}

struct CudaAllocation {
  std::uint64_t size_bytes = 0;
  std::uint64_t alignment_bytes = 0;
  CUdeviceptr base = 0;
  CUdeviceptr address = 0;
};

struct CudaBufferPlan {
  std::uint64_t offset_bytes = 0;
};

struct CudaKernel {
  CUfunction function = nullptr;
  std::vector<pblczero::ParameterType> parameters;
};

struct CudaArgument {
  bool is_parameter = false;
  bool is_symbol = false;
  std::size_t index = 0;
  pblczero::Node::Argument::AllocationLocation::AllocationKind kind =
      pblczero::Node::Argument::AllocationLocation::ALLOCATION_UNKNOWN;
  std::uint64_t offset = 0;
  CUdeviceptr symbol = 0;
};

struct CudaNode {
  CUfunction function = nullptr;
  std::array<unsigned int, 3> grid = {1, 1, 1};
  std::array<unsigned int, 3> block = {1, 1, 1};
  unsigned int dynamic_shared_memory_bytes = 0;
  std::vector<CudaArgument> arguments;
};

class CudaExecutable;
class CudaExecution;

class CudaProgram final : public Program {
 public:
  const ProgramInfo& GetInfo() const override { return info; }

  std::span<const BufferInfo> GetBuffers() const override {
    return {buffer_infos.data(), buffer_infos.size()};
  }

  const BufferInfo& FindBuffer(std::string_view name) const override {
    return buffer_infos[buffer_indices.find(std::string(name))->second];
  }

  std::span<const ParameterInfo> GetParameters() const override {
    return {parameters.data(), parameters.size()};
  }

  ProgramInfo info;
  std::vector<ParameterInfo> parameters;
  std::unordered_map<std::string, std::size_t> parameter_indices;
  CudaAllocation execution_allocation;
  std::vector<BufferInfo> buffer_infos;
  std::vector<CudaBufferPlan> buffer_plans;
  std::unordered_map<std::string, std::size_t> buffer_indices;
  std::vector<CudaNode> nodes;
};

class CudaBuffer final : public Buffer {
 public:
  CudaBuffer(CudaExecutable* executable, const BufferInfo* info,
             CUdeviceptr address)
      : executable(executable),
        info(info),
        address(address) {}

  const BufferInfo& GetInfo() const override { return *info; }
  void CopyFromHost(std::span<const std::byte> source) override;
  void CopyToHost(std::span<std::byte> destination) const override;

  CudaExecutable* executable;
  const BufferInfo* info;
  CUdeviceptr address;
};

class CudaParameter final : public Parameter {
 public:
  CudaParameter(CudaExecution* execution, std::size_t slot,
                pblczero::ParameterType type)
      : execution(execution), slot(slot), type(type) {}

  const ParameterInfo& GetInfo() const override;
  bool IsSet() const override { return is_set; }
  void Set(std::uint32_t value) override;
  void Set(const Buffer& buffer) override;
  void Reset() override;

  void* ArgumentAddress() {
    switch (type) {
      case pblczero::ParameterType_PARAMETER_TYPE_U32:
        return &u32;
      case pblczero::ParameterType_PARAMETER_TYPE_POINTER:
        return &pointer;
      case pblczero::ParameterType_PARAMETER_TYPE_UNKNOWN:
        break;
    }
    throw Exception("Unknown parameter type.");
  }

  CudaExecution* execution;
  std::size_t slot;
  pblczero::ParameterType type;
  bool is_set = false;
  std::uint32_t u32 = 0;
  CUdeviceptr pointer = 0;
};

class CudaExecutable final : public Executable {
 public:
  explicit CudaExecutable(CUdevice device) : device(device) {}
  ~CudaExecutable() override;

  const TargetInfo& GetTarget() const override { return target; }
  std::string_view GetMetadata() const override { return metadata; }
  std::span<const BufferInfo> GetBuffers() const override {
    return {buffer_infos.data(), buffer_infos.size()};
  }
  std::span<const ParameterInfo> GetParameters() const override {
    return {parameters.data(), parameters.size()};
  }
  std::span<const ProgramInfo> GetPrograms() const override {
    return {program_infos.data(), program_infos.size()};
  }

  const BufferInfo& FindBuffer(std::string_view name) const override {
    return buffer_infos[buffer_indices.find(std::string(name))->second];
  }

  const ParameterInfo& FindParameter(std::string_view name) const override {
    return parameters[parameter_indices.find(std::string(name))->second];
  }

  const Program& FindProgram(std::string_view name) const override {
    return programs[program_indices.find(std::string(name))->second];
  }

  Buffer& GetBuffer(const BufferInfo& info) override;

  std::unique_ptr<Execution> CreateExecution(const Program& program) override;

  void Initialize() {
    LC0EX_CUDA_CHECK(cuDevicePrimaryCtxRetain(&context, device));
    context_retained = true;
    LC0EX_CUDA_CHECK(cuCtxSetCurrent(context));
  }

  void SetCurrent() const { LC0EX_CUDA_CHECK(cuCtxSetCurrent(context)); }

  CUdevice device = 0;
  CUcontext context = nullptr;
  bool context_retained = false;

  TargetInfo target;
  std::string metadata;

  std::vector<CUmodule> modules;

  CudaAllocation persistent_allocation;

  std::vector<ParameterInfo> parameters;
  std::unordered_map<std::string, std::size_t> parameter_indices;

  std::vector<BufferInfo> buffer_infos;
  std::vector<CudaBufferPlan> buffer_plans;
  std::vector<std::unique_ptr<CudaBuffer>> persistent_buffers;
  std::unordered_map<std::string, std::size_t> buffer_indices;

  std::vector<CudaKernel> kernels;

  std::vector<CudaProgram> programs;
  std::vector<ProgramInfo> program_infos;
  std::unordered_map<std::string, std::size_t> program_indices;
};

class CudaExecution final : public Execution {
 public:
  CudaExecution(CudaExecutable* executable, const CudaProgram* program)
      : executable(executable), program(program) {}
  ~CudaExecution() override;

  Buffer& GetBuffer(const BufferInfo& info) override {
    return *buffers[program->buffer_indices.find(info.name)->second];
  }

  Parameter& GetParameter(std::string_view name) override {
    return parameters[
        program->parameter_indices.find(std::string(name))->second];
  }

  void ResetParameters() override {
    for (auto& parameter : parameters) parameter.Reset();
  }

  void Initialize() {
    executable->SetCurrent();
    LC0EX_CUDA_CHECK(cuStreamCreate(&stream, CU_STREAM_DEFAULT));

    if (program->execution_allocation.size_bytes != 0) {
      const auto memory =
          AllocateDeviceMemory(program->execution_allocation.size_bytes,
                               program->execution_allocation.alignment_bytes);
      execution_base = memory.first;
      execution_address = memory.second;
    }

    buffers.resize(program->buffer_plans.size());
    for (std::size_t i = 0; i < program->buffer_plans.size(); ++i) {
      const auto& plan = program->buffer_plans[i];
      auto address = execution_address;
      address += plan.offset_bytes;
      buffers[i] = std::make_unique<CudaBuffer>(
          executable, &program->buffer_infos[i], address);
    }

    parameters.reserve(program->parameters.size());
    for (std::size_t i = 0; i < program->parameters.size(); ++i) {
      parameters.emplace_back(this, i, program->parameters[i].type);
    }

    launch_arguments.resize(program->nodes.size());
    allocation_argument_values.resize(program->nodes.size());
    for (std::size_t node_index = 0; node_index < program->nodes.size();
         ++node_index) {
      const auto& node = program->nodes[node_index];
      auto& arguments = launch_arguments[node_index];
      auto& allocation_values = allocation_argument_values[node_index];
      arguments.resize(node.arguments.size());
      allocation_values.resize(node.arguments.size());
      for (std::size_t argument_index = 0;
           argument_index < node.arguments.size(); ++argument_index) {
        const auto& argument = node.arguments[argument_index];
        if (argument.is_parameter) {
          arguments[argument_index] =
              parameters[argument.index].ArgumentAddress();
        } else {
          auto& value = allocation_values[argument_index];
          if (argument.is_symbol) {
            value = argument.symbol;
          } else {
            value = argument.kind ==
                            pblczero::Node::Argument::AllocationLocation::
                                ALLOCATION_PERSISTENT
                        ? executable->persistent_allocation.address
                        : execution_address;
            value += argument.offset;
          }
          arguments[argument_index] = &value;
        }
      }
    }
  }

  void Run() override {
    executable->SetCurrent();
    in_flight = true;
    for (std::size_t i = 0; i < program->nodes.size(); ++i) {
      const auto& node = program->nodes[i];
      LC0EX_CUDA_CHECK(cuLaunchKernel(node.function, node.grid[0], node.grid[1],
                                      node.grid[2], node.block[0],
                                      node.block[1], node.block[2],
                                      node.dynamic_shared_memory_bytes, stream,
                                      launch_arguments[i].data(), nullptr));
    }
  }

  void Synchronize() override {
    if (!in_flight) return;
    executable->SetCurrent();
    LC0EX_CUDA_CHECK(cuStreamSynchronize(stream));
    in_flight = false;
  }

  CudaExecutable* executable;
  const CudaProgram* program;
  CUstream stream = nullptr;
  bool in_flight = false;
  CUdeviceptr execution_base = 0;
  CUdeviceptr execution_address = 0;
  std::vector<std::unique_ptr<CudaBuffer>> buffers;
  std::vector<CudaParameter> parameters;
  std::vector<std::vector<void*>> launch_arguments;
  std::vector<std::vector<CUdeviceptr>> allocation_argument_values;
};

const ParameterInfo& CudaParameter::GetInfo() const {
  return execution->program->parameters[slot];
}

void CudaParameter::Set(std::uint32_t value) {
  u32 = value;
  is_set = true;
}

void CudaParameter::Set(const Buffer& buffer) {
  pointer = static_cast<const CudaBuffer&>(buffer).address;
  is_set = true;
}

void CudaParameter::Reset() {
  is_set = false;
  u32 = 0;
  pointer = 0;
}

void CudaBuffer::CopyFromHost(std::span<const std::byte> source) {
  executable->SetCurrent();
  LC0EX_CUDA_CHECK(cuMemcpyHtoD(address, source.data(), source.size()));
}

void CudaBuffer::CopyToHost(std::span<std::byte> destination) const {
  executable->SetCurrent();
  LC0EX_CUDA_CHECK(
      cuMemcpyDtoH(destination.data(), address, destination.size()));
}

CudaExecutable::~CudaExecutable() {
  if (!context_retained) return;
  if (cuCtxSetCurrent(context) == CUDA_SUCCESS) {
    if (persistent_allocation.base) {
      IgnoreCuda(cuMemFree(persistent_allocation.base));
    }
    for (auto& module : modules) {
      if (module) IgnoreCuda(cuModuleUnload(module));
    }
  }
  IgnoreCuda(cuDevicePrimaryCtxRelease(device));
}

CudaExecution::~CudaExecution() {
  if (!executable || !executable->context_retained) return;
  if (cuCtxSetCurrent(executable->context) == CUDA_SUCCESS) {
    if (stream) IgnoreCuda(cuStreamSynchronize(stream));
    if (execution_base) IgnoreCuda(cuMemFree(execution_base));
    if (stream) IgnoreCuda(cuStreamDestroy(stream));
  }
}

Buffer& CudaExecutable::GetBuffer(const BufferInfo& info) {
  return *persistent_buffers[buffer_indices.find(info.name)->second];
}

std::unique_ptr<Execution> CudaExecutable::CreateExecution(
    const Program& program) {
  const auto* cuda_program = static_cast<const CudaProgram*>(&program);
  auto execution = std::make_unique<CudaExecution>(this, cuda_program);
  execution->Initialize();
  return execution;
}

void BuildModules(CudaExecutable& executable,
                  const pblczero::NeuralExecutable& source) {
  executable.modules.reserve(source.binaries_size());
  for (const auto& binary : source.binaries()) {
    CUmodule module = nullptr;
    LC0EX_CUDA_CHECK(cuModuleLoadData(&module, binary.data().data()));
    executable.modules.push_back(module);
  }
}

void BuildAllocation(CudaAllocation& destination,
                     const pblczero::Allocation& source) {
  destination.size_bytes = source.size_bytes();
  destination.alignment_bytes = source.alignment_bytes();
}

void BuildPersistentAllocation(CudaExecutable& executable,
                               const pblczero::NeuralExecutable& source) {
  if (source.has_persistent_allocation()) {
    BuildAllocation(executable.persistent_allocation,
                    source.persistent_allocation());
    const auto memory =
        AllocateDeviceMemory(executable.persistent_allocation.size_bytes,
                             executable.persistent_allocation.alignment_bytes);
    executable.persistent_allocation.base = memory.first;
    executable.persistent_allocation.address = memory.second;
  }
}

void BuildParameters(CudaExecutable& executable,
                     const pblczero::NeuralExecutable& source) {
  executable.parameters.reserve(source.parameters_size());
  executable.parameter_indices.reserve(source.parameters_size());
  for (const auto& parameter : source.parameters()) {
    const auto name = std::string(parameter.name());
    executable.parameters.push_back({name, parameter.type()});
    executable.parameter_indices.emplace(executable.parameters.back().name,
                                         executable.parameters.size() - 1);
  }
}

void BuildPersistentBuffers(CudaExecutable& executable,
                            const pblczero::NeuralExecutable& source) {
  executable.buffer_infos.reserve(source.buffers_size());
  executable.buffer_plans.reserve(source.buffers_size());
  executable.buffer_indices.reserve(source.buffers_size());
  for (const auto& buffer : source.buffers()) {
    auto info = MakeBufferInfo(buffer);
    CudaBufferPlan plan{buffer.offset()};

    executable.buffer_infos.push_back(std::move(info));
    executable.buffer_plans.push_back(std::move(plan));
    executable.buffer_indices.emplace(executable.buffer_infos.back().name,
                                      executable.buffer_infos.size() - 1);
  }

  executable.persistent_buffers.resize(executable.buffer_plans.size());
  for (std::size_t i = 0; i < executable.buffer_plans.size(); ++i) {
    const auto& plan = executable.buffer_plans[i];
    auto address = executable.persistent_allocation.address;
    address += plan.offset_bytes;
    executable.persistent_buffers[i] = std::make_unique<CudaBuffer>(
        &executable, &executable.buffer_infos[i], address);
  }
}

void BuildProgramBuffers(CudaProgram& program,
                         const pblczero::Program& source) {
  program.buffer_infos.reserve(source.buffers_size());
  program.buffer_plans.reserve(source.buffers_size());
  program.buffer_indices.reserve(source.buffers_size());
  for (const auto& buffer : source.buffers()) {
    auto info = MakeBufferInfo(buffer);

    program.buffer_infos.push_back(std::move(info));
    program.buffer_plans.push_back({buffer.offset()});
    program.buffer_indices.emplace(program.buffer_infos.back().name,
                                   program.buffer_infos.size() - 1);
  }
}

void BuildKernels(CudaExecutable& executable,
                  const pblczero::NeuralExecutable& source) {
  executable.kernels.reserve(source.kernels_size());
  for (const auto& kernel : source.kernels()) {
    CUfunction function = nullptr;
    LC0EX_CUDA_CHECK(
        cuModuleGetFunction(&function, executable.modules[kernel.binary_idx()],
                            std::string(kernel.function()).c_str()));

    CudaKernel plan;
    plan.function = function;
    plan.parameters.assign(kernel.parameters().begin(),
                           kernel.parameters().end());

    executable.kernels.push_back(std::move(plan));
  }
}

void BuildProgram(CudaExecutable& executable, const pblczero::Program& source,
                  CudaProgram* destination) {
  destination->info.name = std::string(source.name());
  destination->info.metadata = source.metadata();
  if (source.has_execution_allocation()) {
    BuildAllocation(destination->execution_allocation,
                    source.execution_allocation());
  }
  BuildProgramBuffers(*destination, source);

  std::vector<CudaNode> source_nodes;
  source_nodes.reserve(source.nodes_size());
  std::vector<std::size_t> indegree(source.nodes_size(), 0);
  std::vector<std::vector<std::size_t>> outgoing(source.nodes_size());

  for (std::size_t node_index = 0; node_index < source.nodes_size();
       ++node_index) {
    const auto& node = source.nodes(node_index);
    const auto& kernel = executable.kernels[node.kernel_idx()];

    CudaNode plan;
    plan.function = kernel.function;
    plan.grid = LaunchDimensions(node.grid());
    plan.block = LaunchDimensions(node.block());
    plan.dynamic_shared_memory_bytes = node.dynamic_shared_memory_bytes();
    plan.arguments.reserve(node.arguments_size());

    for (std::size_t argument_index = 0; argument_index < node.arguments_size();
         ++argument_index) {
      const auto& source_argument = node.arguments(argument_index);
      const bool is_parameter = source_argument.has_parameter_name();

      if (is_parameter) {
        const auto parameter_iter = executable.parameter_indices.find(
            std::string(source_argument.parameter_name()));
        const auto& global_parameter =
            executable.parameters[parameter_iter->second];

        CudaArgument argument;
        argument.is_parameter = true;
        const auto local_iter =
            destination->parameter_indices.find(global_parameter.name);
        if (local_iter == destination->parameter_indices.end()) {
          const auto local_index = destination->parameters.size();
          destination->parameters.push_back(global_parameter);
          destination->parameter_indices.emplace(
              destination->parameters.back().name, local_index);
          argument.index = local_index;
        } else {
          argument.index = local_iter->second;
        }
        plan.arguments.push_back(argument);
      } else if (source_argument.has_allocation()) {
        const auto& location = source_argument.allocation();
        plan.arguments.push_back({
            false,
            false,
            0,
            location.kind(),
            location.offset(),
            0,
        });
      } else {
        const auto& symbol = source_argument.symbol();
        CudaArgument argument;
        argument.is_symbol = true;
        std::size_t symbol_size = 0;
        const std::string symbol_name(symbol.symbol_name());
        LC0EX_CUDA_CHECK(cuModuleGetGlobal(
            &argument.symbol, &symbol_size,
            executable.modules[symbol.binary_idx()], symbol_name.c_str()));
        plan.arguments.push_back(argument);
      }
    }

    source_nodes.push_back(std::move(plan));
    for (const auto dependency : node.dependencies()) {
      ++indegree[node_index];
      outgoing[dependency].push_back(node_index);
    }
  }

  std::vector<std::size_t> ready;
  ready.reserve(source_nodes.size());
  for (std::size_t i = 0; i < indegree.size(); ++i) {
    if (indegree[i] == 0) ready.push_back(i);
  }

  destination->nodes.reserve(source_nodes.size());
  for (std::size_t ready_index = 0; ready_index < ready.size(); ++ready_index) {
    const auto node = ready[ready_index];
    destination->nodes.push_back(std::move(source_nodes[node]));
    for (const auto dependent : outgoing[node]) {
      if (--indegree[dependent] == 0) ready.push_back(dependent);
    }
  }
}

void BuildPrograms(CudaExecutable& executable,
                   const pblczero::NeuralExecutable& source) {
  executable.programs.reserve(source.programs_size());
  executable.program_infos.reserve(source.programs_size());
  executable.program_indices.reserve(source.programs_size());
  for (const auto& program : source.programs()) {
    const auto name = std::string(program.name());

    CudaProgram plan;
    BuildProgram(executable, program, &plan);
    executable.program_infos.push_back(plan.info);
    executable.programs.push_back(std::move(plan));
    executable.program_indices.emplace(name, executable.programs.size() - 1);
  }
}

class CudaRuntime final : public Runtime {
 public:
  explicit CudaRuntime(int device_ordinal) {
    LC0EX_CUDA_CHECK(cuInit(0));
    LC0EX_CUDA_CHECK(cuDeviceGet(&device, device_ordinal));
  }

  std::unique_ptr<Executable> Load(
      const pblczero::NeuralExecutable& source) override {
    auto executable = std::make_unique<CudaExecutable>(device);
    executable->Initialize();
    executable->target.vendor = pblczero::Target::VENDOR_NVIDIA;
    executable->target.architecture =
        std::string(source.target().architecture());
    executable->metadata = source.metadata();

    BuildModules(*executable, source);
    BuildPersistentAllocation(*executable, source);
    BuildParameters(*executable, source);
    BuildPersistentBuffers(*executable, source);
    BuildKernels(*executable, source);
    BuildPrograms(*executable, source);
    return executable;
  }

 private:
  CUdevice device = 0;
};

}  // namespace

std::unique_ptr<Runtime> CreateCudaRuntime(int device_ordinal) {
  return std::make_unique<CudaRuntime>(device_ordinal);
}

}  // namespace lc0ex
}  // namespace lczero
