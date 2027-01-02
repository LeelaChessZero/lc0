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

// Only the OpenCL 1.2 C API is used, so that the backend works with every
// conformant driver and does not depend on the C++ bindings.
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#if defined(__APPLE__) || defined(__MACOSX)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <string>
#include <utility>

namespace lczero {
namespace opencl_backend {

// Returns the symbolic name of an OpenCL error code.
const char* ClErrorString(cl_int error);

// Throws lczero::Exception if @error is not CL_SUCCESS.
void ClCheck(cl_int error, const char* what);

inline cl_int ClRelease(cl_mem x) { return clReleaseMemObject(x); }
inline cl_int ClRelease(cl_kernel x) { return clReleaseKernel(x); }
inline cl_int ClRelease(cl_program x) { return clReleaseProgram(x); }
inline cl_int ClRelease(cl_command_queue x) { return clReleaseCommandQueue(x); }
inline cl_int ClRelease(cl_context x) { return clReleaseContext(x); }

// Minimal move-only owner of an OpenCL object handle.
template <typename T>
class ClHandle {
 public:
  ClHandle() = default;
  explicit ClHandle(T handle) : handle_(handle) {}
  ClHandle(ClHandle&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  ClHandle& operator=(ClHandle&& other) noexcept {
    if (this != &other) {
      Reset();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }
  ClHandle(const ClHandle&) = delete;
  ClHandle& operator=(const ClHandle&) = delete;
  ~ClHandle() { Reset(); }

  void Reset() {
    if (handle_) ClRelease(handle_);
    handle_ = nullptr;
  }
  T get() const { return handle_; }
  explicit operator bool() const { return handle_ != nullptr; }

 private:
  T handle_ = nullptr;
};

using ClMem = ClHandle<cl_mem>;
using ClKernel = ClHandle<cl_kernel>;
using ClProgram = ClHandle<cl_program>;
using ClQueue = ClHandle<cl_command_queue>;
using ClContext = ClHandle<cl_context>;

}  // namespace opencl_backend
}  // namespace lczero
