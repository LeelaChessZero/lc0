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

#include "utils/weights_adapter.h"

#include <absl/base/optimization.h>

#include <cmath>
#include <string>

#include "utils/bf16_utils.h"
#include "utils/exception.h"
#include "utils/fp16_utils.h"

namespace lczero {

float LayerAdapter::Iterator::ExtractValue(const std::byte* ptr,
                                           const LayerAdapter* adapter) {
  switch (adapter->encoding_) {
    case pblczero::Weights::Layer::LINEAR16: {
      float theta =
          *reinterpret_cast<const uint16_t*>(ptr) / static_cast<float>(0xffff);
      return adapter->min_ * (1 - theta) + adapter->max_ * theta;
    }
    case pblczero::Weights::Layer::FLOAT16:
      return FP16toFP32(*reinterpret_cast<const uint16_t*>(ptr));
    case pblczero::Weights::Layer::BFLOAT16:
      return BF16toFP32(*reinterpret_cast<const uint16_t*>(ptr));
    case pblczero::Weights::Layer::FLOAT32: {
      return *reinterpret_cast<const float*>(ptr);
    }
    case pblczero::Weights::Layer::INT8: {
      const size_t idx = static_cast<size_t>(ptr - adapter->data_);
      const size_t row = idx / adapter->row_size_;
      return static_cast<float>(*reinterpret_cast<const int8_t*>(ptr)) *
             (*adapter->scales_)[row];
    }
    [[unlikely]] default:  // To silence a couple of warnings.
#if defined(ABSL_UNREACHABLE)
      ABSL_UNREACHABLE();
#elif defined(__GNUC__)
      __builtin_unreachable();
#else
      __assume(false);
#endif
  }
}

LayerAdapter::LayerAdapter(const pblczero::Weights::Layer& layer,
                           const char* name)
    : encoding_(layer.has_encoding() ? layer.encoding()
                                     : pblczero::Weights::Layer::LINEAR16),
      element_size_(encoding_ == pblczero::Weights::Layer::FLOAT32
                        ? sizeof(float)
                        : (encoding_ == pblczero::Weights::Layer::INT8
                               ? sizeof(int8_t)
                               : sizeof(uint16_t))),
      data_(reinterpret_cast<const std::byte*>(layer.params().data())),
      size_(layer.params().size() / element_size_),
      min_(layer.min_val()),
      max_(layer.max_val()) {
  switch (encoding_) {
    case pblczero::Weights::Layer::LINEAR16:
    case pblczero::Weights::Layer::FLOAT16:
    case pblczero::Weights::Layer::BFLOAT16:
    case pblczero::Weights::Layer::FLOAT32:
      break;
    case pblczero::Weights::Layer::INT8: {
      const std::string label = name ? std::string(name) : "INT8 layer";
      if (layer.scales().empty() || size_ == 0 ||
          size_ % layer.scales().size() != 0) {
        throw Exception("Invalid INT8 weight/scale dimensions for " + label);
      }
      for (float scale : layer.scales()) {
        if (!std::isfinite(scale) || scale <= 0.0f) {
          throw Exception("Invalid INT8 weight scale for " + label);
        }
      }
      scales_ = &layer.scales();
      row_size_ = size_ / scales_->size();
      break;
    }
    default:
      throw Exception("Unknown layer encoding " +
                      pblczero::Weights::Layer::Encoding_Name(encoding_));
  }
}

std::vector<float> LayerAdapter::as_vector() const {
  if (encoding_ == pblczero::Weights::Layer::INT8) {
    std::vector<float> result(size_);
    const auto* ptr = reinterpret_cast<const int8_t*>(data_);
    const size_t num_rows = scales_->size();
    for (size_t row = 0; row < num_rows; ++row) {
      const float scale = (*scales_)[row];
      const size_t base = row * row_size_;
      for (size_t col = 0; col < row_size_; ++col) {
        result[base + col] = static_cast<float>(ptr[base + col]) * scale;
      }
    }
    return result;
  }
  return std::vector<float>(begin(), end());
}

std::vector<int8_t> LayerAdapter::as_int8_vector() const {
  if (encoding_ != pblczero::Weights::Layer::INT8) {
    throw Exception("LayerAdapter::as_int8_vector called on non-INT8 layer");
  }
  const auto* ptr = reinterpret_cast<const int8_t*>(data_);
  return std::vector<int8_t>(ptr, ptr + size_);
}
float LayerAdapter::Iterator::operator*() const {
  return ExtractValue(data_, adapter_);
}
float LayerAdapter::Iterator::operator[](size_t idx) const {
  return ExtractValue(data_ + idx * adapter_->element_size_, adapter_);
}

}  // namespace lczero
