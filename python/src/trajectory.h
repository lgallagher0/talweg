#pragma once

#include <memory>
#include <utility>

#include "python/src/common.h"
#include "talweg/problem/trajectory.h"

namespace talweg::python {

// A Trajectory whose arrays in Python are views that stay valid. They share
// ownership of the memory, and whatever might reallocate it works on a copy.
class SharedTrajectory {
 public:
  explicit SharedTrajectory(Trajectory value)
      : value_(std::make_shared<Trajectory>(std::move(value))) {}
  // A copy would share the memory.
  SharedTrajectory(SharedTrajectory&&) = default;
  SharedTrajectory& operator=(SharedTrajectory&&) = default;

  const Trajectory& get() const { return *value_; }
  // To write into the vectors without changing their sizes.
  Trajectory& entries() { return *value_; }
  // To change it in any way. Earlier views keep the old numbers.
  Trajectory& Replace() {
    value_ = std::make_shared<Trajectory>(*value_);
    return *value_;
  }
  const std::shared_ptr<Trajectory>& owner() const { return value_; }

 private:
  std::shared_ptr<Trajectory> value_;
};

}  // namespace talweg::python
