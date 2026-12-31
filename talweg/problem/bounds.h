#pragma once

#include "talweg/core/types.h"

namespace talweg {

// One number for every entry, or one per entry.
class BoundValue {
 public:
  BoundValue(double value)  // NOLINT: implicit, for {.lower = 0.02}.
      : value_(Eigen::VectorXd::Constant(1, value)), is_scalar_(true) {}
  template <typename Derived>
  BoundValue(const Eigen::MatrixBase<Derived>& values)  // NOLINT: implicit.
      : value_(values), is_scalar_(false) {}

  bool is_scalar() const { return is_scalar_; }
  // Whether Expand(size) can be called.
  bool Fits(Index size) const { return is_scalar_ || value_.size() == size; }
  Eigen::VectorXd Expand(Index size) const {
    if (is_scalar_) return Eigen::VectorXd::Constant(size, value_[0]);
    return value_;
  }

 private:
  Eigen::VectorXd value_;
  bool is_scalar_;
};

struct Bounds {
  BoundValue lower = -kInfinity;
  BoundValue upper = kInfinity;
};

inline Bounds Equal(const BoundValue& value) { return {value, value}; }

}  // namespace talweg
