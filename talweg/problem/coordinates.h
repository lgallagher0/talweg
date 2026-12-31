// Converts derivatives by coordinate into derivatives by step. Internal.

#pragma once

#include <memory>
#include <vector>

#include "talweg/core/matrix_ref.h"
#include "talweg/core/types.h"
#include "talweg/problem/manifold.h"

namespace talweg {

// For functions of several points, one after the other, each on its own
// manifold. Allocates nothing after construction.
class CoordinateMap {
 public:
  CoordinateMap() = default;  // Not needed.
  // For functions with at most `max_rows` values.
  CoordinateMap(std::vector<std::shared_ptr<const Manifold>> parts,
                Index max_rows);

  // False if coordinates and steps are the same thing.
  bool needed() const { return !parts_.empty(); }

  void SetPoint(Index part, const ConstVectorRef& x);

  // Space for a Jacobian by coordinate.
  MatrixRef Jacobian(Index rows) {
    return MatrixRef(by_coordinate_).Block(0, 0, rows, by_coordinate_.cols());
  }
  // Writes the Jacobian by step for what is in there.
  void ConvertJacobian(Index rows, MatrixRef by_step) const;

  // Space for a Hessian by coordinate, set to zero.
  MatrixRef Hessian();
  // Adds the lower triangle of the Hessian by step, for a lower triangle in
  // Hessian() and the weighted sum of the rows in Jacobian().
  void AddHessian(const ConstVectorRef& weights, MatrixRef by_step);

 private:
  struct Part {
    std::shared_ptr<const Manifold> manifold;
    Index point = 0;
    Index step = 0;
    Eigen::VectorXd x;
    bool is_euclidean = false;
  };

  std::vector<Part> parts_;
  Eigen::MatrixXd coordinate_by_step_;
  Eigen::MatrixXd by_coordinate_;
  Eigen::MatrixXd hessian_;
  Eigen::MatrixXd product_;
  Eigen::VectorXd gradient_;
};

}  // namespace talweg
