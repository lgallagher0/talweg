#include "talweg/problem/coordinates.h"

#include <algorithm>
#include <utility>

namespace talweg {

CoordinateMap::CoordinateMap(std::vector<std::shared_ptr<const Manifold>> parts,
                             Index max_rows) {
  if (std::all_of(parts.begin(), parts.end(),
                  [](const auto& part) { return part->is_euclidean(); })) {
    return;
  }
  Index points = 0;
  Index steps = 0;
  for (std::shared_ptr<const Manifold>& manifold : parts) {
    const Index size = manifold->point_size();
    const Index tangent = manifold->tangent_size();
    const bool is_euclidean = manifold->is_euclidean();
    parts_.push_back({std::move(manifold), points, steps,
                      Eigen::VectorXd::Zero(size), is_euclidean});
    points += size;
    steps += tangent;
  }
  coordinate_by_step_ = Eigen::MatrixXd::Zero(points, steps);
  by_coordinate_ = Eigen::MatrixXd::Zero(max_rows, points);
  hessian_ = Eigen::MatrixXd::Zero(points, points);
  product_ = Eigen::MatrixXd::Zero(points, steps);
  gradient_ = Eigen::VectorXd::Zero(points);
  // These parts never change.
  for (const Part& p : parts_) {
    if (!p.is_euclidean) continue;
    coordinate_by_step_.block(p.point, p.step, p.x.size(), p.x.size())
        .setIdentity();
  }
}

void CoordinateMap::SetPoint(Index part, const ConstVectorRef& x) {
  Part& p = parts_[part];
  p.x = x;
  if (p.is_euclidean) return;
  p.manifold->IntegrateJacobian(
      x, MatrixRef(coordinate_by_step_)
             .Block(p.point, p.step, x.size(), p.manifold->tangent_size()));
}

void CoordinateMap::ConvertJacobian(Index rows, MatrixRef by_step) const {
  auto out = by_step.dense();
  for (const Part& p : parts_) {
    const Index size = p.x.size();
    const Index tangent = p.manifold->tangent_size();
    const auto from = by_coordinate_.block(0, p.point, rows, size);
    auto to = out.middleCols(p.step, tangent);
    if (p.is_euclidean) {
      to = from;
    } else if (size == 4 && tangent == 3) {  // Quaternions.
      to.leftCols<3>().noalias() = from.leftCols<4>().lazyProduct(
          coordinate_by_step_.block<4, 3>(p.point, p.step));
    } else {
      to.noalias() = from.lazyProduct(
          coordinate_by_step_.block(p.point, p.step, size, tangent));
    }
  }
}

MatrixRef CoordinateMap::Hessian() {
  hessian_.setZero();
  return hessian_;
}

void CoordinateMap::AddHessian(const ConstVectorRef& weights,
                               MatrixRef by_step) {
  gradient_.noalias() =
      by_coordinate_.topRows(weights.size()).transpose().lazyProduct(weights);
  for (Index j = 0; j < hessian_.cols(); ++j) {
    for (Index i = 0; i < j; ++i) hessian_(i, j) = hessian_(j, i);
  }
  product_.noalias() = hessian_.lazyProduct(coordinate_by_step_);
  auto out = by_step.dense();
  for (Index j = 0; j < out.cols(); ++j) {
    for (Index i = j; i < out.rows(); ++i) {
      out(i, j) += coordinate_by_step_.col(i).dot(product_.col(j));
    }
  }
  for (const Part& p : parts_) {
    const Index n = p.manifold->tangent_size();
    p.manifold->AddIntegrateHessian(p.x, gradient_.segment(p.point, p.x.size()),
                                    by_step.Block(p.step, p.step, n, n));
  }
}

}  // namespace talweg
