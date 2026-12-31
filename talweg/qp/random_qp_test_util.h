// Random QPs for tests.

#pragma once

#include <random>
#include <vector>

#include "talweg/core/random_test_util.h"
#include "talweg/qp/qp_backend.h"

namespace talweg {

// Owns the matrices of a QP.
struct RandomQp {
  StoredMatrix hessian;
  StoredMatrix a;
  QpProblem qp;
  RandomQp() = default;
  RandomQp(const RandomQp&) = delete;
};

inline StoredMatrix Store(const Eigen::MatrixXd& matrix, bool sparse,
                          bool symmetric) {
  if (!sparse) {
    StoredMatrix out =
        StoredMatrix::Dense(matrix.rows(), matrix.cols(), symmetric);
    out.dense() = matrix;
    if (symmetric) {
      // Nobody may read this.
      out.dense().triangularView<Eigen::StrictlyUpper>().setConstant(1e30);
    }
    return out;
  }
  // Every entry is listed twice, and is the sum of both.
  SparsityPattern pattern;
  for (Index i = 0; i < matrix.rows(); ++i) {
    for (Index j = 0; j < matrix.cols(); ++j) {
      if (symmetric && j > i) continue;
      if (matrix(i, j) == 0.0 && i != j) continue;
      pattern.nonzeros.emplace_back(i, j);
      pattern.nonzeros.emplace_back(i, j);
    }
  }
  StoredMatrix out =
      StoredMatrix::Sparse(matrix.rows(), matrix.cols(), pattern, symmetric);
  for (size_t k = 0; k < pattern.nonzeros.size(); ++k) {
    const auto& [i, j] = pattern.nonzeros[k];
    out.values()[k] = matrix(i, j) * (k % 2 == 0 ? 0.25 : 0.75);
  }
  return out;
}

struct RandomQpOptions {
  Index n = 8;
  Index m = 6;
  bool sparse = false;
  bool lp = false;
  bool soft = false;
  bool indefinite = false;
  bool degenerate = false;  // Repeats rows and active bounds.
};

// Feasible and bounded, with about half of the constraints active.
inline void Generate(std::mt19937& random, const RandomQpOptions& o,
                     RandomQp* problem) {
  Normal normal;
  UniformInt<int> die(0, 5);
  const auto matrix = [&](Index rows, Index cols) {
    return Eigen::MatrixXd::NullaryExpr(rows, cols,
                                        [&] { return normal(random); })
        .eval();
  };
  const Eigen::MatrixXd root = matrix(o.n, o.n);
  Eigen::MatrixXd rows = matrix(o.m, o.n);
  if (o.degenerate) {
    for (Index i = 1; i < o.m; i += 2) rows.row(i) = -2.0 * rows.row(i - 1);
  }
  if (!o.lp) {
    problem->hessian =
        Store(o.indefinite ? (0.5 * (root + root.transpose())).eval()
                           : (root * root.transpose() / o.n +
                              0.01 * Eigen::MatrixXd::Identity(o.n, o.n))
                                 .eval(),
              o.sparse, true);
  }
  problem->a = Store(rows, o.sparse, false);
  QpProblem& qp = problem->qp;
  qp.hessian = o.lp ? nullptr : &problem->hessian;
  qp.a = &problem->a;
  qp.diagonal.setConstant(o.n, o.lp ? 0.0 : 0.1);
  qp.gradient = 3.0 * matrix(o.n, 1);
  const Eigen::VectorXd inside = matrix(o.n, 1);
  qp.lower = inside.array() - 1.0;
  qp.upper = inside.array() + 1.0;
  const Eigen::VectorXd value = rows * inside;
  qp.row_lower.setConstant(o.m, -kInfinity);
  qp.row_upper.setConstant(o.m, kInfinity);
  for (Index i = 0; i < o.m; ++i) {
    switch (o.degenerate ? 1 : die(random)) {
      case 0:
        qp.row_lower[i] = qp.row_upper[i] = value[i];
        break;
      case 1:
        qp.row_upper[i] = value[i];
        break;
      case 2:
        qp.row_lower[i] = value[i] - 0.1;
        break;
      case 3:
        break;  // Free.
      default:
        qp.row_lower[i] = value[i] - 0.5;
        qp.row_upper[i] = value[i] + 0.1;
    }
  }
  if (o.n > 3) {
    qp.lower[1] = qp.upper[1] = inside[1];  // Fixed.
    qp.lower[2] = -kInfinity;
    qp.upper[3] = o.lp ? qp.upper[3] : kInfinity;
    if (o.lp) qp.lower[2] = inside[2] - 5.0;
  }
  if (o.soft) {
    qp.row_weight.setConstant(o.m, kInfinity);
    for (Index i = 0; i < o.m; i += 2) {
      qp.row_weight[i] = 0.3;
      // Out of reach.
      if (i % 4 == 0) qp.row_lower[i] = qp.row_upper[i] = value[i] + 50.0;
    }
  }
}

}  // namespace talweg
