// Sparse LDL without pivoting, with QDLDL and a minimum degree ordering.
// Internal to linalg.

#pragma once

#include <vector>

#include "absl/status/status.h"
#include "qdldl/qdldl.h"
#include "talweg/linalg/sparse_kkt.h"

namespace talweg {

class QdldlFactors {
 public:
  absl::Status Analyze(const SymmetricPattern& pattern);
  // Returns false if a pivot is exactly zero.
  bool Factor(const Eigen::VectorXd& k);
  void Solve(Eigen::Ref<Eigen::MatrixXd> rhs);
  // The pivots, in elimination order. Their signs give the inertia.
  const Eigen::VectorXd& d() const { return d_; }
  // Sets v to the vector with v' K v = d[j] that is orthogonal, in terms of K,
  // to everything eliminated before.
  void PivotDirection(Index j, Eigen::VectorXd* v);

 private:
  std::vector<int> old_place_;  // Row of the matrix that is eliminated i-th.
  std::vector<int> col_start_;
  std::vector<int> row_;
  std::vector<int> source_;  // Entry of the pattern given to Analyze().
  Eigen::VectorXd values_;
  std::vector<int> l_start_;
  std::vector<int> l_row_;
  std::vector<int> l_count_;
  std::vector<int> tree_;
  Eigen::VectorXd l_values_;
  Eigen::VectorXd d_;
  Eigen::VectorXd d_inverse_;
  std::vector<int> work_int_;
  std::vector<QDLDL_bool> work_bool_;
  Eigen::VectorXd work_;
};

}  // namespace talweg
