// Turns a KktSystem of a sparse or OCP layout into one sparse symmetric matrix.
// Internal to linalg.

#pragma once

#include <vector>

#include "talweg/linalg/kkt.h"

namespace talweg {

// The lower triangle by columns, or equally the upper one by rows. Each entry
// appears once, and every diagonal entry is there, first in its column.
struct SymmetricPattern {
  std::vector<int> col_start;
  std::vector<int> row;  // Sorted within each column.

  int size() const { return static_cast<int>(col_start.size()) - 1; }
  int num_entries() const { return static_cast<int>(row.size()); }
};

// Largest entry of each row of S K S, for Equilibrate().
void ScaledRowMax(const SymmetricPattern& pattern, const Eigen::VectorXd& k,
                  const VectorRef& scale, VectorRef result);
// k <- S K S.
void ApplyScale(const SymmetricPattern& pattern, const VectorRef& scale,
                Eigen::VectorXd* k);
// product = K x, and size = |K| |x|.
void Multiply(const SymmetricPattern& pattern, const Eigen::VectorXd& k,
              const VectorRef& x, VectorRef product, VectorRef size);

// The whole matrix, variables first. Rows and columns of pinned variables and
// inactive rows are replaced as KktSolver::DoFactor describes, so the pattern
// is fixed.
class SparseKkt {
 public:
  absl::Status Analyze(const KktSystem& system);
  // Fills values(). Returns false if one is not finite.
  bool Build(const KktSystem& system);

  const SymmetricPattern& pattern() const { return pattern_; }
  Eigen::VectorXd& values() { return values_; }

 private:
  SymmetricPattern pattern_;
  Eigen::VectorXd values_;
  std::vector<int> hessian_place_;  // For each entry of the matrix's index().
  std::vector<int> jacobian_place_;
};

// H + diagonal + J' D^-1 J, with every row folded in. Needs D > 0 in active
// rows.
class CondensedKkt {
 public:
  absl::Status Analyze(const KktSystem& system);
  bool Build(const KktSystem& system);

  const SymmetricPattern& pattern() const { return pattern_; }
  Eigen::VectorXd& values() { return values_; }

  // As in DenseKkt, except that the reduced system has all variables.
  void Reduce(Eigen::Ref<Eigen::MatrixXd> rhs) const;
  void Expand(Eigen::Ref<Eigen::MatrixXd> solution) const;

 private:
  const KktSystem* system_ = nullptr;
  SymmetricPattern pattern_;
  Eigen::VectorXd values_;
  std::vector<int> hessian_place_;
  // The Jacobian by rows, with repeated entries merged.
  std::vector<int> row_start_;
  std::vector<int> row_col_;
  std::vector<int> row_place_;  // For each entry of the Jacobian's index().
  Eigen::VectorXd row_values_;
  // Where products of two entries of a row go, row after row: for each entry,
  // its product with itself and all later ones.
  std::vector<int> product_place_;
  Eigen::VectorXd inverse_d_;
  mutable Eigen::VectorXd work_;
};

}  // namespace talweg
