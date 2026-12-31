// Turns a KktSystem of any layout into one dense symmetric matrix, as small as
// is safe. Internal to linalg.

#pragma once

#include <vector>

#include "talweg/linalg/kkt.h"

namespace talweg {

// Pinned variables and inactive rows are left out. A row with D > 0 is folded
// into the Hessian, which is much cheaper with many inequalities, unless that
// would drown other entries in roundoff. In the factorization, a dense solver
// is free to choose rows anew each time, since it has no symbolic analysis.
class DenseKkt {
 public:
  enum class Folding {
    kWhenSafe,
    kAlways,  // Leaves only variables. Rows then need D > 0.
  };

  explicit DenseKkt(Folding folding) : folding_(folding) {}

  void Analyze(const KktSystem& system);

  // Fills matrix(). Returns false if a value is not finite. The system must
  // stay valid until the last Expand(). `keep_rows` folds none, whatever the
  // setting.
  bool Build(const KktSystem& system, bool keep_rows = false);
  Index num_folded() const { return static_cast<Index>(folded_rows_.size()); }

  // The lower triangle of a size() x size() matrix with stride().
  double* data() { return data_.data(); }
  Index size() const { return size_; }
  Index stride() const { return size_; }
  Eigen::Map<Eigen::MatrixXd> matrix() { return {data_.data(), size_, size_}; }

  // The step that column a of the matrix belongs to, for a < number of
  // variables.
  Index variable(Index a) const { return variables_[a]; }

  // Eigenvalues of the whole system that size() leaves out.
  Index num_positive_left_out() const {
    return num_steps_ - static_cast<Index>(variables_.size());
  }
  Index num_negative_left_out() const {
    return num_rows_ - static_cast<Index>(kept_rows_.size());
  }

  // Before a solve: the right-hand side for matrix(), from that of the system,
  // which is overwritten.
  void Reduce(Eigen::Ref<Eigen::MatrixXd> rhs, Eigen::MatrixXd& reduced) const;
  // After it: the solution of the system. `solution` is what Reduce left.
  void Expand(const Eigen::MatrixXd& reduced,
              Eigen::Ref<Eigen::MatrixXd> solution);

 private:
  void AddHessian();
  void ChooseRows(bool keep_rows);
  void FoldRows();
  void AddKeptRows();

  Folding folding_;
  const KktSystem* system_ = nullptr;
  Index num_steps_ = 0;
  Index num_rows_ = 0;
  Index size_ = 0;
  Eigen::VectorXd data_;
  std::vector<Index> variables_;  // Not pinned.
  std::vector<Index> kept_rows_;  // In the matrix, after the variables.
  std::vector<Index> folded_rows_;
  std::vector<Index> place_;   // Of a step or row in the matrix, or -1.
  Eigen::VectorXd d_;          // With dual_regularization.
  Eigen::VectorXd inverse_d_;  // Zero unless folded.
  Eigen::VectorXd size_of_column_;
  Eigen::VectorXd weight_;
  Eigen::MatrixXd fold_;  // variables x folded rows.
  mutable Eigen::VectorXd work_;
  mutable Eigen::VectorXd work_rows_;
};

}  // namespace talweg
