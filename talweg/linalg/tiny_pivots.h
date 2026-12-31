// What to do with pivots as small as roundoff. Internal to linalg.

#pragma once

#include <limits>

#include "Eigen/Eigenvalues"
#include "absl/functional/function_ref.h"
#include "talweg/linalg/kkt.h"

namespace talweg {

// Pivots of a scaled matrix below this could be nothing but roundoff.
inline double ZeroPivot(Index size) {
  return 10.0 * std::numeric_limits<double>::epsilon() *
         static_cast<double>(size);
}

// The directions in which a scaled matrix K nearly vanishes. There, its
// factorization consists of roundoff, with random signs.
//
// A tiny pivot is not always a zero one. With more active rows than variables,
// or in the last iterations on a linear program, K is only kept regular by
// terms such as D = 1e-14. These are certain, since nothing larger was
// subtracted from them, but the factorization has lost them. Here K is looked
// at again within these directions alone, where nothing else hides them.
class TinyPivots {
 public:
  // Sets product = K v and size = |K| |v|.
  using MultiplyRef = absl::FunctionRef<void(
      const VectorRef& v, VectorRef product, VectorRef size)>;

  void Clear() { count_ = 0; }
  int count() const { return count_; }

  // Adds a direction v with K v close to zero.
  void Add(const ConstVectorRef& v);
  auto directions() const { return directions_.leftCols(count_); }

  // Once all are added: adds the inertia of K within them to `inertia`.
  void Resolve(MultiplyRef multiply, Inertia* inertia);

  // Adds the solution within the directions to `x`. Leaves out those where K is
  // zero.
  void AddSolution(const Eigen::MatrixXd& rhs, Eigen::MatrixXd* x) const;

 private:
  int count_ = 0;
  Eigen::MatrixXd directions_;
  Eigen::VectorXd curvature_;  // v' K v, exactly 0 if its terms cancel.
  Eigen::MatrixXd product_;
  Eigen::VectorXd size_;
  Eigen::VectorXd work_;
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen_;
};

// Whether the pivots of a Cholesky factorization of H + J' D^-1 J are more than
// roundoff. Without pivoting, roundoff grows by one over the smallest pivot
// before it, so a singular or slightly indefinite matrix can pass. A suspicious
// pivot is computed again from the parts of `system`, which are more accurate
// than their sum.
//
// `pivots` are those of a scaled matrix, in elimination order. `direction(j)`
// returns x of size num_steps, zero for pinned variables, with x' K x equal to
// pivot j.
bool PivotsAreCertain(
    const KktSystem& system, const Eigen::VectorXd& pivots,
    absl::FunctionRef<const Eigen::VectorXd&(Index j)> direction);

}  // namespace talweg
