// Hessians of the Lagrangian approximated from its gradients.

#pragma once

#include <memory>

#include "slop/problem/evaluator.h"
#include "slop/solver/config.h"
#include "slop/solver/strategies.h"

namespace slop {

// One matrix with a dense layout, one block per stage with an OCP layout. Not
// for a sparse layout, which has no room for the entries. CheckConfig refuses
// that combination.
std::unique_ptr<HessianModel> MakeQuasiNewton(const QuasiNewton& options,
                                              const Evaluator& evaluator);

// A multiple of the identity and a low-rank term, for any layout.
std::unique_ptr<HessianModel> MakeLBfgs(const LBfgs& options,
                                        const Evaluator& evaluator);

// ---- The formulas ----

enum class SecantResult {
  kUpdated,  // B s = y now holds.
  kDamped,   // BFGS only: B s is between y and what it was.
  kSkipped,  // No change: the step is too short, or the update undefined.
};

// Updates the lower triangle of `b` for a step `s` that changed the gradient by
// `y`. BFGS keeps `b` positive definite: where the curvature s'y is negative or
// small, y is moved towards B s until s'y = 0.2 s'Bs, after Powell. If that
// would make `b` nearly singular, BFGS starts again from this step alone, or
// from a multiple of the identity if that is singular too. SR1 has no such
// need, and lets `b` become indefinite.
SecantResult UpdateSecant(SecantUpdate update, const ConstVectorRef& s,
                          const ConstVectorRef& y, MatrixRef b);

// The last few steps, and the matrix they define.
class LimitedMemory {
 public:
  LimitedMemory(const LBfgs& options, Index size);

  void Reset();
  // As UpdateSecant. Forgets the oldest step if there is no room.
  SecantResult Add(const ConstVectorRef& s, const ConstVectorRef& y);

  // B = identity() * I + low_rank(). Its number of columns is fixed, with zeros
  // in sigma for those not in use.
  double identity() const { return identity_; }
  const LowRankUpdate& low_rank() const { return low_rank_; }
  int num_steps() const { return count_; }

 private:
  void DropOldest();
  // Each computes low_rank_ from the steps. Returns false if they are too
  // nearly dependent.
  bool BuildBfgs();
  bool BuildSr1();
  void Multiply(const ConstVectorRef& s, Eigen::VectorXd* product) const;

  SecantUpdate update_;
  int memory_;
  int count_ = 0;
  Eigen::MatrixXd s_;  // Oldest first. Scaled so that each s has length 1.
  Eigen::MatrixXd y_;
  double identity_ = 1.0;
  LowRankUpdate low_rank_;
  Eigen::VectorXd product_;
  Eigen::VectorXd new_y_;
};

}  // namespace slop
