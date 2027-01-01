// The one linear system behind every method, and the interface of everything
// that can solve it.

#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "slop/core/stored_matrix.h"
#include "slop/core/types.h"

namespace slop {

// How a constraint row enters the linear system. The caller states it, because
// the size of D does not: a barrier's D gets arbitrarily close to zero and is
// still safe to divide by.
enum class RowKind : unsigned char {
  // J dx = rhs. D is zero. Must hold exactly: Riccati eliminates it.
  kExact,
  // J dx - D y = rhs, D > 0. Barrier, augmented Lagrangian and soft L2 rows.
  // The solver may fold J' D^-1 J into the Hessian.
  kRegularized,
  // The multiplier step is given: y = rhs. J dx is ignored in this row, while
  // J' y still counts in the first block. D is ignored. For inequalities that
  // are switched off, so that the sparsity pattern never changes.
  kInactive,
};

// Adds u * diag(sigma) * u' to the Hessian. For L-BFGS.
struct LowRankUpdate {
  Eigen::MatrixXd u;  // num_steps x rank.
  Eigen::VectorXd sigma;
};

// The parts of a solution's product with the system that a step needs as well.
struct KktProducts {
  Eigen::VectorXd hessian_dx;  // Without diagonal and low_rank.
  Eigen::VectorXd jacobian_dx;
};

// The target system, for unknowns v = [dx; y]:
//
//   [ H + diag(diagonal) + U S U'    J' ] [ dx ]   [ rhs_x ]
//   [ J                              -D ] [ y  ] = [ rhs_y ]
//
// with two exceptions, which keep all sizes and patterns fixed:
//   pinned variable j:  dx_j = rhs_x[j] replaces equation j
//   inactive row i:     y_i  = rhs_y[i] replaces equation i
//
// The caller decides through rhs_x whether y is the new multiplier or its
// change. Slop uses changes everywhere.
//
// `diagonal` holds everything that is added to the Hessian and is meant to
// change the step: barrier and penalty terms of variable bounds, the
// convexification shift, and LM damping. Refinement includes it.
//
// `dual_regularization` is not part of the target system. It is subtracted from
// the diagonal of kExact rows when factoring, to survive dependent rows, and
// refinement then removes its effect.
//
// The matrices are read in place and must stay valid and unchanged from
// Factor() to the last Solve().
struct KktSystem {
  const StoredMatrix* hessian = nullptr;    // Lower triangle. Null means zero.
  const StoredMatrix* jacobian = nullptr;   // Never null; it can have 0 rows.
  const LowRankUpdate* low_rank = nullptr;  // Null means none.

  Eigen::VectorXd diagonal;           // Size num_steps().
  std::vector<unsigned char> pinned;  // Size num_steps(), or empty for none.
  std::vector<RowKind> kinds;         // Size num_rows().
  Eigen::VectorXd d;                  // Size num_rows(). Zero on kExact rows.
  double dual_regularization = 0.0;

  // A promise that since the last Factor() with the same solver, only hessian,
  // low_rank, diagonal and d have changed. Riccati then keeps what it did to
  // the rows, which saves time when a Hessian is shifted several times and in
  // the iterations of a QP.
  bool same_rows = false;

  // Factor() may return kFailed instead of starting something that would
  // probably end after this. Only for callers that can do without.
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();

  Index num_steps() const { return jacobian->cols(); }
  Index num_rows() const { return jacobian->rows(); }
  bool is_pinned(Index j) const { return !pinned.empty() && pinned[j] != 0; }

  // Sets every vector to its size, with no pinned variables, kExact rows and
  // zeros elsewhere. Keeps the matrices.
  void Reset();

  // residual = rhs - (target system) * v. Does not allocate, unless `products`
  // has the wrong size.
  void Residual(const ConstVectorRef& rhs, const ConstVectorRef& v,
                VectorRef residual, KktProducts* products = nullptr) const;
};

// Of the factored matrix, counting a pinned variable as positive and an
// inactive row as negative.
struct Inertia {
  Index positive = 0;
  Index negative = 0;
  Index zero = 0;
};

enum class FactorStatus {
  // Inertia is exactly (num_steps, num_rows, 0). The Hessian is then positive
  // definite on the null space of the exact rows, once the other rows are
  // folded in, so the step is a descent direction for the merit function.
  kOk,
  // Too many negative eigenvalues. Raise `diagonal` and factor again.
  kWrongInertia,
  // Dependent rows. Set `dual_regularization` and factor again.
  kSingular,
  // NaN, infinity or a failure inside the solver.
  kFailed,
};

struct FactorResult {
  FactorStatus status = FactorStatus::kFailed;
  std::optional<Inertia> inertia;  // Empty if the method does not compute it.
};

// The status that belongs to an inertia. Too few negative eigenvalues also
// mean dependent rows, which roundoff turned positive.
FactorStatus ClassifyInertia(const Inertia& inertia, Index num_steps,
                             Index num_rows);

struct SolveQuality {
  int refinements = 0;
  // The larger of two relative errors against the target system, over all
  // right-hand sides. Equation j of the first block is first divided by
  // max(1, |diagonal[j]|), and row i of the second by max(1, d[i]), so that a
  // variable or slack with a huge barrier term cannot hide errors elsewhere.
  // Then, in the maximum norm,
  //   first block:   |residual_x| / (|rhs_x| + |dx| + |y|)
  //   second block:  |residual_y| / (|rhs_y| + |dx| + |D y|)
  // D y is zero in exact rows. Contradicting rows drive their multipliers to
  // infinity, and this keeps those from hiding the violation. Refinement keeps
  // the solution with the smallest error.
  double error = 0.0;
  // Whether `error` met the tolerance. If not after a dual regularization, the
  // exact rows probably contradict each other. The solution is still the best
  // one found, and callers may choose to use it.
  bool accurate = false;
};

struct RefinementOptions {
  int max_refinements = 10;
  double tolerance = 1e-10;
};

// Feedback of an OCP step: du_k = k_k + state[k] * dx_k + parameters[k] * dp.
// Recover k_k from a solution as du_k - state[k] * dx_k - parameters[k] * dp.
struct FeedbackGains {
  std::vector<Eigen::MatrixXd> state;       // nu x nx, for every stage.
  std::vector<Eigen::MatrixXd> parameters;  // nu x num_parameters.
};

// Implementations override Analyze, DoFactor and SolveFactored. Refinement,
// pinned variables' right-hand sides and counting live here.
class KktSolver {
 public:
  virtual ~KktSolver() = default;

  // Plans the factorization and allocates. Reads only the sizes and patterns of
  // the matrices in `system`. Called once. Factor() may later pass a null
  // hessian even if this saw one. Returns an error if the layout or low_rank is
  // not supported.
  virtual absl::Status Analyze(const KktSystem& system) = 0;

  // Factors new values. Call it again after any change to `system`.
  FactorResult Factor(const KktSystem& system);

  // Solves the target system for each column of `rhs`, with refinement. Needs a
  // Factor() that did not return kFailed; if it was not kOk, the solution may
  // be useless. `solution` must not overlap `rhs`. If `products` is not null,
  // `rhs` must have one column, and `products` is set to those of the solution,
  // which refinement computes anyway.
  SolveQuality Solve(const Eigen::Ref<const Eigen::MatrixXd>& rhs,
                     Eigen::Ref<Eigen::MatrixXd> solution,
                     KktProducts* products = nullptr);

  // Whether Analyze() accepts a low_rank. If not, WithLowRank() adds it.
  virtual bool supports_low_rank() const { return false; }

  // From the last Factor(), or null if this method has none.
  virtual const FeedbackGains* gains() const { return nullptr; }

  void set_refinement(const RefinementOptions& options) {
    refinement_ = options;
  }
  int num_factorizations() const { return num_factorizations_; }
  // Includes refinement, once per call to SolveFactored.
  int num_solves() const { return num_solves_; }

 protected:
  // Factors the target system with these changes:
  // - dual_regularization is subtracted on kExact rows
  // - pinned variables have dx_j = 0, and inactive rows y_i = 0
  // - any small perturbation the method needs, which refinement removes
  // A symmetric solver gets the second by replacing those rows and columns with
  // those of the identity (variables) or minus the identity (rows). Riccati
  // instead treats dx_j = 0 as another exact row if j is a state.
  virtual FactorResult DoFactor(const KktSystem& system) = 0;

  // Solves with those factors, in place. The entries of pinned variables and
  // inactive rows are zero on entry and ignored on return.
  virtual void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) = 0;

  // Called at most once per Factor(), when refinement could not make a solution
  // accurate. Returns true if the same system has been factored again in a
  // slower but more accurate way.
  virtual bool ImproveFactors(const KktSystem& /*system*/) { return false; }

 private:
  const KktSystem* system_ = nullptr;
  RefinementOptions refinement_;
  bool tried_to_improve_ = false;
  int num_factorizations_ = 0;
  int num_solves_ = 0;
  Eigen::MatrixXd residual_;
  Eigen::MatrixXd trial_;
  Eigen::MatrixXd trial_residual_;
  Eigen::MatrixXd before_improving_;
  KktProducts trial_products_;
};

// Slow, dense and simple: an eigenvalue decomposition. Accepts every
// layout, low_rank and singular systems. The reference that other solvers are
// tested against.
std::unique_ptr<KktSolver> MakeReferenceKktSolver();

}  // namespace slop
