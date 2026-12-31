#pragma once

#include <utility>
#include <vector>

#include "talweg/linalg/kkt.h"
#include "talweg/qp/qp_backend.h"

namespace talweg {

// An equality that depends on others is left out of the active set. If the
// others violate it by more than this, the QP is infeasible.
inline constexpr double kConsistentEqualities = 1e-8;

// Which constraints of a QP are treated as equations. They are numbered
// variables first, then rows.
struct WorkingSet {
  const QpProblem* qp = nullptr;
  Index n = 0;
  Index m = 0;
  std::vector<signed char> side;      // 1 at the upper bound, -1 at the lower.
  std::vector<signed char> violated;  // Soft rows: 1 above, -1 below.
  Eigen::VectorXd norms;              // Of the constraints' normals.

  double lower(Index c) const {
    return c < n ? qp->lower[c] : qp->row_lower[c - n];
  }
  double upper(Index c) const {
    return c < n ? qp->upper[c] : qp->row_upper[c - n];
  }
  double bound(Index c) const { return side[c] > 0 ? upper(c) : lower(c); }
  bool is_soft(Index c) const { return c >= n && qp->is_soft(c - n); }
  bool is_hard_equality(Index c) const {
    return lower(c) == upper(c) && !is_soft(c);
  }
};

// Minimizes the QP on a working set: the linear algebra of ActiveSet.
class EqualityStep {
 public:
  enum class Direction {
    kNewton,  // d + p is the minimum on the working set.
    kRay,     // The objective falls along p until a constraint is met.
    kDown,    // The objective falls along p at first.
    kFailed,
  };

  virtual ~EqualityStep() = default;
  // For kNewton, also sets the multipliers at d + p: zero for inactive
  // constraints, and the signed weight for violated soft rows.
  virtual Direction Compute(const WorkingSet& set, const Eigen::VectorXd& d,
                            Eigen::VectorXd* p, Eigen::VectorXd* y,
                            Eigen::VectorXd* z) = 0;
};

// With a sparse or OCP linear solver. If there is negative curvature on the
// working set, returns the Newton direction of a Hessian with a shift.
class KktEqualityStep final : public EqualityStep {
 public:
  void set_solver(KktSolver* solver) { solver_ = solver; }
  void Reset() { last_shift_ = 0.0; }
  Direction Compute(const WorkingSet& set, const Eigen::VectorXd& d,
                    Eigen::VectorXd* p, Eigen::VectorXd* y,
                    Eigen::VectorXd* z) override;

 private:
  KktSolver* solver_ = nullptr;
  KktSystem system_;
  Eigen::VectorXd rhs_;
  Eigen::VectorXd solution_;
  double last_shift_ = 0.0;
};

// A primal active-set method for QPs with any Hessian. Each step goes to the
// minimum on the working set, or up to the first other constraint on the way,
// which then joins the set. At a minimum, the constraint with the worst
// multiplier leaves it.
class ActiveSet {
 public:
  // `step` must outlive this.
  ActiveSet(Index n, Index m, EqualityStep* step);

  void Load(const QpProblem& qp, double tolerance);

  // Takes the constraints that have multipliers in `result`. With `prune`,
  // leaves out those that depend on others. That is dense work.
  void Guess(const QpResult& result, bool prune);
  void GuessEqualities();
  // After GuessEqualities: whether row i is an equality that depends on others.
  bool IsRedundant(Index i) const {
    return set_.is_hard_equality(set_.n + i) && set_.side[set_.n + i] == 0;
  }

  // The minimum on the working set, if it satisfies all other constraints.
  bool TryDirectly(QpResult* result);

  // From the feasible point result->d to a local solution, in at most `limit`
  // steps. Only changes `result` if it returns kSolved.
  QpStatus Run(int limit, QpResult* result, int* steps);
  const Eigen::VectorXd& point() const { return d_; }  // Where Run ended.

  // Normals of the working set as columns of length 1, and the values that they
  // should have.
  void Normals(Eigen::MatrixXd* normals, Eigen::VectorXd* values) const;

 private:
  void Prune(const std::vector<std::pair<double, Index>>& order);
  Eigen::VectorXd Rows(const Eigen::VectorXd& v) const;  // A v
  // Derivatives of the objective at d_ along p.
  double Slope(const Eigen::VectorXd& p) const;
  double Curvature(const Eigen::VectorXd& p) const;
  Index FindBlocking(double* length, int* side) const;
  Index FindRelease() const;
  void Release(Index c);
  // Goes on from d_ along p_ after `length`, where the first bound was met, and
  // projects onto the bounds, as long as that lowers the objective and rows
  // allow it. All bounds that are met join the set. Returns false if the first
  // one is the best place to stop.
  bool Project(double length);
  void Clip();
  void Write(QpResult* result);

  EqualityStep* step_;
  WorkingSet set_;
  const QpProblem* qp_ = nullptr;
  double tolerance_ = 0.0;
  double multiplier_tolerance_ = 0.0;
  Eigen::MatrixXd rows_;  // A', filled only for Prune and Normals.
  bool has_rows_ = false;
  Eigen::VectorXd d_;
  Eigen::VectorXd p_;
  Eigen::VectorXd y_;
  Eigen::VectorXd z_;
};

}  // namespace talweg
