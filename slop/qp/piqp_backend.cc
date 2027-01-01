// PIQP: a proximal interior-point method, dense or sparse.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "Eigen/Sparse"
#include "piqp/piqp.hpp"
#include "slop/qp/backends.h"

namespace slop {
namespace {

// Linear solves with a larger relative residual need refinement. Anything from
// 1e-4 to 1e-10 works about as well.
constexpr double kMaxResidual = 1e-6;

// Limits from here on count as infinite. PIQP does so from 1e30 on. Up to there
// it computes with the distance to the limit, and next to 1e20 nothing else is
// left in double precision.
constexpr double kNoLimit = 1e15;

Eigen::VectorXd WithoutHugeLimits(Eigen::VectorXd limits) {
  return (limits.array().abs() < kNoLimit)
      .select(limits, limits.cwiseSign() * kInfinity);
}

// What the linear solver of PIQP needs to know about the current solve.
struct SolveState {
  const QpProblem* qp = nullptr;
  bool is_inaccurate = false;
  bool is_refining = false;
};

// Stands between PIQP and its linear solver, for two things PIQP lacks:
// - A time limit. Factorizations fail after the deadline, so PIQP gives up.
// - Iterative refinement when it is needed. PIQP refines either always, which
//   costs time, or once a factorization has failed. Without it, stiff equations
//   can make steps so inaccurate that PIQP stalls for hundreds of iterations.
//   So after the first solve with a large residual, the next factorization is
//   reported as failed, once.
template <int kMatrixType>
class WatchedKkt final : public piqp::KKTSolverBase<double, int, kMatrixType> {
 public:
  using Base = piqp::KKTSolverBase<double, int, kMatrixType>;
  using Data = std::conditional_t<kMatrixType == piqp::PIQP_DENSE,
                                  piqp::dense::Data<double>,
                                  piqp::sparse::Data<double, int>>;
  using Vector = piqp::Vec<double>;
  // `state` must outlive this.
  WatchedKkt(std::unique_ptr<Base> solver, SolveState* state)
      : solver_(std::move(solver)), state_(state) {}

  std::unique_ptr<Base> clone() const override {
    return std::make_unique<WatchedKkt>(solver_->clone(), state_);
  }
  void update_data(const Data& data, int options) override {
    solver_->update_data(data, options);
  }
  bool update_scalings_and_factor(const Data& data, const double& delta,
                                  const Vector& x_reg,
                                  const Vector& z_reg) override {
    if (state_->qp->is_late()) return false;
    if (state_->is_inaccurate && !state_->is_refining) {
      state_->is_refining = true;
      return false;
    }
    if (!solver_->update_scalings_and_factor(data, delta, x_reg, z_reg)) {
      state_->is_refining = true;
      return false;
    }
    if (!state_->is_refining) {
      delta_ = delta;
      x_reg_ = x_reg;
      z_reg_ = z_reg;
    }
    return true;
  }
  void solve(const Data& data, const Vector& rhs_x, const Vector& rhs_y,
             const Vector& rhs_z, Vector& x, Vector& y, Vector& z) override {
    solver_->solve(data, rhs_x, rhs_y, rhs_z, x, y, z);
    if (state_->is_refining || state_->is_inaccurate) return;
    const double error = Residual(data, rhs_x, rhs_y, rhs_z, x, y, z);
    state_->is_inaccurate =
        !(error <= kMaxResidual * Norm(rhs_x, rhs_y, rhs_z));
  }
  void eval_P_x(const Data& data, const double& alpha, const Vector& x,
                Vector& z) override {
    solver_->eval_P_x(data, alpha, x, z);
  }
  void eval_A_xn_and_AT_xt(const Data& data, const double& alpha_n,
                           const double& alpha_t, const Vector& xn,
                           const Vector& xt, Vector& zn, Vector& zt) override {
    solver_->eval_A_xn_and_AT_xt(data, alpha_n, alpha_t, xn, xt, zn, zt);
  }
  void eval_G_xn_and_GT_xt(const Data& data, const double& alpha_n,
                           const double& alpha_t, const Vector& xn,
                           const Vector& xt, Vector& zn, Vector& zt) override {
    solver_->eval_G_xn_and_GT_xt(data, alpha_n, alpha_t, xn, xt, zn, zt);
  }
  void print_info() override { solver_->print_info(); }

 private:
  static double Norm(const Vector& x, const Vector& y, const Vector& z) {
    double norm = 0.0;
    for (const Vector* v : {&x, &y, &z}) {
      if (v->size() > 0) {
        norm = std::max(norm, v->template lpNorm<Eigen::Infinity>());
      }
    }
    return norm;
  }

  // Of [P + x_reg, A', G'; A, -delta, 0; G, 0, -z_reg] (x, y, z) = rhs.
  double Residual(const Data& data, const Vector& rhs_x, const Vector& rhs_y,
                  const Vector& rhs_z, const Vector& x, const Vector& y,
                  const Vector& z) {
    error_x_.resize(x.size());
    error_y_.resize(y.size());
    error_z_.resize(z.size());
    work_.resize(x.size());
    solver_->eval_P_x(data, 1.0, x, error_x_);
    error_x_ += x_reg_.cwiseProduct(x) - rhs_x;
    solver_->eval_A_xn_and_AT_xt(data, 1.0, 1.0, x, y, error_y_, work_);
    error_x_ += work_;
    error_y_ -= delta_ * y + rhs_y;
    solver_->eval_G_xn_and_GT_xt(data, 1.0, 1.0, x, z, error_z_, work_);
    error_x_ += work_;
    error_z_ -= z_reg_.cwiseProduct(z) + rhs_z;
    return Norm(error_x_, error_y_, error_z_);
  }

  std::unique_ptr<Base> solver_;
  SolveState* state_;
  // The last factorization, while not refining.
  double delta_ = 0.0;
  Vector x_reg_;
  Vector z_reg_;
  Vector error_x_;
  Vector error_y_;
  Vector error_z_;
  Vector work_;
};

template <typename Solver, int kMatrixType>
class WatchedSolver final : public Solver {
 public:
  // After setup, which makes the linear solver.
  void Watch(SolveState* state) {
    auto& solver = Access::Get(this->m_kkt_system);
    solver =
        std::make_unique<WatchedKkt<kMatrixType>>(std::move(solver), state);
  }

 private:
  using System = piqp::KKTSystem<double, int, kMatrixType>;
  struct Access : System {
    static auto& Get(System& system) { return system.*(&Access::kkt_solver); }
  };
};
using DenseSolver = WatchedSolver<piqp::DenseSolver<double>, piqp::PIQP_DENSE>;
using SparseSolver =
    WatchedSolver<piqp::SparseSolver<double>, piqp::PIQP_SPARSE>;

// Equal bounds make rows of A x = b, and other rows G. Rows without any finite
// bound are left out: PIQP warns about them on the console. If they lose their
// bounds later, they become 0 x = 0, to keep the structure. A soft row gets two
// variables at the end of x: a' d - above + below.
//
// The first QP after Setup() or Reset() decides this. PIQP starts anew there,
// or rounding would depend on the QPs of earlier solves.
class PiqpBackend final : public QpBackend {
 public:
  absl::Status Setup(const QpProblem&) override {
    Reset();
    return absl::OkStatus();
  }
  void Reset() override {
    has_structure_ = false;
    dense_.reset();
    sparse_.reset();
  }

  void Solve(const QpProblem& qp, double tolerance, const QpResult*,
             QpResult* result) override {
    if (!has_structure_ || HasNewStructure(qp)) SetStructure(qp);
    state_ = {.qp = &qp};
    if (is_dense_) {
      Run(dense_, qp, tolerance, result);
    } else {
      Run(sparse_, qp, tolerance, result);
    }
  }

 private:
  using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
  using Triplets = std::vector<Eigen::Triplet<double>>;

  static bool IsFree(const QpProblem& qp, Index i) {
    return qp.row_lower[i] <= -kNoLimit && qp.row_upper[i] >= kNoLimit;
  }

  void SetStructure(const QpProblem& qp) {
    Reset();
    has_structure_ = true;
    n_ = qp.a->cols();
    const Index m = qp.a->rows();
    place_.resize(m);
    is_equality_.resize(m);
    soft_.clear();
    num_equalities_ = num_inequalities_ = 0;
    for (Index i = 0; i < m; ++i) {
      is_equality_[i] = qp.row_lower[i] == qp.row_upper[i];
      place_[i] = -1;
      if (IsFree(qp, i)) continue;
      place_[i] = is_equality_[i] ? num_equalities_++ : num_inequalities_++;
      if (qp.is_soft(i)) soft_.push_back(i);
    }
    total_ = n_ + 2 * static_cast<Index>(soft_.size());
    is_dense_ =
        qp.a->is_dense() && (qp.hessian == nullptr || qp.hessian->is_dense());
  }

  // Rounding far from a solution can make different bounds equal for a while.
  bool HasNewStructure(const QpProblem& qp) const {
    for (Index i = 0; i < qp.a->rows(); ++i) {
      if (IsFree(qp, i)) continue;
      if (place_[i] < 0 ||
          is_equality_[i] != (qp.row_lower[i] == qp.row_upper[i])) {
        return true;
      }
    }
    return false;
  }

  // Entries keep their place even if they are zero, so the pattern is fixed.
  void Load(const QpProblem& qp, Sparse& p, Sparse& a, Sparse& g) const {
    Triplets hessian, equalities, inequalities;
    for (Index j = 0; j < n_; ++j) hessian.emplace_back(j, j, qp.diagonal[j]);
    if (qp.hessian != nullptr) {
      ForEachEntry(*qp.hessian, [&](Index i, Index j, double value) {
        hessian.emplace_back(j, i, value);  // The upper triangle.
      });
    }
    ForEachEntry(*qp.a, [&](Index i, Index j, double value) {
      if (place_[i] < 0) return;
      if (IsFree(qp, i)) value = 0.0;
      (is_equality_[i] ? equalities : inequalities)
          .emplace_back(place_[i], j, value);
    });
    for (size_t k = 0; k < soft_.size(); ++k) {
      const Index i = soft_[k];
      Triplets& rows = is_equality_[i] ? equalities : inequalities;
      rows.emplace_back(place_[i], n_ + 2 * k, -1.0);
      rows.emplace_back(place_[i], n_ + 2 * k + 1, 1.0);
    }
    p.resize(total_, total_);
    a.resize(num_equalities_, total_);
    g.resize(num_inequalities_, total_);
    p.setFromTriplets(hessian.begin(), hessian.end());
    a.setFromTriplets(equalities.begin(), equalities.end());
    g.setFromTriplets(inequalities.begin(), inequalities.end());
  }
  void Load(const QpProblem& qp, Eigen::MatrixXd& p, Eigen::MatrixXd& a,
            Eigen::MatrixXd& g) const {
    p.setZero(total_, total_);
    a.setZero(num_equalities_, total_);
    g.setZero(num_inequalities_, total_);
    if (qp.hessian != nullptr) p.topLeftCorner(n_, n_) = qp.hessian->ToDense();
    p.diagonal().head(n_) += qp.diagonal;
    ForEachEntry(*qp.a, [&](Index i, Index j, double value) {
      if (place_[i] < 0) return;
      if (IsFree(qp, i)) value = 0.0;
      (is_equality_[i] ? a : g)(place_[i], j) += value;
    });
    for (size_t k = 0; k < soft_.size(); ++k) {
      const Index i = soft_[k];
      Eigen::MatrixXd& rows = is_equality_[i] ? a : g;
      rows(place_[i], n_ + 2 * k) = -1.0;
      rows(place_[i], n_ + 2 * k + 1) = 1.0;
    }
  }

  template <typename Solver>
  void Run(std::unique_ptr<Solver>& solver, const QpProblem& qp,
           double tolerance, QpResult* result) {
    using Matrix = std::conditional_t<std::is_same_v<Solver, DenseSolver>,
                                      Eigen::MatrixXd, Sparse>;
    Eigen::VectorXd c = Eigen::VectorXd::Zero(total_);
    Eigen::VectorXd lower = c, upper = c;
    c.head(n_) = qp.gradient;
    lower.head(n_) = WithoutHugeLimits(qp.lower);
    upper.head(n_) = WithoutHugeLimits(qp.upper);
    const Eigen::VectorXd row_lower = WithoutHugeLimits(qp.row_lower);
    const Eigen::VectorXd row_upper = WithoutHugeLimits(qp.row_upper);
    for (size_t k = 0; k < 2 * soft_.size(); ++k) {
      c[n_ + k] = qp.row_weight[soft_[k / 2]];
      upper[n_ + k] = kInfinity;
    }
    Eigen::VectorXd b(num_equalities_), low(num_inequalities_),
        high(num_inequalities_);
    for (size_t i = 0; i < place_.size(); ++i) {
      if (place_[i] < 0) continue;
      if (is_equality_[i]) {
        b[place_[i]] = IsFree(qp, i) ? 0.0 : qp.row_lower[i];
      } else {
        low[place_[i]] = row_lower[i];
        high[place_[i]] = row_upper[i];
      }
    }
    if (solver != nullptr && qp.same_matrices) {
      solver->update(piqp::nullopt, c, piqp::nullopt, b, piqp::nullopt, low,
                     high, lower, upper);
    } else {
      Matrix p, a, g;
      Load(qp, p, a, g);
      if (solver == nullptr) {
        solver = std::make_unique<Solver>();
        if constexpr (!std::is_same_v<Matrix, Eigen::MatrixXd>) {
          solver->settings().kkt_solver = piqp::KKTSolver::sparse_ldlt;
        }
        solver->settings().eps_abs = tolerance;
        solver->settings().eps_rel = 0.0;
        solver->settings().eps_duality_gap_abs = tolerance;
        // The gap is a difference of terms as large as the objective.
        solver->settings().eps_duality_gap_rel = 1e-2 * tolerance;
        // With soft rows only, there always is a solution. The two multipliers
        // of a fixed variable can grow together, and next to them PIQP takes
        // anything for a proof of the opposite: `opf_case20758_epigrids__sad`.
        // Its tolerance may not be 0.
        if (num_equalities_ + num_inequalities_ ==
            static_cast<Index>(soft_.size())) {
          solver->settings().eps_primal_inf =
              std::numeric_limits<double>::min();
        }
        solver->setup(p, c, a, b, g, low, high, lower, upper);
        solver->Watch(&state_);
      } else {
        solver->update(p, c, a, b, g, low, high, lower, upper);
      }
    }
    const piqp::Status status = solver->solve();
    const auto& found = solver->result();
    result->iterations = static_cast<int>(found.info.iter);
    result->d = found.x.head(n_);
    result->z = (found.z_bu - found.z_bl).head(n_);
    result->y.setZero(static_cast<Index>(place_.size()));
    for (size_t i = 0; i < place_.size(); ++i) {
      const Index k = place_[i];
      if (k < 0 || IsFree(qp, static_cast<Index>(i))) continue;
      result->y[i] = is_equality_[i] ? found.y[k] : found.z_u[k] - found.z_l[k];
    }
    switch (status) {
      case piqp::PIQP_SOLVED:
        result->status = QpStatus::kSolved;
        break;
      case piqp::PIQP_PRIMAL_INFEASIBLE:
        result->status = QpStatus::kInfeasible;
        break;
      case piqp::PIQP_DUAL_INFEASIBLE:
        result->status = QpStatus::kUnbounded;
        break;
      case piqp::PIQP_MAX_ITER_REACHED:
        result->status = QpStatus::kIterationLimit;
        break;
      default:
        result->status = QpStatus::kFailed;
        if (qp.is_late()) result->status = QpStatus::kTimeLimit;
    }
  }

  bool has_structure_ = false;
  Index n_ = 0;
  Index total_ = 0;
  Index num_equalities_ = 0;
  Index num_inequalities_ = 0;
  std::vector<unsigned char> is_equality_;
  std::vector<Index> place_;  // Of a row, among those of its kind.
  std::vector<Index> soft_;
  bool is_dense_ = false;
  SolveState state_;
  std::unique_ptr<DenseSolver> dense_;
  std::unique_ptr<SparseSolver> sparse_;
};

}  // namespace

std::unique_ptr<QpBackend> MakePiqp() {
  return std::make_unique<PiqpBackend>();
}

}  // namespace slop
