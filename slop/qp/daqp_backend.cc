// DAQP: a dual active-set method for small, dense, strictly convex QPs.

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "daqp/api.h"
#include "daqp/utils.h"
#include "slop/qp/backends.h"

namespace slop {
namespace {

// DAQP adds s^2 / (2 * this) to the cost of a soft row violated by s.
constexpr double kSoftness = 1e9;

class DaqpBackend final : public QpBackend {
 public:
  ~DaqpBackend() override { Free(); }

  absl::Status Setup(const QpProblem& qp) override {
    n_ = static_cast<int>(qp.a->cols());
    m_ = static_cast<int>(qp.a->rows());
    lower_.resize(n_ + m_);
    upper_.resize(n_ + m_);
    x_.resize(n_);
    multipliers_.resize(n_ + m_);
    sense_.resize(n_ + m_);
    return absl::OkStatus();
  }

  void Solve(const QpProblem& qp, double tolerance, const QpResult* warm_start,
             QpResult* result) override {
    lower_ << qp.lower.cwiseMax(-DAQP_INF), qp.row_lower.cwiseMax(-DAQP_INF);
    upper_ << qp.upper.cwiseMin(DAQP_INF), qp.row_upper.cwiseMin(DAQP_INF);
    gradient_ = qp.gradient;
    int flag = DAQP_EXIT_CYCLE;
    const bool reuse = is_set_up_ && qp.same_matrices;
    int iterations = 0;
    if (reuse) {
      flag = daqp_update_ldp(DAQP_UPDATE_v | DAQP_UPDATE_d, &work_, &problem_);
      if (flag >= 0) flag = Run(qp, &iterations);
    } else {
      hessian_.setZero(n_, n_);
      if (qp.hessian != nullptr) hessian_ = qp.hessian->ToDense();
      hessian_.diagonal() += qp.diagonal;
      rows_ = qp.a->ToDense();
      if (warm_start != nullptr && warm_start->z.size() == n_ &&
          warm_start->y.size() == m_) {
        flag = Start(qp, tolerance, warm_start);
        if (flag >= 0) flag = Run(qp, &iterations);
      }
    }
    // A bad working set can lead DAQP astray, so only believe failures of a
    // cold start.
    if (flag != DAQP_EXIT_OPTIMAL && flag != DAQP_EXIT_SOFT_OPTIMAL &&
        flag != DAQP_EXIT_TIMELIMIT) {
      flag = Start(qp, tolerance, nullptr);
      if (flag >= 0) flag = Run(qp, &iterations);
    }
    result->iterations = iterations;
    result->d = x_;
    result->z = multipliers_.head(n_);
    result->y = multipliers_.tail(m_);
    if (qp.row_weight.size() > 0) {
      result->y =
          result->y.cwiseMin(qp.row_weight).cwiseMax(-qp.row_weight).eval();
    }
    switch (flag) {
      case DAQP_EXIT_OPTIMAL:
      case DAQP_EXIT_SOFT_OPTIMAL:
        result->status = QpStatus::kSolved;
        break;
      case DAQP_EXIT_INFEASIBLE:
      case DAQP_EXIT_OVERDETERMINED_INITIAL:
        result->status = QpStatus::kInfeasible;
        break;
      case DAQP_EXIT_UNBOUNDED:
        result->status = QpStatus::kUnbounded;
        break;
      case DAQP_EXIT_TIMELIMIT:
        result->status = QpStatus::kTimeLimit;
        break;
      case DAQP_EXIT_ITERLIMIT:
      case DAQP_EXIT_OPTIMAL_INEXACT:
        result->status = QpStatus::kIterationLimit;
        break;
      default:
        result->status = QpStatus::kFailed;
    }
    if (result->status != QpStatus::kInfeasible && !x_.allFinite()) {
      result->status = QpStatus::kFailed;
    }
  }

 private:
  void Free() {
    if (!is_set_up_) return;
    free_daqp_workspace(&work_);
    free_daqp_ldp(&work_);
    is_set_up_ = false;
  }

  // Loads the problem. The active constraints of `warm_start`, if any, are the
  // first working set.
  int Start(const QpProblem& qp, double tolerance, const QpResult* warm_start) {
    Free();
    for (int i = 0; i < n_ + m_; ++i) {
      int& sense = sense_[i];
      sense = 0;
      const bool is_row = i >= n_;
      if (is_row && qp.is_soft(i - n_)) sense |= DAQP_SOFT;
      if (lower_[i] == upper_[i] && (sense & DAQP_SOFT) == 0) {
        sense |= DAQP_ACTIVE | DAQP_IMMUTABLE;
      } else if (warm_start != nullptr && (sense & DAQP_SOFT) == 0) {
        const double y = is_row ? warm_start->y[i - n_] : warm_start->z[i];
        if (y > 0.0 && upper_[i] < DAQP_INF) sense |= DAQP_ACTIVE;
        if (y < 0.0 && lower_[i] > -DAQP_INF) {
          sense |= DAQP_ACTIVE | DAQP_LOWER;
        }
      }
    }
    problem_ = {};
    problem_.n = n_;
    problem_.m = n_ + m_;
    problem_.ms = n_;
    problem_.H = hessian_.data();
    problem_.f = gradient_.data();
    problem_.A = rows_.data();
    problem_.bupper = upper_.data();
    problem_.blower = lower_.data();
    problem_.sense = sense_.data();
    work_ = {};
    const int flag = setup_daqp(&problem_, &work_, nullptr);
    if (flag < 0) return flag;
    is_set_up_ = true;
    work_.settings->primal_tol = std::min(tolerance, 1e-6);
    work_.settings->eq_reduction = DAQP_EQ_REDUCTION_OFF;
    if (qp.row_weight.size() > 0) {
      Eigen::VectorXd weight = Eigen::VectorXd::Zero(n_ + m_);
      Eigen::VectorXd softness = weight;
      for (int i = 0; i < m_; ++i) {
        if (!qp.is_soft(i)) continue;
        weight[n_ + i] = qp.row_weight[i];
        softness[n_ + i] = kSoftness;
      }
      if (!daqp_set_soft_weights(&work_, softness.data(), softness.data(),
                                 weight.data(), weight.data())) {
        return DAQP_EXIT_UNSUPPORTED;
      }
    }
    return flag;
  }

  int Run(const QpProblem& qp, int* iterations) {
    const double seconds = qp.SecondsLeft();
    if (seconds <= 0.0) return DAQP_EXIT_TIMELIMIT;
    work_.settings->time_limit = seconds < 1e9 ? seconds : 0.0;  // 0: none.
    // DAQP sets them only if it succeeds.
    multipliers_.setZero();
    DAQPResult result = {};
    result.x = x_.data();
    result.lam = multipliers_.data();
    daqp_solve(&result, &work_);
    *iterations += result.iter;
    return result.exitflag;
  }

  int n_ = 0;
  int m_ = 0;
  using RowMajor =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  RowMajor hessian_;
  RowMajor rows_;
  Eigen::VectorXd gradient_;
  Eigen::VectorXd lower_;  // Variables, then rows.
  Eigen::VectorXd upper_;
  std::vector<int> sense_;
  Eigen::VectorXd x_;
  Eigen::VectorXd multipliers_;
  DAQPProblem problem_ = {};
  DAQPWorkspace work_ = {};
  bool is_set_up_ = false;
};

}  // namespace

std::unique_ptr<QpBackend> MakeDaqp() {
  return std::make_unique<DaqpBackend>();
}

}  // namespace slop
