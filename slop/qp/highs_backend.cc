// HiGHS: a simplex method for LPs, restarted from the last basis.

#include "slop/qp/backends.h"

#ifndef SLOP_HIGHS

namespace slop {

std::unique_ptr<QpBackend> MakeHighs() { return nullptr; }

}  // namespace slop

#else

#include <algorithm>
#include <memory>
#include <vector>

#include "Highs.h"

namespace slop {
namespace {

// A soft row gets two columns after those of d, as in PIQP.
class HighsBackend final : public QpBackend {
 public:
  absl::Status Setup(const QpProblem& qp) override {
    if (qp.hessian != nullptr) {
      return absl::InvalidArgumentError("HiGHS is only used for LPs");
    }
    n_ = qp.a->cols();
    soft_.clear();
    for (Index i = 0; i < qp.a->rows(); ++i) {
      if (qp.is_soft(i)) soft_.push_back(i);
    }
    highs_.setOptionValue("output_flag", false);
    highs_.setOptionValue("threads", 1);
    // Presolve would hide which of infeasible and unbounded a problem is, and
    // is off anyway once there is a basis.
    highs_.setOptionValue("presolve", "off");
    return absl::OkStatus();
  }

  void Reset() override {
    has_basis_ = false;
    highs_.clearSolver();
  }

  void Solve(const QpProblem& qp, double tolerance, const QpResult*,
             QpResult* result) override {
    eigen_assert((qp.diagonal.array() == 0.0).all());
    const Index m = qp.a->rows();
    const Index total = n_ + 2 * static_cast<Index>(soft_.size());
    HighsLp lp;
    lp.num_col_ = static_cast<HighsInt>(total);
    lp.num_row_ = static_cast<HighsInt>(m);
    lp.col_cost_.assign(qp.gradient.begin(), qp.gradient.end());
    lp.col_lower_.assign(qp.lower.begin(), qp.lower.end());
    lp.col_upper_.assign(qp.upper.begin(), qp.upper.end());
    lp.row_lower_.assign(qp.row_lower.begin(), qp.row_lower.end());
    lp.row_upper_.assign(qp.row_upper.begin(), qp.row_upper.end());
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_.assign(1, 0);
    const auto end_column = [&lp] {
      lp.a_matrix_.start_.push_back(
          static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    };
    const auto add = [&lp](Index row, double value) {
      if (value == 0.0) return;
      lp.a_matrix_.index_.push_back(static_cast<HighsInt>(row));
      lp.a_matrix_.value_.push_back(value);
    };
    for (Index j = 0; j < n_; ++j) {
      if (qp.a->is_dense()) {
        for (Index i = 0; i < m; ++i) add(i, qp.a->dense()(i, j));
      } else {
        const SparseIndex& index = qp.a->index();
        for (Index p = index.col_start[j]; p < index.col_start[j + 1];) {
          const Index row = index.row[p];
          double sum = 0.0;
          for (; p < index.col_start[j + 1] && index.row[p] == row; ++p) {
            sum += qp.a->values()[index.position[p]];
          }
          add(row, sum);
        }
      }
      end_column();
    }
    for (Index i : soft_) {
      for (const double sign : {-1.0, 1.0}) {
        lp.col_cost_.push_back(qp.row_weight[i]);
        lp.col_lower_.push_back(0.0);
        lp.col_upper_.push_back(kInfinity);
        add(i, sign);
        end_column();
      }
    }
    const double feasibility = std::clamp(tolerance, 1e-10, 1e-7);
    highs_.setOptionValue("primal_feasibility_tolerance", feasibility);
    highs_.setOptionValue("dual_feasibility_tolerance", feasibility);
    const bool had_basis = has_basis_;
    if (highs_.passModel(std::move(lp)) == HighsStatus::kError) {
      result->status = QpStatus::kFailed;
      return;
    }
    if (had_basis) highs_.setBasis(basis_);
    // HiGHS counts from its first run.
    highs_.setOptionValue(
        "time_limit", highs_.getRunTime() + std::max(0.0, qp.SecondsLeft()));
    highs_.run();
    if (had_basis && !qp.is_late() &&
        highs_.getModelStatus() != HighsModelStatus::kOptimal) {
      highs_.clearSolver();  // Do not trust a verdict from an old basis.
      highs_.run();
    }
    result->iterations = highs_.getInfo().simplex_iteration_count;
    const HighsSolution& found = highs_.getSolution();
    result->d.setZero(n_);
    result->z.setZero(n_);
    result->y.setZero(m);
    if (found.value_valid) {
      for (Index j = 0; j < n_; ++j) result->d[j] = found.col_value[j];
    }
    if (found.dual_valid) {
      for (Index j = 0; j < n_; ++j) result->z[j] = -found.col_dual[j];
      for (Index i = 0; i < m; ++i) result->y[i] = -found.row_dual[i];
    }
    has_basis_ = false;
    switch (highs_.getModelStatus()) {
      case HighsModelStatus::kOptimal:
      case HighsModelStatus::kModelEmpty:
        result->status = QpStatus::kSolved;
        basis_ = highs_.getBasis();
        has_basis_ = basis_.valid;
        break;
      case HighsModelStatus::kInfeasible:
        result->status = QpStatus::kInfeasible;
        break;
      case HighsModelStatus::kUnbounded:
        result->status = QpStatus::kUnbounded;
        break;
      case HighsModelStatus::kTimeLimit:
        result->status = QpStatus::kTimeLimit;
        break;
      case HighsModelStatus::kIterationLimit:
        result->status = QpStatus::kIterationLimit;
        break;
      default:
        result->status = QpStatus::kFailed;
    }
  }

 private:
  Index n_ = 0;
  std::vector<Index> soft_;
  Highs highs_;
  HighsBasis basis_;
  bool has_basis_ = false;
};

}  // namespace

std::unique_ptr<QpBackend> MakeHighs() {
  return std::make_unique<HighsBackend>();
}

}  // namespace slop

#endif  // SLOP_HIGHS
