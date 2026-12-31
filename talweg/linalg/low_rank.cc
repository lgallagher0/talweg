#include <cmath>
#include <memory>
#include <utility>

#include "talweg/linalg/backends.h"
#include "talweg/linalg/solvers.h"

namespace talweg {
namespace {

// With K the matrix without low_rank, and U extended by zeros for the rows, the
// Sherman-Morrison-Woodbury formula gives
//
//   (K + U S U')^-1 = K^-1 - W R M^-1 R W',   W = K^-1 U,  R = |S|^1/2,
//                                             M = sign(S) + R U' W R.
//
// Eliminating either block of [K, U R; R U', -sign(S)] gives the inertia:
//
//   inertia(K + U S U') = inertia(K) + inertia(-M) - inertia(-sign(S)).
class LowRankSolver final : public KktSolver {
 public:
  explicit LowRankSolver(std::unique_ptr<KktSolver> inner)
      : inner_(std::move(inner)), small_(MakeDenseLdl()) {
    // This class refines the whole. The inner solutions only need a little, to
    // remove the inner solver's own regularization.
    inner_->set_refinement({.max_refinements = 2, .tolerance = 1e-13});
  }

  absl::Status Analyze(const KktSystem& system) override {
    CopyWithoutLowRank(system);
    rank_ = -1;
    return inner_->Analyze(base_);
  }
  bool supports_low_rank() const override { return true; }
  const FeedbackGains* gains() const override {
    return rank_ > 0 ? nullptr : inner_->gains();
  }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    CopyWithoutLowRank(system);
    FactorResult result = inner_->Factor(base_);
    const int rank = FillColumns(system);
    if (rank == 0 || result.status == FactorStatus::kFailed) return result;
    // An inner solver that stopped at a negative pivot has no factors.
    if (result.status == FactorStatus::kSingular ||
        (result.status == FactorStatus::kWrongInertia &&
         !result.inertia.has_value())) {
      return result;
    }

    const auto columns = columns_.leftCols(rank);
    inner_->Solve(columns, solved_.leftCols(rank));
    small_matrix_.dense().noalias() =
        columns.transpose() * solved_.leftCols(rank);
    Inertia inertia = result.inertia.value_or(
        Inertia{.positive = system.num_steps(), .negative = system.num_rows()});
    for (int c = 0; c < rank; ++c) {
      small_matrix_.dense()(c, c) += signs_[c];
      --(signs_[c] > 0.0 ? inertia.negative : inertia.positive);
    }
    const FactorResult small = small_->Factor(small_system_);
    if (!small.inertia.has_value()) {
      return {FactorStatus::kFailed, std::nullopt};
    }
    inertia.negative += small.inertia->positive;
    inertia.positive += small.inertia->negative;
    inertia.zero += small.inertia->zero;
    return {ClassifyInertia(inertia, system.num_steps(), system.num_rows()),
            inertia};
  }

  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    partial_.resize(rhs.rows(), rhs.cols());
    inner_->Solve(rhs, partial_);
    if (rank_ > 0) {
      small_rhs_.noalias() = columns_.leftCols(rank_).transpose() * partial_;
      small_solution_.resize(rank_, rhs.cols());
      small_->Solve(small_rhs_, small_solution_);
      partial_.noalias() -= solved_.leftCols(rank_) * small_solution_;
    }
    rhs = partial_;
  }

 private:
  void CopyWithoutLowRank(const KktSystem& system) {
    base_ = system;
    base_.low_rank = nullptr;
  }

  // Sets columns_ to U R, without columns where sigma is zero. Returns how many
  // there are.
  int FillColumns(const KktSystem& system) {
    int rank = 0;
    if (system.low_rank != nullptr) {
      const LowRankUpdate& update = *system.low_rank;
      const Index n = system.num_steps();
      if (columns_.cols() < update.sigma.size() ||
          columns_.rows() != n + system.num_rows()) {
        columns_.setZero(n + system.num_rows(), update.sigma.size());
        solved_.resize(columns_.rows(), columns_.cols());
        signs_.resize(update.sigma.size());
      }
      for (Index c = 0; c < update.sigma.size(); ++c) {
        if (update.sigma[c] == 0.0) continue;
        auto column = columns_.col(rank).head(n);
        column = std::sqrt(std::abs(update.sigma[c])) * update.u.col(c);
        for (Index j = 0; j < n; ++j) {
          if (system.is_pinned(j)) column[j] = 0.0;
        }
        signs_[rank++] = update.sigma[c] > 0.0 ? 1.0 : -1.0;
      }
    }
    if (rank != rank_) {
      rank_ = rank;
      small_matrix_ = StoredMatrix::Dense(rank, rank, /*symmetric=*/true);
      no_rows_ = StoredMatrix::Dense(0, rank);
      small_system_.hessian = &small_matrix_;
      small_system_.jacobian = &no_rows_;
      small_system_.Reset();
      small_->Analyze(small_system_).IgnoreError();  // Always succeeds.
    }
    return rank;
  }

  std::unique_ptr<KktSolver> inner_;
  KktSystem base_;
  int rank_ = -1;            // Number of columns in use.
  Eigen::MatrixXd columns_;  // U R, with zeros below.
  Eigen::MatrixXd solved_;   // W R.
  Eigen::VectorXd signs_;
  Eigen::MatrixXd partial_;
  Eigen::MatrixXd small_rhs_;
  Eigen::MatrixXd small_solution_;
  std::unique_ptr<KktSolver> small_;  // For M.
  StoredMatrix small_matrix_;
  StoredMatrix no_rows_;
  KktSystem small_system_;
};

}  // namespace

std::unique_ptr<KktSolver> WithLowRank(std::unique_ptr<KktSolver> solver) {
  if (solver == nullptr || solver->supports_low_rank()) return solver;
  return std::make_unique<LowRankSolver>(std::move(solver));
}

}  // namespace talweg
