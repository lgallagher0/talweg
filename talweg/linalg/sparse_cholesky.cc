// Sparse Cholesky for the condensed system, with the factors of QDLDL.

#include <algorithm>
#include <memory>

#include "talweg/linalg/qdldl_factors.h"
#include "talweg/linalg/solvers.h"
#include "talweg/linalg/sparse_kkt.h"
#include "talweg/linalg/tiny_pivots.h"

namespace talweg {
namespace {

class SparseCholesky final : public KktSolver {
 public:
  absl::Status Analyze(const KktSystem& system) override {
    if (absl::Status status = kkt_.Analyze(system); !status.ok()) return status;
    scale_.setOnes(system.num_steps());
    direction_.setZero(system.num_steps());
    return factors_.Analyze(kkt_.pattern());
  }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    factored_ = false;
    if (HasExactRow(system)) return {FactorStatus::kSingular, std::nullopt};
    if (!kkt_.Build(system)) return {FactorStatus::kFailed, std::nullopt};
    const FactorResult indefinite = {FactorStatus::kWrongInertia, std::nullopt};
    const SymmetricPattern& pattern = kkt_.pattern();
    Eigen::VectorXd& values = kkt_.values();
    for (int j = 0; j < pattern.size(); ++j) {
      const double diagonal = values[pattern.col_start[j]];
      if (diagonal <= 0.0) return indefinite;
      scale_[j] = FloorPowerOfTwo(1.0 / std::sqrt(diagonal));
    }
    ApplyScale(pattern, scale_, &values);
    if (!factors_.Factor(values)) return indefinite;
    if (!PivotsAreCertain(system, factors_.d(),
                          [&](Index j) -> const Eigen::VectorXd& {
                            factors_.PivotDirection(j, &direction_);
                            direction_.array() *= scale_.array();
                            for (Index i = 0; i < scale_.size(); ++i) {
                              if (system.is_pinned(i)) direction_[i] = 0.0;
                            }
                            return direction_;
                          })) {
      return indefinite;
    }
    factored_ = true;
    return {FactorStatus::kOk, Inertia{.positive = system.num_steps(),
                                       .negative = system.num_rows()}};
  }

  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    if (!factored_) {  // Useless, as the status said, but defined.
      rhs.setZero();
      return;
    }
    kkt_.Reduce(rhs);
    auto dx = rhs.topRows(scale_.size());
    dx = scale_.asDiagonal() * dx;
    factors_.Solve(dx);
    dx = scale_.asDiagonal() * dx;
    kkt_.Expand(rhs);
  }

 private:
  CondensedKkt kkt_;
  QdldlFactors factors_;
  Eigen::VectorXd direction_;
  bool factored_ = false;
  Eigen::VectorXd scale_;
};

}  // namespace

std::unique_ptr<KktSolver> MakeSparseCholesky() {
  return std::make_unique<SparseCholesky>();
}

}  // namespace talweg
