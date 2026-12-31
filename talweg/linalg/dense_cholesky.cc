// Dense Cholesky of H + J' D^-1 J.

#include <memory>

#include "talweg/core/lapack.h"
#include "talweg/linalg/dense_kkt.h"
#include "talweg/linalg/solvers.h"
#include "talweg/linalg/tiny_pivots.h"

namespace talweg {
namespace {

class DenseCholesky final : public KktSolver {
 public:
  absl::Status Analyze(const KktSystem& system) override {
    kkt_.Analyze(system);
    scale_.resize(system.num_steps());
    pivots_.resize(system.num_steps());
    return absl::OkStatus();
  }
  bool supports_low_rank() const override { return true; }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    factored_ = false;
    if (HasExactRow(system)) return {FactorStatus::kSingular, std::nullopt};
    if (!kkt_.Build(system)) return {FactorStatus::kFailed, std::nullopt};
    const FactorResult indefinite = {FactorStatus::kWrongInertia, std::nullopt};
    const Index size = kkt_.size();
    if (size > 0) {
      auto k = kkt_.matrix();
      auto scale = scale_.head(size);
      if (k.diagonal().minCoeff() <= 0.0) return indefinite;
      for (Index j = 0; j < size; ++j) {
        scale[j] = FloorPowerOfTwo(1.0 / std::sqrt(k(j, j)));
      }
      for (Index j = 0; j < size; ++j) {
        k.col(j).tail(size - j).array() *=
            scale[j] * scale.tail(size - j).array();
      }
      if (lapack::CholeskyFactor(size, k.data(), size) != 0) return indefinite;
      pivots_ = k.diagonal().cwiseAbs2();
      if (!PivotsAreCertain(system, pivots_,
                            [&](Index j) -> const Eigen::VectorXd& {
                              return Direction(j);
                            })) {
        return indefinite;
      }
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
    kkt_.Reduce(rhs, reduced_);
    const Index n = kkt_.size();
    if (n > 0 && rhs.cols() > 0) {
      const auto scale = scale_.head(n).asDiagonal();
      reduced_ = scale * reduced_;
      lapack::CholeskySolve(n, rhs.cols(), kkt_.data(), n, reduced_.data(), n);
      reduced_ = scale * reduced_;
    }
    kkt_.Expand(reduced_, rhs);
  }

 private:
  // See PivotsAreCertain. For K = L L' with pivots l_jj^2, it is l_jj L^-T e_j.
  const Eigen::VectorXd& Direction(Index j) {
    const Index size = kkt_.size();
    column_.setZero(size);
    column_[j] = kkt_.matrix()(j, j);
    lapack::SolveLowerTransposed(/*unit_diagonal=*/false, j + 1, kkt_.data(),
                                 size, column_.data());
    direction_.setZero(scale_.size());
    for (Index a = 0; a < size; ++a) {
      direction_[kkt_.variable(a)] = scale_[a] * column_[a];
    }
    return direction_;
  }

  DenseKkt kkt_{DenseKkt::Folding::kAlways};
  bool factored_ = false;
  Eigen::VectorXd scale_;
  Eigen::VectorXd pivots_;
  Eigen::VectorXd column_;
  Eigen::VectorXd direction_;
  Eigen::MatrixXd reduced_;
};

}  // namespace

std::unique_ptr<KktSolver> MakeDenseCholesky() {
  return std::make_unique<DenseCholesky>();
}

}  // namespace talweg
