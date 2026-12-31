#include <cmath>
#include <memory>

#include "Eigen/Eigenvalues"
#include "absl/status/status.h"
#include "talweg/linalg/kkt.h"

namespace talweg {
namespace {

class ReferenceKktSolver final : public KktSolver {
 public:
  absl::Status Analyze(const KktSystem&) override { return absl::OkStatus(); }
  bool supports_low_rank() const override { return true; }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    const Index n = system.num_steps();
    const Index m = system.num_rows();
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(n + m, n + m);
    if (system.hessian != nullptr) {
      k.topLeftCorner(n, n) = system.hessian->ToDense();
    }
    if (system.low_rank != nullptr) {
      const LowRankUpdate& update = *system.low_rank;
      k.topLeftCorner(n, n) +=
          update.u * update.sigma.asDiagonal() * update.u.transpose();
    }
    k.topLeftCorner(n, n).diagonal() += system.diagonal;
    k.bottomLeftCorner(m, n) = system.jacobian->ToDense();
    k.topRightCorner(n, m) = k.bottomLeftCorner(m, n).transpose();
    k.bottomRightCorner(m, m).diagonal() = -system.d;

    for (Index j = 0; j < n; ++j) {
      if (system.is_pinned(j)) SetIdentity(k, j, 1.0);
    }
    for (Index i = 0; i < m; ++i) {
      if (system.kinds[i] == RowKind::kInactive) SetIdentity(k, n + i, -1.0);
      if (system.kinds[i] == RowKind::kExact) {
        k(n + i, n + i) -= system.dual_regularization;
      }
    }
    if (!k.allFinite()) return {FactorStatus::kFailed, std::nullopt};

    // Scaling by S K S keeps the inertia and makes small eigenvalues of a
    // badly scaled matrix stand out from roundoff.
    scale_ = Eigen::VectorXd::Ones(n + m);
    for (int pass = 0; pass < 10; ++pass) {
      for (Index i = 0; i < n + m; ++i) {
        const double size = k.row(i).cwiseAbs().maxCoeff();
        if (size == 0.0) continue;
        const double s = 1.0 / std::sqrt(size);
        k.row(i) *= s;
        k.col(i) *= s;
        scale_[i] *= s;
      }
    }

    eigen_.compute(k);
    if (eigen_.info() != Eigen::Success) {
      return {FactorStatus::kFailed, std::nullopt};
    }
    const Eigen::VectorXd& values = eigen_.eigenvalues();
    const double threshold = n + m == 0 ? 0.0
                                        : 1e-15 * static_cast<double>(n + m) *
                                              values.cwiseAbs().maxCoeff();
    inverse_ = Eigen::VectorXd::Zero(n + m);
    Inertia inertia;
    for (Index i = 0; i < n + m; ++i) {
      if (std::abs(values[i]) <= threshold) {
        ++inertia.zero;
        continue;
      }
      ++(values[i] > 0.0 ? inertia.positive : inertia.negative);
      inverse_[i] = 1.0 / values[i];
    }
    return {ClassifyInertia(inertia, n, m), inertia};
  }

  // Leaves out the directions with zero eigenvalues.
  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    const Eigen::MatrixXd& q = eigen_.eigenvectors();
    rhs = scale_.asDiagonal() * rhs;
    rhs = q * (inverse_.asDiagonal() * (q.transpose() * rhs)).eval();
    rhs = scale_.asDiagonal() * rhs;
  }

 private:
  static void SetIdentity(Eigen::MatrixXd& k, Index i, double value) {
    k.row(i).setZero();
    k.col(i).setZero();
    k(i, i) = value;
  }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen_;
  Eigen::VectorXd scale_;
  Eigen::VectorXd inverse_;
};

}  // namespace

std::unique_ptr<KktSolver> MakeReferenceKktSolver() {
  return std::make_unique<ReferenceKktSolver>();
}

}  // namespace talweg
