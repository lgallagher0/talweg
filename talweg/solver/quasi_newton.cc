#include "talweg/solver/quasi_newton.h"

#include <algorithm>
#include <cmath>
#include <variant>
#include <vector>

#include "Eigen/Cholesky"
#include "Eigen/Eigenvalues"

namespace talweg {
namespace {

constexpr double kMinCurvatureShare = 0.2;  // Powell's.
constexpr double kMinSr1Angle = 1e-8;       // Nocedal and Wright (6.26).
constexpr double kMinReciprocalCondition = 1e-14;
constexpr double kMinScale = 1e-8;
constexpr double kMaxScale = 1e8;

// The multiple of the identity to start from, given the first step. Also used
// where it is not positive.
double StartingScale(const ConstVectorRef& s, const ConstVectorRef& y) {
  const double curvature = s.dot(y);
  const double scale = curvature > 1e-8 * s.norm() * y.norm()
                           ? y.squaredNorm() / curvature
                           : y.norm() / s.norm();
  return std::clamp(scale, kMinScale, kMaxScale);
}

bool Usable(const ConstVectorRef& s, const ConstVectorRef& y) {
  return s.norm() > 1e-150 && s.allFinite() && y.allFinite();
}

// Moves `y` towards bs = B s if the curvature is too small.
bool Damp(const ConstVectorRef& s, const ConstVectorRef& bs, VectorRef y) {
  const double old_curvature = s.dot(bs);
  const double curvature = s.dot(y);
  if (curvature >= kMinCurvatureShare * old_curvature) return false;
  const double theta =
      (1.0 - kMinCurvatureShare) * old_curvature / (old_curvature - curvature);
  y = theta * y + (1.0 - theta) * bs;
  return true;
}

// `is_new` if b is a multiple of the identity because it became singular.
SecantResult UpdateBfgs(const ConstVectorRef& s, const ConstVectorRef& y,
                        bool is_new, MatrixRef b) {
  auto matrix = b.dense();
  auto lower = matrix.selfadjointView<Eigen::Lower>();
  const Eigen::VectorXd bs = lower * s;
  const double old_curvature = s.dot(bs);
  Eigen::VectorXd new_y = y;
  const bool damped = Damp(s, bs, new_y);
  const double curvature = s.dot(new_y);
  lower.rankUpdate(bs, -1.0 / old_curvature);
  lower.rankUpdate(new_y, 1.0 / curvature);
  if (curvature >= old_curvature) return SecantResult::kUpdated;
  // The determinant changes by curvature / old_curvature. Many cuts in a row,
  // as with an indefinite Hessian, make b singular. Then start again.
  // Judged with every variable scaled to curvature 1, or bad units would look
  // like a singular matrix.
  const Eigen::VectorXd scale = matrix.diagonal().cwiseSqrt().cwiseInverse();
  const Eigen::LLT<Eigen::MatrixXd> cholesky(scale.asDiagonal() * matrix *
                                             scale.asDiagonal());
  if (!scale.allFinite() || cholesky.info() != Eigen::Success ||
      cholesky.rcond() < kMinReciprocalCondition) {
    matrix.setZero();
    matrix.diagonal().setConstant(StartingScale(s, y));
    // A stage that hardly moved can have a gradient that did, because of its
    // neighbor. That alone makes b singular too.
    return is_new ? SecantResult::kSkipped : UpdateBfgs(s, y, true, b);
  }
  return damped ? SecantResult::kDamped : SecantResult::kUpdated;
}

// Collects s and y around a move. Both gradients use the multipliers of the new
// point, as they enter the Hessian there.
class SecantModel : public HessianModel {
 public:
  explicit SecantModel(const Evaluator& evaluator) {
    const ProblemInfo& info = evaluator.info();
    step_.setZero(info.num_steps);
    change_.setZero(info.num_steps);
    weights_.setZero(info.num_rows);
  }

  void BeforeMove(const SolverState& state) override {
    const Point& to = state.trial;
    state.evaluator->Difference(state.current.iterate.x, to.iterate.x, step_);
    state.formulation->HessianWeights(to.iterate, to.values, weights_);
    change_.setZero();
    AddGradient(state, -1.0);
  }

  void AfterMove(const SolverState& state) override {
    AddGradient(state, 1.0);
    Learn();
  }

 protected:
  // The gradient of the objective, and the part of the rows.
  virtual void AddGradient(const SolverState& state, double sign) {
    const Derivatives& derivatives = state.evaluator->derivatives();
    change_ +=
        sign * state.formulation->objective_weight() * derivatives.gradient;
    derivatives.jacobian.TransposeMultiplyAdd(sign, weights_, change_);
  }
  // Uses step_ and change_.
  virtual void Learn() = 0;

  Eigen::VectorXd step_;
  Eigen::VectorXd change_;
  Eigen::VectorXd weights_;
};

class DenseQuasiNewton final : public SecantModel {
 public:
  DenseQuasiNewton(const QuasiNewton& options, const Evaluator& evaluator)
      : SecantModel(evaluator), update_(options.update) {
    const Index n = evaluator.info().num_steps;
    b_.setIdentity(n, n);
  }

  void Reset() override {
    b_.setIdentity();
    started_ = false;
  }

  bool Evaluate(SolverState& state, HessianView* view) override {
    StoredMatrix& hessian = state.evaluator->mutable_hessian();
    hessian.dense() = b_;
    *view = {.matrix = &hessian};
    return true;
  }

 private:
  void Learn() override {
    if (!Usable(step_, change_)) return;
    if (!started_) {
      b_.setZero();
      b_.diagonal().setConstant(StartingScale(step_, change_));
      started_ = true;
    }
    UpdateSecant(update_, step_, change_, b_);
  }

  SecantUpdate update_;
  bool started_ = false;
  Eigen::MatrixXd b_;  // Lower triangle.
};

// The Lagrangian is a sum over stages, each a function of [x_k, u_k, p], so
// each block of the Hessian can learn from its own part of the gradient. The
// next state enters stage k's rows linearly, or nearly so on a manifold.
class StageQuasiNewton final : public SecantModel {
 public:
  StageQuasiNewton(const QuasiNewton& options, const Evaluator& evaluator)
      : SecantModel(evaluator),
        update_(options.update),
        ocp_(evaluator.info().ocp),
        blocks_(StoredMatrix::OcpHessian(ocp_)),
        started_(ocp_->stages.size(), 0),
        parameter_changes_(Eigen::MatrixXd::Zero(
            ocp_->num_parameters, static_cast<Index>(ocp_->stages.size()))) {
    Index largest = 0;
    for (const StageOffsets& s : ocp_->stages) {
      largest = std::max(largest, s.nx + s.nu + ocp_->num_parameters);
    }
    stage_step_.resize(largest);
    stage_change_.resize(largest);
    Reset();
  }

  void Reset() override {
    blocks_.values().setZero();
    for (Index k = 0; k < static_cast<Index>(ocp_->stages.size()); ++k) {
      blocks_.stage(k).setIdentity();
      started_[k] = 0;
    }
  }

  void BeforeMove(const SolverState& state) override {
    parameter_changes_.setZero();
    SecantModel::BeforeMove(state);
  }

  bool Evaluate(SolverState& state, HessianView* view) override {
    StoredMatrix& hessian = state.evaluator->mutable_hessian();
    hessian.values() = blocks_.values();
    *view = {.matrix = &hessian};
    return true;
  }

 private:
  // States and controls belong to one stage each, apart from the next state's
  // linear part. For the parameters, the rows are told apart, and the cost,
  // whose gradient only comes as a sum, is shared out equally.
  void AddGradient(const SolverState& state, double sign) override {
    const Derivatives& derivatives = state.evaluator->derivatives();
    const Index num_stages = static_cast<Index>(ocp_->stages.size());
    const Index p = ocp_->num_parameters;
    const double weight = sign * state.formulation->objective_weight();
    change_ += weight * derivatives.gradient;
    for (Index k = 0; k < num_stages; ++k) {
      const StageOffsets& s = ocp_->stages[k];
      const auto rows =
          weights_.segment(s.dynamics, s.num_dynamics + s.num_constraints);
      const auto jacobian = derivatives.jacobian.stage(k);
      const Index n = s.nx + s.nu;
      change_.segment(s.x, n).noalias() +=
          sign * (jacobian.leftCols(n).transpose() * rows);
      if (p > 0) {
        parameter_changes_.col(k).noalias() +=
            sign * (jacobian.rightCols(p).transpose() * rows);
        parameter_changes_.col(k) +=
            weight / static_cast<double>(num_stages) *
            derivatives.gradient.segment(ocp_->parameters, p);
      }
    }
  }

  void Learn() override {
    const Index p = ocp_->num_parameters;
    for (Index k = 0; k < static_cast<Index>(ocp_->stages.size()); ++k) {
      const StageOffsets& stage = ocp_->stages[k];
      const Index n = stage.nx + stage.nu;
      auto s = stage_step_.head(n + p);
      auto y = stage_change_.head(n + p);
      s.head(n) = step_.segment(stage.x, n);
      y.head(n) = change_.segment(stage.x, n);
      if (p > 0) {
        s.tail(p) = step_.segment(ocp_->parameters, p);
        y.tail(p) = parameter_changes_.col(k);
      }
      if (n + p == 0 || !Usable(s, y)) continue;
      auto b = blocks_.stage(k);
      if (!started_[k]) {
        b.setZero();
        b.diagonal().setConstant(StartingScale(s, y));
        started_[k] = 1;
      }
      UpdateSecant(update_, s, y,
                   MatrixRef(b.data(), b.rows(), b.cols(), b.outerStride()));
    }
  }

  SecantUpdate update_;
  std::shared_ptr<const OcpOffsets> ocp_;
  StoredMatrix blocks_;
  std::vector<unsigned char> started_;
  Eigen::MatrixXd parameter_changes_;  // One column per stage.
  Eigen::VectorXd stage_step_;
  Eigen::VectorXd stage_change_;
};

class LimitedMemoryModel final : public SecantModel {
 public:
  LimitedMemoryModel(const LBfgs& options, const Evaluator& evaluator)
      : SecantModel(evaluator), memory_(options, evaluator.info().num_steps) {}

  void Reset() override { memory_.Reset(); }

  bool Evaluate(SolverState&, HessianView* view) override {
    *view = {
        .matrix = nullptr,
        .low_rank = memory_.num_steps() > 0 ? &memory_.low_rank() : nullptr,
        .identity = memory_.identity()};
    return true;
  }

 private:
  void Learn() override { memory_.Add(step_, change_); }

  LimitedMemory memory_;
};

}  // namespace

SecantResult UpdateSecant(SecantUpdate update, const ConstVectorRef& s,
                          const ConstVectorRef& y, MatrixRef b) {
  if (!Usable(s, y)) return SecantResult::kSkipped;
  if (update == SecantUpdate::kBfgs) return UpdateBfgs(s, y, false, b);
  auto lower = b.dense().selfadjointView<Eigen::Lower>();
  const Eigen::VectorXd rest = y - lower * s;
  const double denominator = s.dot(rest);
  if (std::abs(denominator) <= kMinSr1Angle * s.norm() * rest.norm()) {
    return SecantResult::kSkipped;
  }
  lower.rankUpdate(rest, 1.0 / denominator);
  return SecantResult::kUpdated;
}

LimitedMemory::LimitedMemory(const LBfgs& options, Index size)
    : update_(options.update),
      memory_(std::max(1, options.memory)),
      s_(size, memory_),
      y_(size, memory_),
      product_(size),
      new_y_(size) {
  const Index columns = update_ == SecantUpdate::kBfgs ? 2 * memory_ : memory_;
  low_rank_.u.setZero(size, columns);
  low_rank_.sigma.setZero(columns);
}

void LimitedMemory::Reset() {
  count_ = 0;
  identity_ = 1.0;
  low_rank_.sigma.setZero();
}

void LimitedMemory::DropOldest() {
  --count_;
  for (int c = 0; c < count_; ++c) {
    s_.col(c) = s_.col(c + 1);
    y_.col(c) = y_.col(c + 1);
  }
}

void LimitedMemory::Multiply(const ConstVectorRef& s,
                             Eigen::VectorXd* product) const {
  *product = identity_ * s;
  for (Index c = 0; c < low_rank_.sigma.size(); ++c) {
    if (low_rank_.sigma[c] == 0.0) continue;
    const auto u = low_rank_.u.col(c);
    *product += low_rank_.sigma[c] * u.dot(s) * u;
  }
}

SecantResult LimitedMemory::Add(const ConstVectorRef& s,
                                const ConstVectorRef& y) {
  if (!Usable(s, y)) return SecantResult::kSkipped;
  const double length = s.norm();
  if (count_ == 0) identity_ = StartingScale(s, y);
  Multiply(s, &product_);
  new_y_ = y;
  bool damped = false;
  if (update_ == SecantUpdate::kBfgs) {
    damped = Damp(s, product_, new_y_);
  } else {
    const double angle = std::abs(s.dot(y - product_));
    if (count_ > 0 && angle <= kMinSr1Angle * length * (y - product_).norm()) {
      return SecantResult::kSkipped;
    }
  }
  if (count_ == memory_) DropOldest();
  s_.col(count_) = s / length;
  y_.col(count_) = new_y_ / length;
  ++count_;
  const double curvature = s.dot(new_y_);
  if (curvature > 1e-8 * length * new_y_.norm()) {
    identity_ = StartingScale(s, new_y_);
  }
  while (count_ > 0) {
    low_rank_.sigma.setZero();
    if (update_ == SecantUpdate::kBfgs ? BuildBfgs() : BuildSr1()) break;
    DropOldest();
  }
  return damped ? SecantResult::kDamped : SecantResult::kUpdated;
}

// Byrd, Nocedal and Schnabel's compact form is
//
//   B = g I - [g S, Y] [g S'S, L; L', -D]^-1 [g S, Y]'
//
// with S'Y = L + D + upper part. Eliminating -D from the small matrix gives
//
//   B = g I + Y D^-1 Y' - V V',   V = (g S + Y D^-1 L') J^-T,
//                                 J J' = g S'S + L D^-1 L'.
bool LimitedMemory::BuildBfgs() {
  const auto s = s_.leftCols(count_);
  const auto y = y_.leftCols(count_);
  const Eigen::MatrixXd sy = s.transpose() * y;
  const Eigen::VectorXd d = sy.diagonal();
  if (!(d.minCoeff() > 0.0)) return false;
  const Eigen::MatrixXd scaled_l =
      sy.triangularView<Eigen::StrictlyLower>().toDenseMatrix() *
      d.cwiseInverse().asDiagonal();
  Eigen::MatrixXd small = identity_ * (s.transpose() * s);
  small += scaled_l * d.asDiagonal() * scaled_l.transpose();
  const Eigen::LLT<Eigen::MatrixXd> cholesky(small);
  if (cholesky.info() != Eigen::Success || cholesky.rcond() < 1e-14) {
    return false;
  }
  low_rank_.u.leftCols(count_) = y * d.cwiseSqrt().cwiseInverse().asDiagonal();
  auto v = low_rank_.u.middleCols(memory_, count_);
  v = identity_ * s + y * scaled_l.transpose();
  cholesky.matrixU().solveInPlace<Eigen::OnTheRight>(v);
  low_rank_.sigma.head(count_).setConstant(1.0);
  low_rank_.sigma.segment(memory_, count_).setConstant(-1.0);
  return low_rank_.u.leftCols(count_).allFinite() && v.allFinite();
}

// B = g I + (Y - g S) (D + L + L' - g S'S)^-1 (Y - g S)'.
bool LimitedMemory::BuildSr1() {
  const auto s = s_.leftCols(count_);
  const auto y = y_.leftCols(count_);
  const Eigen::MatrixXd sy = s.transpose() * y;
  Eigen::MatrixXd small = -identity_ * (s.transpose() * s);
  small.triangularView<Eigen::Lower>() += sy;
  // Balances the rows, since curvatures can differ by orders of magnitude.
  const Eigen::MatrixXd rest = y - identity_ * s;
  Eigen::VectorXd scale(count_);
  for (int c = 0; c < count_; ++c) {
    const double size = rest.col(c).norm();
    scale[c] = size > 0.0 ? 1.0 / size : 1.0;
  }
  small = (scale.asDiagonal() * small * scale.asDiagonal()).eval();
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(small);
  const Eigen::VectorXd& values = eigen.eigenvalues();
  const double largest = values.cwiseAbs().maxCoeff();
  // If g fits exactly, there is nothing to add.
  if (rest.norm() <= 1e-12 * y.norm()) return true;
  if (!(values.cwiseAbs().minCoeff() > 1e-10 * largest)) return false;
  low_rank_.u.leftCols(count_) =
      rest * scale.asDiagonal() * eigen.eigenvectors();
  low_rank_.sigma.head(count_) = values.cwiseInverse();
  return low_rank_.u.leftCols(count_).allFinite();
}

std::unique_ptr<HessianModel> MakeQuasiNewton(const QuasiNewton& options,
                                              const Evaluator& evaluator) {
  if (evaluator.info().ocp != nullptr) {
    return std::make_unique<StageQuasiNewton>(options, evaluator);
  }
  return std::make_unique<DenseQuasiNewton>(options, evaluator);
}

std::unique_ptr<HessianModel> MakeLBfgs(const LBfgs& options,
                                        const Evaluator& evaluator) {
  return std::make_unique<LimitedMemoryModel>(options, evaluator);
}

}  // namespace talweg
