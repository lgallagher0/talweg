#include <Eigen/Eigenvalues>
#include <memory>
#include <variant>

#include "slop/solver/newton.h"
#include "slop/solver/quasi_newton.h"

namespace slop {
namespace {

// Second derivatives from the problem: all of them, or with Gauss-Newton only
// those of the objective.
class EvaluatedHessian final : public HessianModel {
 public:
  // With `trusts_multipliers`, those of a warm start rule out Gauss-Newton as a
  // fallback.
  EvaluatedHessian(const ExactHessian& parts, const ProblemInfo& info,
                   bool trusts_multipliers = false)
      : parts_(parts),
        trusts_multipliers_(trusts_multipliers),
        weights_(Eigen::VectorXd::Zero(info.num_rows)) {}

  bool Evaluate(SolverState& state, HessianView* view) override {
    const Point& at = state.current;
    state.formulation->HessianWeights(at.iterate, at.values, weights_);
    *view = {.matrix = &state.evaluator->hessian()};
    fell_back_ = false;
    return Evaluate(state, parts_);
  }

  // Without the second derivatives of residuals: their Gauss-Newton part alone
  // is never indefinite, and a better guide than a shift. For the rest, see
  // HessianFallback.
  bool Simplify(SolverState& state, bool shifted) override {
    ExactHessian parts = parts_;
    parts.residuals = false;
    if (parts_.fall_back != HessianFallback::kShift &&
        !(trusts_multipliers_ && state.has_multipliers) &&
        (state.formulation->objective_weight() == 0.0 ||
         state.evaluator->derivatives().gauss_newton_diagonal.maxCoeff() >
             0.0)) {
      if (fell_back_) return false;
      fell_back_ = true;
      parts.dynamics = parts.constraints = false;
    } else if (!state.evaluator->has_residual_curvature()) {
      if (parts_.fall_back != HessianFallback::kProjection || !shifted ||
          fell_back_) {
        return false;
      }
      fell_back_ = true;
      return Project(state.evaluator->info().step_size,
                     state.evaluator->mutable_hessian());
    }
    return Evaluate(state, parts);
  }

 private:
  // Raises the eigenvalues of every stage's block to a small positive number,
  // in units of the typical steps, as a shift does. Close to a solution a stage
  // can be indefinite although the whole problem is not, and then this slows
  // convergence. So a small shift comes first: without it, `insurance` stalled.
  static bool Project(const Eigen::VectorXd& units, StoredMatrix& hessian) {
    constexpr double kLeastCurvature = 1e-4;
    if (!hessian.is_ocp()) return false;
    const OcpOffsets& ocp = hessian.ocp();
    bool changed = false;
    for (size_t k = 0; k < ocp.stages.size(); ++k) {
      auto block = hessian.stage(static_cast<Index>(k));
      if (block.rows() == 0 || !block.allFinite()) continue;
      const StageOffsets& at = ocp.stages[k];
      Eigen::VectorXd unit(block.rows());
      unit << units.segment(at.x, at.nx + at.nu),
          units.segment(ocp.parameters, ocp.num_parameters);
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
          unit.asDiagonal() * block * unit.asDiagonal());
      const Eigen::VectorXd missing =
          (kLeastCurvature - eigen.eigenvalues().array()).max(0.0);
      if (missing[0] == 0.0) continue;  // The smallest eigenvalue comes first.
      const Eigen::MatrixXd directions =
          unit.cwiseInverse().asDiagonal() * eigen.eigenvectors();
      block += directions * missing.asDiagonal() * directions.transpose();
      changed = true;
    }
    return changed;
  }

  bool Evaluate(SolverState& state, const ExactHessian& parts) {
    return state.evaluator->EvaluateHessian(
        {.objective = state.formulation->objective_weight(),
         .dynamics = parts.dynamics,
         .constraints = parts.constraints,
         .residuals = parts.residuals},
        weights_);
  }

  ExactHessian parts_;
  bool trusts_multipliers_;
  bool fell_back_ = false;  // At the current point.
  Eigen::VectorXd weights_;
};

class NoHessian final : public HessianModel {
 public:
  bool Evaluate(SolverState&, HessianView* view) override {
    *view = HessianView();
    return true;
  }
};

}  // namespace

std::unique_ptr<HessianModel> MakeHessianModel(const SolverConfig& config,
                                               const Evaluator& evaluator) {
  if (const auto* exact = std::get_if<ExactHessian>(&config.curvature)) {
    return std::make_unique<EvaluatedHessian>(
        *exact, evaluator.info(),
        exact->fall_back == HessianFallback::kGaussNewton &&
            (IsAugmentedLagrangian(config.equalities) ||
             IsAugmentedLagrangian(config.dynamics) ||
             IsAugmentedLagrangian(config.inequalities)));
  }
  if (std::holds_alternative<GaussNewton>(config.curvature)) {
    return std::make_unique<EvaluatedHessian>(
        ExactHessian{
            .dynamics = false, .constraints = false, .residuals = false},
        evaluator.info());
  }
  if (std::holds_alternative<ZeroCurvature>(config.curvature)) {
    return std::make_unique<NoHessian>();
  }
  if (const auto* secant = std::get_if<QuasiNewton>(&config.curvature)) {
    return MakeQuasiNewton(*secant, evaluator);
  }
  return MakeLBfgs(std::get<LBfgs>(config.curvature), evaluator);
}

}  // namespace slop
