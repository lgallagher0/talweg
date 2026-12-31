#include "bench/ocp/compiled_stage.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "bench/ocp/sequence.h"
#include "talweg/problem/coordinates.h"
#include "talweg/problem/manifold.h"

namespace bench {
namespace {

using talweg::ConstVectorRef;
using talweg::kInfinity;
using talweg::MatrixRef;
using talweg::StageMultipliers;
using talweg::StagePoint;
using talweg::VectorRef;

Eigen::VectorXd ToEigen(const double* values, int size) {
  return Eigen::Map<const Eigen::VectorXd>(values, size);
}

class CompiledStage final : public talweg::Stage {
 public:
  CompiledStage(std::shared_ptr<const CompiledOcp> ocp, int k,
                std::shared_ptr<StageUsage> usage)
      : ocp_(std::move(ocp)),
        k_(k),
        usage_(std::move(usage)),
        functions_(ocp_->stage(k)) {
    const StageFunctions& f = functions_;
    structure_.state = talweg::Euclidean(f.num_states);
    if (k < ocp_->horizon()) {
      structure_.next_state = talweg::Euclidean(ocp_->stage(k + 1).num_states);
    }
    structure_.num_controls = f.num_controls;
    structure_.num_parameters = f.num_parameters;
    if (f.num_residuals > 0) {
      structure_.residuals.push_back(
          {.name = "residuals", .size = f.num_residuals, .loss = {}});
    }
    if (f.num_constraints > 0) {
      structure_.constraints.push_back(
          {.name = "constraints", .lower = {}, .upper = {}, .soft = {}});
    }
    SetBounds(*ocp_);
    structure_.cost_hessian = structure_.dynamics_hessian =
        structure_.constraint_hessian = structure_.residual_hessian =
            talweg::DerivativeSource::kAnalytic;

    size_t size = 1;
    for (const CompiledFunction* part :
         {&f.dynamics_jacobian, &f.residuals_jacobian,
          &f.constraints_jacobian}) {
      if (*part) size = std::max<size_t>(size, part->output(1).nonzeros());
    }
    for (const CompiledFunction* part :
         {&f.cost_hessian, &f.residuals_hessian, &f.dynamics_hessian,
          &f.constraints_hessian}) {
      if (*part) size = std::max<size_t>(size, part->output(0).nonzeros());
    }
    values_.resize(size);
  }

  const talweg::StageStructure& structure() const override {
    return structure_;
  }

  void Residuals(const StagePoint& at, VectorRef values,
                 MatrixRef* jacobian) override {
    if (!functions_.residuals) return;
    ++(jacobian == nullptr ? counts().objective : counts().gradient);
    Evaluate(at, &functions_.residuals, &functions_.residuals_jacobian, values,
             jacobian);
  }

  double Cost(const StagePoint& at, VectorRef* gradient) override {
    if (!functions_.cost) return 0.0;
    if (!functions_.residuals) {
      ++(gradient == nullptr ? counts().objective : counts().gradient);
    }
    double cost = 0.0;
    if (functions_.cost && gradient == nullptr) {
      Call(&functions_.cost, at, nullptr, &cost);
    } else if (functions_.cost) {
      Call(&functions_.cost_gradient, at, nullptr, &cost, gradient->data());
    } else if (gradient != nullptr) {
      gradient->setZero();
    }
    return cost;
  }

  void Dynamics(const StagePoint& at, VectorRef next_state,
                MatrixRef* jacobian) override {
    ++(jacobian == nullptr ? counts().constraints : counts().jacobian);
    Evaluate(at, &functions_.dynamics, &functions_.dynamics_jacobian,
             next_state, jacobian);
  }

  void Constraints(const StagePoint& at, VectorRef values,
                   MatrixRef* jacobian) override {
    if (!functions_.constraints) return;
    Evaluate(at, &functions_.constraints, &functions_.constraints_jacobian,
             values, jacobian);
  }

  void LagrangianHessian(const StagePoint& at,
                         const StageMultipliers& multipliers,
                         MatrixRef hessian) override {
    ++counts().hessian;
    MatrixRef::DenseMap out = hessian.dense();
    out.setZero();
    const auto add = [&](CompiledFunction* part, const double* weights,
                         double scale) {
      if (!*part || part->output(0).nonzeros() == 0) return;
      Call(part, at, weights, values_.data());
      AddToDense(part->output(0), values_.data(), scale, out.data(),
                 static_cast<int>(out.outerStride()));
    };
    if (multipliers.cost_scale != 0.0) {
      add(&functions_.cost_hessian, nullptr, multipliers.cost_scale);
    }
    if (multipliers.dynamics.size() > 0) {
      add(&functions_.dynamics_hessian, multipliers.dynamics.data(), 1.0);
    }
    if (multipliers.constraints.size() > 0) {
      add(&functions_.constraints_hessian, multipliers.constraints.data(), 1.0);
    }
  }

  // Counted as a part of LagrangianHessian.
  void ResidualHessian(const StagePoint& at, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    CompiledFunction& part = functions_.residuals_hessian;
    if (!part || part.output(0).nonzeros() == 0) return;
    Call(&part, at, weights.data(), values_.data());
    MatrixRef::DenseMap out = hessian.dense();
    AddToDense(part.output(0), values_.data(), 1.0, out.data(),
               static_cast<int>(out.outerStride()));
  }

  std::unique_ptr<talweg::Stage> Clone() const override {
    return std::make_unique<CompiledStage>(*this);
  }

  // Takes those of the same stage of `ocp`.
  void SetBounds(const CompiledOcp& ocp) {
    const OcpProblemData& data = ocp.data();
    const StageFunctions& f = functions_;
    const int x = ocp.x_offset(k_), u = ocp.u_offset(k_), c = ocp.c_offset(k_);
    structure_.x_lower = ToEigen(data.x_lower + x, f.num_states);
    structure_.x_upper = ToEigen(data.x_upper + x, f.num_states);
    structure_.u_lower = ToEigen(data.u_lower + u, f.num_controls);
    structure_.u_upper = ToEigen(data.u_upper + u, f.num_controls);
    for (int i = 0; k_ == 0 && i < f.num_states; ++i) {
      if (data.initial_free[i] != 0) continue;
      structure_.x_lower[i] = -kInfinity;  // The initial rows fix these.
      structure_.x_upper[i] = kInfinity;
    }
    if (f.num_constraints > 0) {
      structure_.constraints[0].lower =
          ToEigen(data.c_lower + c, f.num_constraints);
      structure_.constraints[0].upper =
          ToEigen(data.c_upper + c, f.num_constraints);
    }
  }

 private:
  // A function that fails writes NaN, which means "undefined here".
  void Call(CompiledFunction* function, const StagePoint& at,
            const double* weights, double* out0, double* out1 = nullptr) {
    // The stage's own place, not at.index: the functions depend on time.
    if (!(*function)(k_, at.x.data(), at.u.data(), at.parameters.data(),
                     weights, out0, out1) &&
        out0 != nullptr) {
      out0[0] = std::nan("");
    }
  }

  void Evaluate(const StagePoint& at, CompiledFunction* value,
                CompiledFunction* with_jacobian, VectorRef out,
                MatrixRef* jacobian) {
    if (jacobian == nullptr) {
      Call(value, at, nullptr, out.data());
      return;
    }
    Call(with_jacobian, at, nullptr, out.data(), values_.data());
    MatrixRef::DenseMap dense = jacobian->dense();
    const Pattern& pattern = with_jacobian->output(1);
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      dense(pattern.row[e], pattern.col[e]) = values_[e];
    }
  }

  OcpEvaluationCounts& counts() { return usage_->counts[k_]; }

  std::shared_ptr<const CompiledOcp> ocp_;
  int k_;
  std::shared_ptr<StageUsage> usage_;
  StageFunctions functions_;  // A copy, with its own work space.
  talweg::StageStructure structure_;
  std::vector<double> values_;
};

// The states of `ocp`, with its quaternions as rotations.
std::shared_ptr<const talweg::Manifold> StateManifold(const CompiledOcp& ocp) {
  std::vector<std::shared_ptr<const talweg::Manifold>> parts;
  int at = 0;
  const auto fill = [&](int end) {
    if (end > at) parts.push_back(talweg::Euclidean(end - at));
  };
  for (int start : ocp.quaternions()) {
    fill(start);
    parts.push_back(talweg::UnitQuaternion());
    at = start + 4;
  }
  fill(ocp.stage(0).num_states);
  return talweg::Product(std::move(parts));
}

// Another stage, whose derivatives are by coordinate, on a manifold.
class ManifoldStage final : public talweg::Stage {
 public:
  ManifoldStage(std::unique_ptr<talweg::Stage> stage,
                std::shared_ptr<const talweg::Manifold> state)
      : stage_(std::move(stage)),
        structure_(stage_->structure()),
        state_(std::move(state)),
        predicted_(state_->point_size()),
        to_step_(state_->tangent_size(), state_->point_size()) {
    talweg::Index rows = state_->point_size();
    for (const talweg::ResidualGroup& group : structure_.residuals) {
      rows = std::max(rows, group.size);
    }
    for (const talweg::ConstraintGroup& group : structure_.constraints) {
      rows = std::max(rows, static_cast<talweg::Index>(group.lower.size()));
    }
    map_ = talweg::CoordinateMap(
        {state_, talweg::Euclidean(structure_.num_controls)}, rows);
    structure_.state = state_;
    if (structure_.next_state != nullptr) structure_.next_state = state_;
    values_.resize(rows);
    gradient_.resize(state_->point_size() + structure_.num_controls);
  }

  const talweg::StageStructure& structure() const override {
    return structure_;
  }

  void SetBounds(const CompiledOcp& ocp) {
    dynamic_cast<CompiledStage&>(*stage_).SetBounds(ocp);
    const talweg::StageStructure& from = stage_->structure();
    structure_.x_lower = from.x_lower;
    structure_.x_upper = from.x_upper;
    structure_.u_lower = from.u_lower;
    structure_.u_upper = from.u_upper;
    structure_.constraints = from.constraints;
  }

  double Cost(const StagePoint& at, VectorRef* gradient) override {
    if (gradient == nullptr) return stage_->Cost(at, nullptr);
    gradient_.setZero();
    VectorRef by_coordinate(gradient_);
    const double cost = stage_->Cost(at, &by_coordinate);
    Move(at);
    map_.Jacobian(1).dense() = gradient_.transpose();
    map_.ConvertJacobian(1,
                         MatrixRef(gradient->data(), 1, gradient->size(), 1));
    return cost;
  }

  void Residuals(const StagePoint& at, VectorRef values,
                 MatrixRef* jacobian) override {
    Convert(at, values.size(), jacobian, [&](MatrixRef* by_coordinate) {
      stage_->Residuals(at, values, by_coordinate);
    });
  }

  void Constraints(const StagePoint& at, VectorRef values,
                   MatrixRef* jacobian) override {
    Convert(at, values.size(), jacobian, [&](MatrixRef* by_coordinate) {
      stage_->Constraints(at, values, by_coordinate);
    });
  }

  void Dynamics(const StagePoint& at, VectorRef next_state,
                MatrixRef* jacobian) override {
    if (jacobian == nullptr) {
      stage_->Dynamics(at, next_state, nullptr);
      return;
    }
    Move(at);
    MatrixRef by_coordinate = Cleared(next_state.size());
    stage_->Dynamics(at, next_state, &by_coordinate);
    state_->DifferenceJacobian(next_state, to_step_);
    if (steps_.size() == 0) {
      steps_.resize(next_state.size(), jacobian->cols());
    }
    map_.ConvertJacobian(next_state.size(), steps_);
    jacobian->dense().noalias() = to_step_.lazyProduct(steps_);
  }

  void LagrangianHessian(const StagePoint& at,
                         const StageMultipliers& multipliers,
                         MatrixRef hessian) override {
    hessian.dense().setZero();
    Move(at);
    // The curvature of steps needs the gradient of the same weighted sum. Its
    // evaluation is not counted: a stage written for manifolds would have kept
    // it from the Jacobians.
    MatrixRef by_coordinate = map_.Hessian();
    Eigen::VectorXd dynamics = multipliers.dynamics;
    gradient_.setZero();
    if (dynamics.size() > 0) {
      MatrixRef jacobian = Cleared(state_->point_size());
      stage_->Dynamics(at, predicted_, &jacobian);
      state_->DifferenceJacobian(predicted_, to_step_);
      dynamics = to_step_.transpose() * multipliers.dynamics;
      gradient_ += jacobian.dense().transpose() * dynamics;
    }
    if (multipliers.constraints.size() > 0) {
      const talweg::Index rows = multipliers.constraints.size();
      MatrixRef jacobian = Cleared(rows);
      stage_->Constraints(at, values_.head(rows), &jacobian);
      gradient_ += jacobian.dense().transpose() * multipliers.constraints;
    }
    if (multipliers.cost_scale != 0.0) {
      Eigen::VectorXd cost = Eigen::VectorXd::Zero(gradient_.size());
      VectorRef view(cost);
      stage_->Cost(at, &view);
      gradient_ += multipliers.cost_scale * cost;
    }
    stage_->LagrangianHessian(
        at, {multipliers.cost_scale, dynamics, multipliers.constraints},
        by_coordinate);
    map_.Jacobian(1).dense() = gradient_.transpose();
    map_.AddHessian(Eigen::VectorXd::Ones(1), hessian);
  }

  void ResidualHessian(const StagePoint& at, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    Move(at);
    MatrixRef by_coordinate = map_.Hessian();
    const talweg::Index rows = weights.size();
    MatrixRef jacobian = Cleared(rows);
    stage_->Residuals(at, values_.head(rows), &jacobian);
    gradient_.noalias() = jacobian.dense().transpose() * weights;
    stage_->ResidualHessian(at, weights, by_coordinate);
    map_.Jacobian(1).dense() = gradient_.transpose();
    map_.AddHessian(Eigen::VectorXd::Ones(1), hessian);
  }

  std::unique_ptr<talweg::Stage> Clone() const override {
    return std::make_unique<ManifoldStage>(stage_->Clone(), state_);
  }

 private:
  void Move(const StagePoint& at) {
    map_.SetPoint(0, at.x);
    map_.SetPoint(1, at.u);
  }
  MatrixRef Cleared(talweg::Index rows) {
    MatrixRef out = map_.Jacobian(rows);
    out.dense().setZero();
    return out;
  }
  template <typename F>
  void Convert(const StagePoint& at, talweg::Index rows, MatrixRef* jacobian,
               const F& evaluate) {
    if (jacobian == nullptr) return evaluate(nullptr);
    Move(at);
    MatrixRef by_coordinate = Cleared(rows);
    evaluate(&by_coordinate);
    map_.ConvertJacobian(rows, *jacobian);
  }

  std::unique_ptr<talweg::Stage> stage_;
  talweg::StageStructure structure_;
  std::shared_ptr<const talweg::Manifold> state_;
  talweg::CoordinateMap map_;
  Eigen::VectorXd values_, gradient_, predicted_;
  Eigen::MatrixXd to_step_, steps_;
};

}  // namespace

talweg::OcpProblem MakeOcpProblem(std::shared_ptr<const CompiledOcp> ocp,
                                  std::shared_ptr<StageUsage> usage,
                                  bool manifold) {
  if (usage == nullptr) usage = std::make_shared<StageUsage>();
  usage->counts.assign(ocp->horizon() + 1, {});
  const OcpProblemData& data = ocp->data();
  const int nx = ocp->stage(0).num_states;
  manifold = manifold && !ocp->quaternions().empty();
  const std::shared_ptr<const talweg::Manifold> state =
      manifold ? StateManifold(*ocp) : nullptr;
  talweg::OcpProblem problem(ToEigen(data.initial_state, nx));
  std::vector<talweg::Index> free;
  for (int i = 0; i < nx; ++i) {
    if (data.initial_free[i] != 0) free.push_back(i);
  }
  if (!free.empty()) problem.FreeInitialState(free);
  problem.SetParameterBounds({ToEigen(data.p_lower, data.num_parameters),
                              ToEigen(data.p_upper, data.num_parameters)});
  for (int k = 0; k <= ocp->horizon(); ++k) {
    std::unique_ptr<talweg::Stage> stage =
        std::make_unique<CompiledStage>(ocp, k, usage);
    if (manifold) {
      stage = std::make_unique<ManifoldStage>(std::move(stage), state);
    }
    problem.AddStage(std::move(stage));
  }
  return problem;
}

bool HaveSameStructure(const CompiledOcp& a, const CompiledOcp& b) {
  const OcpProblemData &p = a.data(), &q = b.data();
  const int last = a.horizon();
  if (last != b.horizon() || p.num_kinds != q.num_kinds ||
      p.num_parameters != q.num_parameters ||
      !std::equal(p.stage_kind, p.stage_kind + last + 1, q.stage_kind) ||
      !std::equal(p.initial_free, p.initial_free + a.stage(0).num_states,
                  q.initial_free)) {
    return false;
  }
  // The kinds of a bound: none, one side, both, or both the same.
  const auto same = [](const double* p_lower, const double* p_upper,
                       const double* q_lower, const double* q_upper, int size) {
    for (int i = 0; i < size; ++i) {
      if (std::isinf(p_lower[i]) != std::isinf(q_lower[i]) ||
          std::isinf(p_upper[i]) != std::isinf(q_upper[i]) ||
          (p_lower[i] == p_upper[i]) != (q_lower[i] == q_upper[i])) {
        return false;
      }
    }
    return true;
  };
  return same(p.x_lower, p.x_upper, q.x_lower, q.x_upper,
              a.x_offset(last + 1)) &&
         same(p.u_lower, p.u_upper, q.u_lower, q.u_upper,
              a.u_offset(last + 1)) &&
         same(p.c_lower, p.c_upper, q.c_lower, q.c_upper,
              a.c_offset(last + 1)) &&
         same(p.p_lower, p.p_upper, q.p_lower, q.p_upper, p.num_parameters);
}

void UpdateStage(const CompiledOcp& ocp, int k, talweg::Stage* stage) {
  if (auto* on_manifold = dynamic_cast<ManifoldStage*>(stage)) {
    on_manifold->SetBounds(ocp);
  } else {
    dynamic_cast<CompiledStage&>(*stage).SetBounds(ocp);
  }
}

talweg::Trajectory MakeGuess(const CompiledOcp& ocp,
                             const talweg::OcpProblem& problem) {
  const OcpProblemData& data = ocp.data();
  talweg::Trajectory guess = problem.MakeTrajectory();
  for (int k = 0; k <= ocp.horizon(); ++k) {
    guess.state(k) =
        ToEigen(data.x_guess + ocp.x_offset(k), ocp.stage(k).num_states);
    guess.control(k) =
        ToEigen(data.u_guess + ocp.u_offset(k), ocp.stage(k).num_controls);
  }
  guess.parameters() = ToEigen(data.p_guess, data.num_parameters);
  return guess;
}

talweg::Trajectory MakePerturbedGuess(const SolverArgs& args,
                                      std::shared_ptr<const CompiledOcp> ocp,
                                      const talweg::OcpProblem& problem) {
  FlatOcp flat(std::move(ocp));
  PerturbFlat(args, &flat);
  const double* x = flat.x_start().data();
  talweg::Trajectory guess = problem.MakeTrajectory();
  for (int k = 0; k <= flat.ocp().horizon(); ++k) {
    const StageFunctions& f = flat.ocp().stage(k);
    guess.state(k) = ToEigen(x + flat.state_offset(k), f.num_states);
    guess.control(k) = ToEigen(x + flat.control_offset(k), f.num_controls);
  }
  guess.parameters() =
      ToEigen(x + flat.parameter_offset(), flat.ocp().num_parameters());
  return guess;
}

namespace {

// Fills in the multipliers of a problem with rotations. Every quaternion of
// stage k + 1 has no bounds, so its stationarity gives the multipliers of the
// gap that leads to it, from the last stage to the first.
void RotationsToFlat(FlatOcp& flat, const talweg::OcpProblem& problem,
                     const talweg::Trajectory& solution,
                     std::vector<double>* lambda, std::vector<double>* z) {
  const CompiledOcp& ocp = flat.ocp();
  const talweg::Manifold& state = *problem.stage(0).structure().state;
  const auto nx = static_cast<int>(state.point_size());
  const auto tangent = static_cast<int>(state.tangent_size());
  // The step of every coordinate, or -1 in a quaternion.
  std::vector<int> step(nx, -1);
  for (int i = 0; i < nx; ++i) {
    if (auto flat_step = state.FlatCoordinate(i)) {
      step[i] = static_cast<int>(*flat_step);
    }
  }
  int row = tangent, variable = 0;  // Skips the initial rows.
  std::fill(z->begin(), z->end(), 0.0);
  for (int k = 0; k <= ocp.horizon(); ++k) {
    const StageFunctions& f = ocp.stage(k);
    for (int i = 0; i < nx; ++i) {
      if (step[i] < 0) continue;
      if (k < ocp.horizon()) {
        (*lambda)[flat.gap_offset(k) + i] = solution.lambda[row + step[i]];
      }
      (*z)[flat.state_offset(k) + i] = solution.z[variable + step[i]];
    }
    if (k < ocp.horizon()) row += tangent;
    std::copy_n(solution.lambda.data() + row, f.num_constraints,
                lambda->data() + flat.constraint_offset(k));
    std::copy_n(solution.z.data() + variable + tangent, f.num_controls,
                z->data() + flat.control_offset(k));
    row += f.num_constraints;
    variable += tangent + f.num_controls;
  }

  std::vector<double> slope(flat.num_variables());
  std::vector<double> jacobian(flat.jacobian_rows().size());
  flat.Gradient(solution.x.data(), slope.data());
  flat.Jacobian(solution.x.data(), jacobian.data());
  std::vector<int> gap_of(flat.num_variables(), -1);
  for (int k = 0; k < ocp.horizon(); ++k) {
    for (int i = 0; i < nx; ++i) {
      if (step[i] >= 0) continue;
      gap_of[flat.state_offset(k + 1) + i] = flat.gap_offset(k) + i;
    }
  }
  // Entries come stage by stage, so going backwards meets every row of a stage
  // after its multipliers are known, and its own -1 last.
  for (size_t e = jacobian.size(); e-- > 0;) {
    const int column = flat.jacobian_cols()[e], gap = flat.jacobian_rows()[e];
    if (gap == gap_of[column]) {
      (*lambda)[gap] = slope[column];
    } else {
      slope[column] += jacobian[e] * (*lambda)[gap];
    }
  }
  for (int i = 0; i < nx; ++i) (*z)[i] = -slope[i];
}

}  // namespace

void ToFlat(FlatOcp& flat, const talweg::OcpProblem& problem,
            const talweg::Trajectory& solution, std::vector<double>* x,
            std::vector<double>* lambda, std::vector<double>* z) {
  // Variables have the same order. Rows too, but talweg's initial rows come
  // first where FlatOcp has fixed variables.
  const double missing = std::numeric_limits<double>::quiet_NaN();
  const std::vector<talweg::Index>& fixed = problem.initial_fixed();
  const auto num_initial = static_cast<talweg::Index>(fixed.size());
  x->assign(solution.x.begin(), solution.x.end());
  lambda->assign(flat.num_constraints(), missing);
  z->assign(flat.num_variables(), missing);
  const talweg::Index extra =
      problem.num_stages() *
      (problem.stage(0).structure().state->point_size() -
       problem.stage(0).structure().state->tangent_size());
  if (extra > 0) {
    // Everything is fixed at the start, and nothing is shared.
    if (solution.z.size() == flat.num_variables() - extra &&
        solution.lambda.size() > 0) {
      RotationsToFlat(flat, problem, solution, lambda, z);
    }
    return;
  }
  if (solution.lambda.size() != num_initial + flat.num_constraints() ||
      solution.z.size() != flat.num_variables()) {
    return;
  }
  std::copy(solution.lambda.begin() + num_initial, solution.lambda.end(),
            lambda->begin());
  std::copy(solution.z.begin(), solution.z.end(), z->begin());
  for (talweg::Index i = 0; i < num_initial; ++i) {
    (*z)[fixed[i]] += solution.lambda[i];
  }
}

}  // namespace bench
