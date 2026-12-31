#include "talweg/solver/infeasibility.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <utility>
#include <variant>

#include "talweg/solver/convergence.h"

namespace talweg {
namespace {

using Clock = std::chrono::steady_clock;

double RowViolation(const ProblemInfo& info, const Values& values, Index i) {
  const double c = values.rows[i];
  return (c - std::clamp(c, info.row_lower[i], info.row_upper[i])) /
         info.row_scale[i];
}

// The sum of squares that ReduceViolation minimizes.
double Violation(const ProblemInfo& info, const Values& values) {
  double sum = 0.0;
  for (Index i = 0; i < info.num_rows; ++i) {
    if (info.soft(i).has_value()) continue;
    const double v = RowViolation(info, values, i);
    sum += 0.5 * v * v;
  }
  return sum;
}

void MoveInside(const ProblemInfo& info, Eigen::VectorXd* x) {
  for (Index j = 0; j < info.num_steps; ++j) {
    if (const Index p = info.point_of_step[j]; p >= 0) {
      (*x)[p] = std::clamp((*x)[p], info.lower[j], info.upper[j]);
    }
  }
}

}  // namespace

KktResiduals UpdateResiduals(const Point& point, SolverState* state) {
  state->formulation->LagrangianGradient(point.iterate,
                                         state->evaluator->derivatives(),
                                         state->lagrangian_gradient);
  return ComputeResiduals(state->evaluator->info(), point,
                          state->lagrangian_gradient);
}

// The Newton system of the violation V = sum_i v_i^2 / 2, in the units of the
// user's rows, and its gradient. The matrix is J_a' J_a + sum_i v_i
// Hessian(c_i), with J_a the rows that are not satisfied with room to spare.
// The caller evaluates that Hessian, with `weights_`. Variables that a
// bound holds with some force are pinned.
void InfeasibilityTest::BuildSystem(const Point& point, KktSystem* system,
                                    Eigen::VectorXd* gradient) {
  const ProblemInfo& info = state_.evaluator->info();
  const double tolerance = state_.config->tolerances.primal;
  system->hessian = &state_.evaluator->hessian();
  system->jacobian = &state_.evaluator->derivatives().jacobian;
  system->low_rank = nullptr;
  system->Reset();
  weights_.setZero(info.num_rows);
  double largest = 0.0;
  for (Index i = 0; i < info.num_rows; ++i) {
    const double scale = info.row_scale[i];
    const double c = point.values.rows[i];
    const double v = RowViolation(info, point.values, i);
    system->kinds[i] = RowKind::kRegularized;
    system->d[i] = scale * scale;
    if (info.soft(i).has_value() || info.row_type[i] == RowType::kFree ||
        (c > info.row_lower[i] + tolerance * scale &&
         c < info.row_upper[i] - tolerance * scale)) {
      system->kinds[i] = RowKind::kInactive;
      continue;
    }
    weights_[i] = v / scale;
    largest = std::max(largest, std::abs(v));
  }
  gradient->setZero(info.num_steps);
  system->jacobian->TransposeMultiplyAdd(1.0, weights_, *gradient);
  system->pinned = info.fixed;
  if (HasInitialState(info, point, tolerance)) {
    for (Index j = 0; j < info.num_steps; ++j) {
      if (IsInitialCoordinate(info, j)) system->pinned[j] = 1;
    }
  }
  for (Index j = 0; j < info.num_steps; ++j) {
    const Index p = info.point_of_step[j];
    if (p < 0) continue;
    const double x = point.iterate.x[p];
    const double g = (*gradient)[j];
    if ((g > tolerance * largest && x <= info.lower[j] + tolerance) ||
        (g < -tolerance * largest && x >= info.upper[j] - tolerance)) {
      system->pinned[j] = 1;
    }
  }
  // Flat directions are fine.
  system->diagonal =
      1e-6 * std::min(1.0, largest) * info.step_size.array().square().inverse();
}

bool InfeasibilityTest::CurvesUp(const Point& point) {
  if (state_.kkt_solver == nullptr) return true;
  KktSystem& system = state_.scratch_system;
  BuildSystem(point, &system, &gradient_);
  if (!state_.evaluator->EvaluateHessian({.objective = 0.0}, weights_)) {
    return false;
  }
  return state_.kkt_solver->Factor(system).status !=
         FactorStatus::kWrongInertia;
}

// Whether a penalty can grow no further, so that the method has nothing left to
// push the violation down with.
bool InfeasibilityTest::PenaltiesAreExhausted() {
  Trajectory& parameters = state_.parameters;
  parameters.penalties.setZero(
      static_cast<Index>(state_.evaluator->info().groups.size()));
  state_.formulation->SaveParameters(&parameters);
  return parameters.penalties.size() > 0 &&
         parameters.penalties.maxCoeff() >= MaxPenalty();
}

double InfeasibilityTest::MaxPenalty() const {
  double limit = kInfinity;
  for (const Handling* handling :
       {&state_.config->equalities, &state_.config->dynamics,
        &state_.config->inequalities}) {
    if (const auto* al = std::get_if<AugmentedLagrangian>(handling)) {
      limit = std::min(limit, al->max_penalty);
    }
  }
  return limit;
}

// Moves a point inside the bounds to a stationary point of the violation, by
// Newton's method with projection onto the bounds. A penalty method stops
// elsewhere: it trades bounds against rows. Keeps a given initial state, and
// needs a point that satisfies it. Gives up once the violation falls below
// `enough` times what it was, as the start is then not near a minimum.
InfeasibilityTest::Reduction InfeasibilityTest::ReduceViolation(Point* point,
                                                                double enough) {
  constexpr int kMaxSteps = 50;
  constexpr double kMinLength = 1e-6;
  const ProblemInfo& info = state_.evaluator->info();
  const double tolerance = state_.config->tolerances.primal;
  if (state_.kkt_solver == nullptr) return Reduction::kGaveUp;
  if (!HasInitialState(info, *point, tolerance)) {
    return Reduction::kGaveUp;
  }
  KktSystem system;
  Eigen::VectorXd gradient, step(info.num_steps);
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(info.num_steps + info.num_rows);
  Eigen::VectorXd solution = rhs;
  Point next = *point;
  double first = 0.0;
  for (int k = 0; k < kMaxSteps; ++k) {
    if (Clock::now() >= state_.deadline) return Reduction::kGaveUp;
    if (!state_.evaluator->EvaluateDerivatives(point->iterate.x))
      return Reduction::kGaveUp;
    const KktResiduals residuals = UpdateResiduals(*point, &state_);
    if (residuals.primal <= tolerance) return Reduction::kFeasible;
    if (k == 0) first = residuals.primal;
    if (residuals.primal < enough * first) return Reduction::kGaveUp;
    if (IsStationary(*point, residuals)) return Reduction::kStationary;
    BuildSystem(*point, &system, &gradient);
    if (!state_.evaluator->EvaluateHessian({.objective = 0.0}, weights_)) {
      return Reduction::kGaveUp;
    }
    const Eigen::VectorXd diagonal = system.diagonal;
    const auto pinned = system.pinned;
    const double now = Violation(info, point->values);
    bool moved = false;
    for (double shift = 0.0; !moved && shift < 1e8;
         shift = std::max(1e-4, 10.0 * shift)) {
      system.diagonal =
          diagonal.array() + shift * info.step_size.array().square().inverse();
      system.pinned = pinned;
      bool solved = false;
      for (bool changed = true; changed;) {
        solved = state_.kkt_solver->Factor(system).status == FactorStatus::kOk;
        if (!solved) break;
        for (Index j = 0; j < info.num_steps; ++j) {
          rhs[j] = system.pinned[j] ? 0.0 : -gradient[j];
        }
        state_.kkt_solver->Solve(rhs, solution);
        // Clamping a variable at its bound would spoil the step of the others.
        changed = false;
        for (Index j = 0; j < info.num_steps; ++j) {
          const Index p = info.point_of_step[j];
          if (p < 0 || system.pinned[j]) continue;
          const double x = point->iterate.x[p];
          if ((x <= info.lower[j] + tolerance && solution[j] < 0.0) ||
              (x >= info.upper[j] - tolerance && solution[j] > 0.0)) {
            system.pinned[j] = 1;
            changed = true;
          }
        }
      }
      if (!solved) continue;
      for (double length = 1.0; length >= kMinLength; length *= 0.5) {
        step = length * solution.head(info.num_steps);
        state_.evaluator->Integrate(point->iterate.x, step, next.iterate.x);
        MoveInside(info, &next.iterate.x);
        if (state_.evaluator->EvaluateValues(next.iterate.x, &next.values) &&
            Violation(info, next.values) < now) {
          moved = true;
          break;
        }
      }
    }
    if (!moved) return Reduction::kGaveUp;
    std::swap(*point, next);
  }
  return Reduction::kGaveUp;
}

bool InfeasibilityTest::IsStationary(const Point& point,
                                     const KktResiduals& residuals) {
  return IsInfeasibleStationary(state_.evaluator->info(), point,
                                state_.evaluator->derivatives(), residuals,
                                state_.config->tolerances);
}

bool InfeasibilityTest::FindFeasiblePoint(Point* point) {
  MoveInside(state_.evaluator->info(), &point->iterate.x);
  return state_.evaluator->EvaluateValues(point->iterate.x, &point->values) &&
         ReduceViolation(point, 0.0) == Reduction::kFeasible;
}

bool InfeasibilityTest::Show(Look look) {
  if (look != Look::kAtLast) ++stalls_;
  Evaluator& evaluator = *state_.evaluator;
  projected_.iterate = state_.current.iterate;
  const Eigen::VectorXd& x = projected_.iterate.x;
  MoveInside(evaluator.info(), &projected_.iterate.x);
  const bool inside = x == state_.current.iterate.x;
  if (inside && IsStationary(state_.current, state_.residuals) &&
      CurvesUp(state_.current)) {
    return true;
  }
  // The search takes many factorizations, so it runs ever more rarely: at
  // powers of 2, or of 4 if there is a relaxation that may start by itself.
  const auto stalls = static_cast<unsigned>(stalls_);
  const bool is_due =
      std::has_single_bit(stalls) &&
      (state_.relaxation == nullptr || (stalls & 0x55555555u) != 0);
  const bool search = (look == Look::kAtLast || is_due) &&
                      (MaxPenalty() == kInfinity || PenaltiesAreExhausted());
  if (inside && !search) return false;
  // A relaxation goes on by itself where the violation falls. Other methods may
  // never end: Ddp then ran into the iteration limit on `car_infeasible`.
  const double enough = look == Look::kWithoutMoving ? kStallReduction : 0.0;
  bool shown = false;
  if (evaluator.EvaluateValues(x, &projected_.values) &&
      (!search ||
       ReduceViolation(&projected_, enough) == Reduction::kStationary) &&
      evaluator.EvaluateDerivatives(x)) {
    const KktResiduals residuals = UpdateResiduals(projected_, &state_);
    shown = IsStationary(projected_, residuals) && CurvesUp(projected_);
    if (shown && look != Look::kWithoutMoving) {
      std::swap(state_.current, projected_);
      state_.residuals = residuals;
      return true;
    }
  }
  // These were defined before.
  (void)evaluator.EvaluateDerivatives(state_.current.iterate.x);
  (void)UpdateResiduals(state_.current, &state_);
  return shown;
}

}  // namespace talweg
