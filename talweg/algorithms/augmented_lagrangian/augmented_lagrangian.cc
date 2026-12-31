// The augmented Lagrangian of rows and variable bounds, and its outer loop.
//
// Each row adds the smooth function
//
//   P(m) / rho,  P(m) = m^2 / 2                 if |m| <= limit
//                       limit * |m| - limit^2 / 2  otherwise
//
// where m = rho * r + lambda_e, and r is the residual with the slack that
// minimizes it. The limit is infinite except for soft L1 rows. The derivative
// by c is the target t = m clipped to the limit, so t is what the multiplier
// must become. The linear system says so to first order:
//
//   active row       J dx - y / rho = (lambda - t) / rho
//   everything else  y = t - lambda, as t does not depend on c: t is 0 for a
//                    satisfied inequality, and +-limit for a violated L1 row
//
// Which rows are active is decided at the current point. If the full step would
// cross into another piece of P, the system is built again for the pieces where
// the step ends: see PlanActiveSet.

#include "talweg/algorithms/augmented_lagrangian/augmented_lagrangian.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <variant>

namespace talweg {
namespace {

// Tolerance of the first inner solve, relative to the multipliers' scale.
constexpr double kFirstTolerance = 0.1;
// Each outer iteration multiplies the tolerance by this.
constexpr double kTighten = 0.1;
// With a barrier, an inner solve also ends once its error is this small beside
// the violation. New multipliers then help more than a better minimum. Without
// a barrier, RaiseEarly() ends solves that take long.
constexpr double kErrorPerViolation = 0.1;
// Inner solves end below the solver's tolerances by this factor.
constexpr double kMargin = 0.1;
// Multiplier estimates beyond this point to an infeasible problem.
constexpr double kLargestEstimate = 1e12;

// So many steps in a row must predict that an inner solve will miss its target
// for the violation, before rho is raised without finishing it.
constexpr int kPatience = 10;

// An inner problem may be unbounded below, either while rho is small or, if f
// falls faster than any quadratic, always. If the violation keeps growing
// beyond this many times what it was, or 1, rho is raised at once.
constexpr double kRunaway = 10.0;
// And beyond this many times, phi is infinite.
constexpr double kWall = 100.0;

// The first penalty where the problem does not suggest one.
constexpr double kDefaultPenalty = 10.0;
// The first penalty, relative to the stiffness of the objective along a row.
// Moving the multipliers multiplies their error by about 1 / (1 + this).
// Constrained bundle adjustments and pose graphs took 60 to 260 iterations from
// a penalty of 10, and 12 to 86 from this.
constexpr double kRelativePenalty = 100.0;

// Which piece of its function a row or bound is on.
enum class Piece : signed char {
  kClippedLow,   // t = -limit
  kLower,        // t = m, measured from the lower bound.
  kZero,         // t = 0
  kUpper,        // t = m, measured from the upper bound.
  kClippedHigh,  // t = limit
};
bool IsActive(Piece piece) {
  return piece == Piece::kLower || piece == Piece::kUpper;
}

// One penalty parameter, with the settings that govern it.
struct Parameter {
  double initial = kDefaultPenalty;  // 0 leaves it to ChooseParameters.
  double growth = 10.0;
  double max = 1e8;
  double required_reduction = 0.25;

  double rho = 10.0;
  double target = kInfinity;     // For the violation.
  double reference = kInfinity;  // Violation as this inner solve began.
  double last = kInfinity;       // One iteration ago.
  int missed = 0;          // Steps in a row that predicted missing the target.
  double violation = 0.0;  // Scratch space of Update.
};

Parameter FromHandling(const Handling& handling) {
  // Soft L1 rows can end up here although hard rows are exact.
  AugmentedLagrangian a;
  if (const auto* given = std::get_if<AugmentedLagrangian>(&handling)) {
    a = *given;
  }
  Parameter p;
  p.initial = a.initial_penalty;
  p.growth = a.growth;
  p.max = a.max_penalty;
  p.required_reduction = a.required_reduction;
  return p;
}

// Calls visit(row, col, value) for every stored entry.
template <typename Visit>
void ForEachEntry(const StoredMatrix& matrix, const Visit& visit) {
  if (matrix.is_dense()) {
    const auto dense = matrix.dense();
    for (Index j = 0; j < matrix.cols(); ++j) {
      for (Index i = 0; i < matrix.rows(); ++i) visit(i, j, dense(i, j));
    }
    return;
  }
  const SparseIndex& index = matrix.index();
  for (Index j = 0; j < index.cols; ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      visit(index.row[p], j, matrix.values()[index.position[p]]);
    }
  }
}

class AugmentedLagrangianHandler final : public ConstraintHandler {
 public:
  AugmentedLagrangianHandler(const SolverConfig& config,
                             const ProblemInfo& info,
                             const std::vector<RowTreatment>& treatments)
      : info_(info),
        tolerances_(config.tolerances),
        has_barrier_(std::holds_alternative<Barrier>(config.inequalities)),
        group_parameter_(info.groups.size(), -1) {
    for (Index i = 0; i < info.num_rows; ++i) {
      const RowTreatment& treatment = treatments[i];
      if (treatment.method != RowMethod::kAugmentedLagrangian) continue;
      const bool inequality = info.row_type[i] == RowType::kInequality;
      Row row{.index = i,
              .fixed_penalty = treatment.fixed_penalty,
              .limit = treatment.multiplier_limit,
              .projected = inequality && !treatment.barrier};
      const Handling& handling =
          info.role(i) == RowRole::kDynamics ? config.dynamics
          : inequality && !has_barrier_      ? config.inequalities
                                             : config.equalities;
      int& parameter = group_parameter_[info.row_group[i]];
      if (parameter < 0) {
        parameter = static_cast<int>(parameters_.size());
        parameters_.push_back(FromHandling(handling));
      }
      row.parameter = parameter;
      rows_.push_back(row);
    }
    if (IsAugmentedLagrangian(config.inequalities)) {
      for (Index j = 0; j < info.num_steps; ++j) {
        if (!info.fixed[j] && (info.has_lower(j) || info.has_upper(j))) {
          bounds_.push_back(j);
        }
      }
      if (!bounds_.empty()) {
        bound_parameter_ = static_cast<int>(parameters_.size());
        parameters_.push_back(FromHandling(config.inequalities));
      }
    }
    lambda_e_.setZero(static_cast<Index>(rows_.size()));
    z_e_.setZero(static_cast<Index>(bounds_.size()));
    row_plan_.resize(rows_.size());
    bound_plan_.resize(bounds_.size());
  }

  void SetWeights(const std::vector<RowTreatment>& treatments) override {
    for (Row& row : rows_) {
      row.fixed_penalty = treatments[row.index].fixed_penalty;
      row.limit = treatments[row.index].multiplier_limit;
    }
  }

  // A warm start brings multipliers. Penalties start afresh: solves raise them
  // and never lower them, and with good multipliers a high one only slows the
  // inner solves down. In a series of solves, each of which passed its
  // penalties on, they rose to their limit. A guess without multipliers may
  // choose the first penalties.
  void Initialize(const Trajectory* warm, const Values&, Iterate* it) override {
    tolerance_ = kFirstTolerance;
    planned_ = false;
    for (Parameter& p : parameters_) {
      p.rho = std::min(p.initial > 0.0 ? p.initial : kDefaultPenalty, p.max);
      p.target = kInfinity;
      p.reference = kInfinity;
      p.missed = 0;
    }
    lambda_e_.setZero();
    z_e_.setZero();
    has_given_penalties_ = false;
    if (warm == nullptr) return;

    // A barrier has set its own z by now.
    const bool has_multipliers =
        !it->lambda.isZero(0.0) ||
        (bound_parameter_ >= 0 &&
         !(it->z_lower.isZero(0.0) && it->z_upper.isZero(0.0)));
    if (!has_multipliers &&
        warm->penalties.size() == static_cast<Index>(group_parameter_.size())) {
      has_given_penalties_ = !warm->penalties.isZero(0.0);
      double largest = 0.0;
      for (size_t g = 0; g < group_parameter_.size(); ++g) {
        const double rho = warm->penalties[static_cast<Index>(g)];
        if (group_parameter_[g] < 0 || !(rho > 0.0)) continue;
        Parameter& p = parameters_[group_parameter_[g]];
        p.rho = std::min(rho, p.max);
        largest = std::max(largest, p.rho);
      }
      // Bounds have no group to store theirs in.
      if (bound_parameter_ >= 0 && largest > 0.0) {
        Parameter& p = parameters_[bound_parameter_];
        p.rho = std::min(largest, p.max);
      }
    }
    for (size_t k = 0; k < rows_.size(); ++k) {
      if (!Held(rows_[k])) {
        lambda_e_[k] = Valid(rows_[k], it->lambda[rows_[k].index]);
      }
    }
    if (bound_parameter_ >= 0) {
      for (size_t k = 0; k < bounds_.size(); ++k) {
        z_e_[k] = it->z_upper[bounds_[k]] - it->z_lower[bounds_[k]];
      }
    }
  }

  // Around a minimum with Hessian H, moving row i by one unit costs
  // 1 / (2 J_i H^-1 J_i'). Measuring penalties by that makes them independent
  // of the units of the objective, the variables and the rows of a group. Here
  // H is the diagonal of the residuals' Gauss-Newton matrix.
  //
  // This looks at each row alone. Dynamics link all rows of a control problem,
  // which makes them much softer than that: from such penalties, 65 of them
  // took 27% more iterations. They start from the default.
  void ChooseParameters(const Trajectory*,
                        const Derivatives& derivatives) override {
    if (has_given_penalties_) return;
    const Eigen::VectorXd& h = derivatives.gauss_newton_diagonal;
    if (std::none_of(parameters_.begin(), parameters_.end(),
                     [](const Parameter& p) { return p.initial == 0.0; }) ||
        std::holds_alternative<OcpLayout>(info_.layout) || h.size() == 0 ||
        !(h.maxCoeff() > 0.0)) {
      return;
    }
    // J_i H^-1 J_i'. Variables without curvature say nothing.
    Eigen::VectorXd give = Eigen::VectorXd::Zero(info_.num_rows);
    ForEachEntry(derivatives.jacobian, [&](Index i, Index j, double value) {
      if (!info_.fixed[j] && h[j] > 0.0) give[i] += value * value / h[j];
    });
    std::vector<std::vector<double>> wanted(parameters_.size());
    for (const Row& row : rows_) {
      if (row.fixed_penalty == 0.0 && give[row.index] > 0.0) {
        wanted[row.parameter].push_back(1.0 / give[row.index]);
      }
    }
    for (const Index j : bounds_) {
      if (h[j] > 0.0) wanted[bound_parameter_].push_back(h[j]);
    }
    for (size_t i = 0; i < parameters_.size(); ++i) {
      Parameter& p = parameters_[i];
      std::vector<double>& all = wanted[i];
      if (p.initial > 0.0 || all.empty()) continue;
      const auto middle = all.begin() + static_cast<Index>(all.size() / 2);
      std::nth_element(all.begin(), middle, all.end());
      if (std::isfinite(*middle))
        p.rho = std::min(kRelativePenalty * *middle, p.max);
    }
  }

  void UpdateSlacks(const Values& values, Iterate* it) const override {
    for (size_t k = 0; k < rows_.size(); ++k) {
      const Row& row = rows_[k];
      if (!row.projected) continue;
      const Index i = row.index;
      it->slack[i] = std::clamp(values.rows[i] + lambda_e_[k] / Rho(row),
                                info_.row_lower[i], info_.row_upper[i]);
    }
  }

  void SetHessianWeights(const Iterate& it, const Values& values,
                         VectorRef weights) const override {
    for (size_t k = 0; k < rows_.size(); ++k) {
      weights[rows_[k].index] = Evaluate(it, values, k).target;
    }
  }

  void AddMeasures(const Iterate& it, const Values& values,
                   Measures* measures) const override {
    double sum = 0.0;
    for (size_t k = 0; k < rows_.size(); ++k) {
      const Term t = Evaluate(it, values, k);
      sum += t.Value();
      if (rows_[k].fixed_penalty == 0.0 &&
          IsBehindWall(parameters_[rows_[k].parameter], t, lambda_e_[k])) {
        sum = kInfinity;
      }
    }
    for (size_t k = 0; k < bounds_.size(); ++k) {
      const Term t = AtBound(it, k);
      sum += t.Value();
      if (IsBehindWall(parameters_[bound_parameter_], t, z_e_[k])) {
        sum = kInfinity;
      }
    }
    measures->objective += sum;
  }

  bool PlanActiveSet(const Iterate& it, const Values& values,
                     const Step* step) override {
    // With a step or not, the sides are then fixed: a second-order correction
    // changes the values of rows, but not the matrix.
    const auto row_step = [&](Index i) {
      return step == nullptr ? 0.0 : step->jacobian_dx[i];
    };
    bool changed = false;
    const auto plan = [&](Piece next, Piece now, Piece* planned) {
      changed |= step != nullptr && next != (planned_ ? *planned : now);
      *planned = next;
    };
    for (size_t k = 0; k < rows_.size(); ++k) {
      if (!HasPieces(rows_[k])) continue;
      const Index i = rows_[k].index;
      plan(AtValue(k, values.rows[i] + row_step(i)).piece,
           AtValue(k, values.rows[i]).piece, &row_plan_[k]);
    }
    for (size_t k = 0; k < bounds_.size(); ++k) {
      const double dx = step == nullptr ? 0.0 : step->dx[bounds_[k]];
      plan(AtBound(it, k, dx).piece, AtBound(it, k).piece, &bound_plan_[k]);
    }
    planned_ = true;
    return changed;
  }

  void AddKkt(const Iterate& it, const Values& values, KktSystem* system,
              VectorRef rhs) const override {
    const Index n = info_.num_steps;
    for (size_t k = 0; k < rows_.size(); ++k) {
      const Row& row = rows_[k];
      const Index i = row.index;
      const Term t = Planned(it, values, k);
      if (!IsActive(t.piece)) {
        rhs[n + i] = t.target - it.lambda[i];
        if (system != nullptr) system->kinds[i] = RowKind::kInactive;
        continue;
      }
      if (HasPieces(row)) {
        rhs[n + i] = (it.lambda[i] - t.shifted) / t.rho;
      } else {
        // On top of -r and a barrier's terms.
        rhs[n + i] += (it.lambda[i] - lambda_e_[k]) / t.rho;
      }
      if (system == nullptr) continue;
      system->d[i] += 1.0 / t.rho;
      if (system->kinds[i] == RowKind::kExact) {
        system->kinds[i] = RowKind::kRegularized;
      }
    }
    for (size_t k = 0; k < bounds_.size(); ++k) {
      const Term t = PlannedBound(it, k);
      rhs[bounds_[k]] -= t.target;
      if (system != nullptr && IsActive(t.piece)) {
        system->diagonal[bounds_[k]] += t.rho;
      }
    }
  }

  void CompleteStep(const Iterate& it, const Values& values,
                    Step* step) const override {
    StepModel& model = step->model;
    // The residual changes by dr. Within one piece the model is quadratic.
    // Across pieces, this makes it exact for a full step.
    const auto add = [&model](const Term& before, const Term& after,
                              double dr) {
      model.linear += before.target * dr;
      if (before.piece != after.piece) {
        model.quadratic +=
            2.0 * (after.Value() - before.Value() - before.target * dr);
      } else if (IsActive(before.piece)) {
        model.quadratic += before.rho * dr * dr;
      }
    };
    for (size_t k = 0; k < rows_.size(); ++k) {
      const Row& row = rows_[k];
      const Index i = row.index;
      const Term now = Evaluate(it, values, k);
      // Slack and elastics are zero where they do not move.
      const double dr = step->jacobian_dx[i] - step->slack[i] - step->above[i] +
                        step->below[i];
      add(now,
          HasPieces(row) ? AtValue(k, values.rows[i] + step->jacobian_dx[i])
                         : now,
          dr);
    }
    for (size_t k = 0; k < bounds_.size(); ++k) {
      const Index j = bounds_[k];
      const double dx = step->dx[j];
      add(AtBound(it, k), AtBound(it, k, dx), dx);
      const Term t = PlannedBound(it, k);
      double after = IsActive(t.piece) ? t.target + t.rho * dx : 0.0;
      after = t.piece == Piece::kLower ? std::min(after, 0.0)
                                       : std::max(after, 0.0);
      step->z_upper[j] = std::max(after, 0.0) - it.z_upper[j];
      step->z_lower[j] = std::max(-after, 0.0) - it.z_lower[j];
    }
  }

  // The step's multipliers are those of a full step without surprises. If that
  // is what happened they are kept, as they lack the target's error of rho
  // times the roundoff of x.
  void StepAccepted(const Values&, Iterate* it) override {
    constexpr double kRoundoff = 8.0 * std::numeric_limits<double>::epsilon();
    for (size_t k = 0; k < bounds_.size(); ++k) {
      const Index j = bounds_[k];
      const double z = AtBound(*it, k).target;
      const double error =
          kRoundoff * bound_rho() * std::abs(it->x[info_.point_of_step[j]]);
      if (std::abs(it->z_upper[j] - it->z_lower[j] - z) > error) {
        SetBoundMultiplier(k, z, it);
      }
    }
  }

  bool Update(const ConstVectorRef& gradient, const Values& values,
              Iterate* it) override {
    MeasureViolations(*it, values);
    if (!IsSolved(gradient, values, *it)) {
      // A barrier ends inner solves early by itself, and there this lost 2 of
      // 90 control problems.
      return StopRunaway(it) || (!has_barrier_ && RaiseEarly(it));
    }

    // Estimates move with the old rho, before any rho is raised.
    bool changed = false;
    for (size_t k = 0; k < rows_.size(); ++k) {
      const Row& row = rows_[k];
      if (Held(row) || !MetTarget(parameters_[row.parameter])) continue;
      // Stationarity holds with lambda. The target is equal in theory, but
      // carries rho times the roundoff of c.
      const double next = Valid(row, it->lambda[row.index]);
      changed |= next != lambda_e_[k];
      lambda_e_[k] = next;
    }
    if (bound_parameter_ >= 0 && MetTarget(parameters_[bound_parameter_])) {
      for (size_t k = 0; k < bounds_.size(); ++k) {
        const Index j = bounds_[k];
        const double next = std::clamp(it->z_upper[j] - it->z_lower[j],
                                       -kLargestEstimate, kLargestEstimate);
        changed |= next != z_e_[k];
        z_e_[k] = next;
      }
    }
    for (Parameter& p : parameters_) {
      if (MetTarget(p)) {
        p.target = p.required_reduction * p.violation;
      } else if (p.violation > kMargin * tolerances_.primal && p.rho < p.max) {
        p.rho = std::min(p.growth * p.rho, p.max);
        changed = true;
      }
    }
    if (tolerance_ > SmallestTolerance()) {
      tolerance_ = std::max(SmallestTolerance(), kTighten * tolerance_);
      changed = true;
    }
    for (Parameter& p : parameters_) {
      p.reference = p.last = p.violation;
      p.missed = 0;
    }
    if (changed) SetBoundMultipliers(it);
    return changed;
  }

  void SaveParameters(Trajectory* trajectory) const override {
    for (size_t g = 0; g < group_parameter_.size(); ++g) {
      if (group_parameter_[g] >= 0) {
        trajectory->penalties[static_cast<Index>(g)] =
            parameters_[group_parameter_[g]].rho;
      }
    }
  }

 private:
  struct Row {
    Index index = 0;
    int parameter = 0;
    double fixed_penalty = 0.0;
    double limit = kInfinity;
    bool projected = false;  // An inequality without a barrier.
  };

  struct Term {
    double rho = 0.0;
    double shifted = 0.0;  // m
    double target = 0.0;   // t
    Piece piece = Piece::kZero;

    double Value() const { return target * (shifted - 0.5 * target) / rho; }
  };

  double Rho(const Row& row) const {
    return row.fixed_penalty > 0.0 ? row.fixed_penalty
                                   : parameters_[row.parameter].rho;
  }
  double bound_rho() const { return parameters_[bound_parameter_].rho; }
  // Whether its estimate stays at zero: a soft L2 row.
  static bool Held(const Row& row) { return row.fixed_penalty > 0.0; }

  // Otherwise the row is always active.
  static bool HasPieces(const Row& row) {
    return row.projected || row.limit < kInfinity;
  }

  // On a given piece, for a value of the row.
  Term OnPiece(size_t k, double value, Piece piece) const {
    const Row& row = rows_[k];
    Term t{.rho = Rho(row), .piece = piece};
    if (piece == Piece::kZero) return t;
    const bool lower = piece == Piece::kLower || piece == Piece::kClippedLow;
    const double bound =
        lower ? info_.row_lower[row.index] : info_.row_upper[row.index];
    t.shifted = t.rho * (value - bound) + lambda_e_[k];
    t.target = IsActive(piece) ? t.shifted : (lower ? -row.limit : row.limit);
    return t;
  }

  // Of a row with pieces. An equality at m = 0 is active.
  Term AtValue(size_t k, double value) const {
    const Row& row = rows_[k];
    const Term upper = OnPiece(k, value, Piece::kUpper);
    if (upper.shifted > 0.0 || (upper.shifted == 0.0 && !row.projected)) {
      return upper.shifted <= row.limit
                 ? upper
                 : OnPiece(k, value, Piece::kClippedHigh);
    }
    const Term lower = OnPiece(k, value, Piece::kLower);
    if (lower.shifted < 0.0) {
      return lower.shifted >= -row.limit
                 ? lower
                 : OnPiece(k, value, Piece::kClippedLow);
    }
    return OnPiece(k, value, Piece::kZero);
  }

  Term Evaluate(const Iterate& it, const Values& values, size_t k) const {
    const Row& row = rows_[k];
    if (HasPieces(row)) return AtValue(k, values.rows[row.index]);
    const double rho = Rho(row);
    const double m = rho * it.Residual(values, row.index) + lambda_e_[k];
    return {.rho = rho, .shifted = m, .target = m, .piece = Piece::kUpper};
  }

  // The term that the linear system uses.
  Term Planned(const Iterate& it, const Values& values, size_t k) const {
    if (!planned_ || !HasPieces(rows_[k])) return Evaluate(it, values, k);
    return OnPiece(k, values.rows[rows_[k].index], row_plan_[k]);
  }

  Term BoundOnPiece(double x, size_t k, Piece piece) const {
    const Index j = bounds_[k];
    Term t{.rho = bound_rho(), .piece = piece};
    if (piece == Piece::kZero) return t;
    const double bound =
        piece == Piece::kLower ? info_.lower[j] : info_.upper[j];
    t.shifted = t.target = t.rho * (x - bound) + z_e_[k];
    return t;
  }
  double PointOf(const Iterate& it, size_t k) const {
    return it.x[info_.point_of_step[bounds_[k]]];
  }
  // The bounds of one variable, after a step dx.
  Term AtBound(const Iterate& it, size_t k, double dx = 0.0) const {
    const double x = PointOf(it, k) + dx;
    const Term upper = BoundOnPiece(x, k, Piece::kUpper);
    if (upper.target > 0.0) return upper;
    const Term lower = BoundOnPiece(x, k, Piece::kLower);
    return lower.target < 0.0 ? lower : BoundOnPiece(x, k, Piece::kZero);
  }
  Term PlannedBound(const Iterate& it, size_t k) const {
    return planned_ ? BoundOnPiece(PointOf(it, k), k, bound_plan_[k])
                    : AtBound(it, k);
  }

  void SetBoundMultiplier(size_t k, double z, Iterate* it) const {
    it->z_upper[bounds_[k]] = std::max(z, 0.0);
    it->z_lower[bounds_[k]] = std::max(-z, 0.0);
  }
  void SetBoundMultipliers(Iterate* it) const {
    for (size_t k = 0; k < bounds_.size(); ++k) {
      SetBoundMultiplier(k, AtBound(*it, k).target, it);
    }
  }

  static bool IsBehindWall(const Parameter& p, const Term& t, double estimate) {
    return std::abs(t.target - estimate) >
           kWall * std::max(1.0, p.reference) * t.rho;
  }

  // For the current estimates. Includes complementarity.
  void MeasureViolations(const Iterate& it, const Values& values) {
    for (Parameter& p : parameters_) p.violation = 0.0;
    for (size_t k = 0; k < rows_.size(); ++k) {
      if (rows_[k].fixed_penalty > 0.0) continue;
      const Term t = Evaluate(it, values, k);
      Parameter& p = parameters_[rows_[k].parameter];
      p.violation =
          std::max(p.violation, std::abs(t.target - lambda_e_[k]) / t.rho);
    }
    for (size_t k = 0; k < bounds_.size(); ++k) {
      Parameter& p = parameters_[bound_parameter_];
      p.violation = std::max(p.violation,
                             std::abs(AtBound(it, k).target - z_e_[k]) / p.rho);
    }
  }

  // The step's multipliers predict the violation at the end of this inner
  // solve, to first order. If they keep missing the target, rho would be raised
  // then, so do it now.
  bool RaiseEarly(Iterate* it) {
    predicted_.assign(parameters_.size(), 0.0);
    for (size_t k = 0; k < rows_.size(); ++k) {
      if (rows_[k].fixed_penalty > 0.0) continue;
      double& v = predicted_[rows_[k].parameter];
      v = std::max(v, std::abs(it->lambda[rows_[k].index] - lambda_e_[k]) /
                          Rho(rows_[k]));
    }
    for (size_t k = 0; k < bounds_.size(); ++k) {
      const Index j = bounds_[k];
      double& v = predicted_[bound_parameter_];
      v = std::max(
          v, std::abs(it->z_upper[j] - it->z_lower[j] - z_e_[k]) / bound_rho());
    }
    bool changed = false;
    for (size_t i = 0; i < parameters_.size(); ++i) {
      Parameter& p = parameters_[i];
      const double target = std::max(
          p.target < kInfinity ? p.target : p.required_reduction * p.reference,
          kMargin * tolerances_.primal);
      p.missed = predicted_[i] > target ? p.missed + 1 : 0;
      if (p.missed < kPatience || p.rho >= p.max) continue;
      p.missed = 0;
      p.rho = std::min(p.growth * p.rho, p.max);
      changed = true;
    }
    if (changed) SetBoundMultipliers(it);
    return changed;
  }

  // Raises rho in the middle of an inner solve that leaves the constraints
  // behind.
  bool StopRunaway(Iterate* it) {
    bool changed = false;
    for (Parameter& p : parameters_) {
      if (p.reference == kInfinity) p.reference = p.violation;
      // Update is called again while anything changes, so equal is not growth.
      const bool grows = p.violation > p.last;
      p.last = p.violation;
      if (p.violation <= kRunaway * std::max(1.0, p.reference) || !grows ||
          p.rho >= p.max) {
        continue;
      }
      p.rho = std::min(p.growth * p.rho, p.max);
      p.last = kInfinity;  // Gives it a step.
      changed = true;
    }
    if (changed) SetBoundMultipliers(it);
    return changed;
  }

  // The closest value that a multiplier of this row can have.
  double Valid(const Row& row, double lambda) const {
    const double limit = std::min(row.limit, kLargestEstimate);
    const bool inequality = info_.row_type[row.index] == RowType::kInequality;
    const double low =
        inequality && !info_.row_has_lower(row.index) ? 0.0 : -limit;
    const double high =
        inequality && !info_.row_has_upper(row.index) ? 0.0 : limit;
    return std::clamp(lambda, low, high);
  }

  // At the largest rho, only the multipliers can still make progress.
  bool MetTarget(const Parameter& p) const {
    return p.rho >= p.max ||
           p.violation <= std::max(p.target, kMargin * tolerances_.primal);
  }

  double SmallestTolerance() const {
    return kMargin * std::min(tolerances_.dual, tolerances_.primal);
  }

  // As in the convergence test.
  double DualScale(const Iterate& it) const {
    double sum = 0.0;
    for (const Row& row : rows_) sum += std::abs(it.lambda[row.index]);
    for (const Index j : bounds_) sum += it.z_upper[j] + it.z_lower[j];
    const double count = static_cast<double>(rows_.size() + bounds_.size());
    return std::max(100.0, sum / std::max(1.0, count)) / 100.0;
  }

  // Whether the inner problem is solved to tolerance_: its gradient, with the
  // step's multipliers, and their distance to the targets.
  bool IsSolved(const ConstVectorRef& gradient, const Values& values,
                const Iterate& it) const {
    double tolerance = tolerance_;
    if (has_barrier_) {
      double violation = 0.0;
      for (const Parameter& p : parameters_) {
        violation = std::max(violation, p.violation);
      }
      tolerance = std::max(
          tolerance, std::min(kFirstTolerance, kErrorPerViolation * violation));
    }
    double gap = 0.0;
    for (size_t k = 0; k < rows_.size(); ++k) {
      const Term t = Evaluate(it, values, k);
      gap =
          std::max(gap, std::abs(it.lambda[rows_[k].index] - t.target) / t.rho);
    }
    if (!(gap <= tolerance)) return false;
    const double scale = DualScale(it);
    for (Index j = 0; j < info_.num_steps; ++j) {
      if (!info_.fixed[j] && !(std::abs(gradient[j]) <= tolerance * scale)) {
        return false;
      }
    }
    return true;
  }

  const ProblemInfo& info_;
  Tolerances tolerances_;
  bool has_barrier_ = false;
  std::vector<Row> rows_;
  std::vector<Index> bounds_;  // Step coordinates.
  std::vector<Parameter> parameters_;
  std::vector<int> group_parameter_;  // -1 for groups that are not ours.
  int bound_parameter_ = -1;

  // Estimates, in the order of rows_ and bounds_. Zero where they are held.
  Eigen::VectorXd lambda_e_;
  Eigen::VectorXd z_e_;
  double tolerance_ = kFirstTolerance;  // Of the current inner solve.

  std::vector<double> predicted_;

  // The pieces to use in the linear system, if planned_.
  bool has_given_penalties_ = false;
  bool planned_ = false;
  std::vector<Piece> row_plan_;
  std::vector<Piece> bound_plan_;
};

}  // namespace

std::unique_ptr<ConstraintHandler> MakeAugmentedLagrangianHandler(
    const SolverConfig& config, const ProblemInfo& info,
    const std::vector<RowTreatment>& treatments) {
  return std::make_unique<AugmentedLagrangianHandler>(config, info, treatments);
}

}  // namespace talweg
