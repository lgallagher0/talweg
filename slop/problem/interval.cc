#include "slop/problem/interval.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"

namespace slop {

using autodiff_internal::Scratch;

namespace {
MatrixRef Ref(Interval::Matrix& m) {
  return MatrixRef(m.data(), m.rows(), m.cols(), m.rows());
}

// Radau IIA: Y_i = X + h * sum_j kRadau[i][j] f(Y_j). The last row also has the
// weights of the step, so the last point is the new state.
constexpr Index kPoints = 3;
constexpr double kRoot6 = 2.449489742783178;
constexpr double kRadau[kPoints][kPoints] = {
    {(88 - 7 * kRoot6) / 360, (296 - 169 * kRoot6) / 1800,
     (-2 + 3 * kRoot6) / 225},
    {(296 + 169 * kRoot6) / 1800, (88 + 7 * kRoot6) / 360,
     (-2 - 3 * kRoot6) / 225},
    {(16 - kRoot6) / 36, (16 + kRoot6) / 36, 1.0 / 9}};

// Whether every coordinate is in exactly one part.
absl::Status ValidateParts(const Manifold& state) {
  std::vector<int> points(state.point_size()), steps(state.tangent_size());
  absl::Status status;
  const auto fail = [&](const auto&... message) {
    status = absl::InvalidArgumentError(
        absl::StrCat("ForEachPart of the state's manifold: ", message...));
  };
  const auto count = [&](const char* kind, Index first, Index size,
                         std::vector<int>& parts) {
    for (Index i = first; i < first + size; ++i) {
      if (i >= 0 && i < static_cast<Index>(parts.size())) {
        ++parts[i];
      } else {
        fail("there is no ", kind, " coordinate ", i);
      }
    }
  };
  state.ForEachPart([&](const Manifold& part, Index point, Index step) {
    count("point", point, part.point_size(), points);
    count("step", step, part.tangent_size(), steps);
  });
  const auto check = [&](const char* kind, const std::vector<int>& parts) {
    for (size_t i = 0; i < parts.size() && status.ok(); ++i) {
      if (parts[i] != 1)
        fail(kind, " coordinate ", i, " is in ", parts[i], " parts, not in 1");
    }
  };
  check("point", points);
  check("step", steps);
  return status;
}

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr int kNewtonIterations = 20;
// Newton's method ends once no state changes by more than this, relative to the
// larger of the state and 1.
constexpr double kNewtonTolerance = 1e-9;
// Added to that limit, relative to the largest state, whose roundoff can reach
// the others.
constexpr double kNewtonRoundoff = 1e-14;

}  // namespace

const Interval::Tableau Interval::kEuler = {1, {}, {1.0}, 1.0};
const Interval::Tableau Interval::kHeun = {2, {1.0}, {1.0, 1.0}, 2.0};
const Interval::Tableau Interval::kRk4 = {
    4, {0.5, 0.5, 1.0}, {1.0, 2.0, 2.0, 1.0}, 6.0};

Interval::Interval(std::shared_ptr<const StageTerm> rate, StepLength h,
                   Scheme scheme, int steps, bool is_acceleration)
    : rate_(std::move(rate)),
      h_(h),
      scheme_(scheme),
      steps_(steps),
      is_acceleration_(is_acceleration),
      tableau_(scheme == Scheme::kRk4    ? kRk4
               : scheme == Scheme::kHeun ? kHeun
                                         : kEuler) {
  if (is_implicit()) tableau_.size = kPoints;
}

double Interval::RadauWeight(Index i) { return kRadau[kPoints - 1][i - 1]; }

Index Interval::Pass::Size(const Interval& interval, Index num_steps,
                           bool with_derivatives) {
  const Index nx = interval.state_size();
  const Index block = with_derivatives ? (2 + 2 * num_steps) * nx +
                                             interval.rate_->size() * num_steps
                                       : 2 * nx;
  if (interval.state_)
    return (interval.point_size() + (with_derivatives ? nx * num_steps : 0)) *
           (interval.num_evaluations() + 1);
  return block * (interval.num_evaluations() + 1);
}

Interval::Pass::Pass(const Interval& interval, Index num_steps,
                     bool with_derivatives, double* memory)
    : nx(interval.state_size()),
      n(num_steps),
      points_(interval.point_size()),
      point_offset_(interval.state_ ? points_ : 2 * nx),
      m_(interval.rate_->size()),
      block_(Size(interval, num_steps, with_derivatives) /
             (interval.num_evaluations() + 1)),
      memory_(memory) {}

absl::Status Interval::Validate(const StageStructure& stage) const {
  if (stage.next_state &&
      (stage.next_state->is_euclidean() != stage.state->is_euclidean() ||
       stage.next_state->tangent_size() != stage.state->tangent_size())) {
    return absl::InvalidArgumentError(
        "integration requires matching state manifolds");
  }
  if (!state_ && !stage.state->is_euclidean()) {
    return absl::InvalidArgumentError(
        "on a manifold, an integration has to be given to SetDynamics itself");
  }
  if (state_ && state_size() == 0) {
    return absl::InvalidArgumentError(
        "integration needs a nonempty tangent space");
  }
  if (state_) {
    if (absl::Status status = ValidateParts(*state_); !status.ok())
      return status;
  }
  if (stage.state->tangent_size() != state_size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        is_acceleration_ ? "the acceleration has size " : "the rate has size ",
        rate_->size(), ", which does not fit a state of size ",
        stage.state->tangent_size()));
  }
  if (state_ && stage.next_state &&
      stage.next_state->point_size() == point_size()) {
    for (Index i = 0; i < point_size(); ++i) {
      if (state_->FlatCoordinate(i) != stage.next_state->FlatCoordinate(i))
        return absl::InvalidArgumentError(
            "integration requires matching state coordinates");
    }
  }
  if (state_ && is_acceleration_) {
    const Index m = rate_->size();
    for (Index i = 0; i < m; ++i) {
      if (state_->FlatCoordinate(point_size() - m + i) != m + i)
        return absl::InvalidArgumentError(
            "acceleration requires a Euclidean velocity block");
    }
  }
  if (steps_ < 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("the number of steps must be positive, not ", steps_));
  }
  if (scheme_ == Scheme::kSemiImplicitEuler && !is_acceleration_) {
    return absl::InvalidArgumentError(
        "semi-implicit Euler needs IntegrateAcceleration");
  }
  if (is_implicit() && !rate_->has_jacobian()) {
    return absl::InvalidArgumentError(
        "kRadau5 needs a rate that supplies its Jacobian");
  }
  if (absl::Status status = h_.Validate(stage); !status.ok()) return status;
  return rate_->Validate(stage);
}

void Interval::EvaluateRate(const StagePoint& at, SharedAt shared, Index e,
                            bool differentiate, const Pass& pass) const {
  const Index m = rate_->size();
  Vector point = pass.Point(e);
  Vector rate = pass.Rate(e);
  if (is_acceleration_) rate.head(m) = point.tail(m);
  const StagePoint inside = {at.index, point, at.u, at.parameters};
  if (!differentiate) {
    rate_->Evaluate(inside, shared(e, inside), rate.tail(m), nullptr);
    return;
  }
  Matrix jacobian = pass.FunctionJacobian(e);
  jacobian.setZero();
  MatrixRef ref = Ref(jacobian);
  rate_->Evaluate(inside, shared(e, inside), rate.tail(m), &ref);
  if (!is_implicit()) ChainRate(e, pass);
}

// The rate's derivatives by z, from those by its own arguments.
void Interval::ChainRate(Index e, const Pass& pass) const {
  const Index m = rate_->size();
  const Index nx = pass.nx;
  const Matrix jacobian = pass.FunctionJacobian(e);
  Matrix d_point = pass.PointJacobian(e);
  Matrix d_rate = pass.RateJacobian(e);
  if (is_acceleration_) d_rate.topRows(m) = d_point.bottomRows(m);
  auto d_function = d_rate.bottomRows(m);
  if (e == 0) {
    d_function = jacobian;
  } else {
    d_function.noalias() = jacobian.leftCols(nx) * d_point;
    d_function.rightCols(pass.n - nx) += jacobian.rightCols(pass.n - nx);
  }
}

void Interval::Run(const StagePoint& at, SharedAt shared, bool points_are_known,
                   bool differentiate, const Pass& pass) const {
  if (state_) return RunManifold(at, shared, differentiate, pass);
  const double h = StepSize(at);
  const double dh = h_.factor() / steps_;
  const Index column = h_.is_variable() ? h_.Column(at) : -1;
  // Sets point `to` to point `from` + scale * h * rate.
  const auto advance = [&](Index from, double scale, const auto& rate,
                           const auto& d_rate, Index to) {
    if (!points_are_known) {
      pass.Point(to) = pass.Point(from) + (scale * h) * rate;
    }
    if (!differentiate) return;
    Matrix d_to = pass.PointJacobian(to);
    d_to = pass.PointJacobian(from) + (scale * h) * d_rate;
    if (column >= 0) d_to.col(column) += (scale * dh) * rate;
  };

  if (!points_are_known) pass.Point(0) = at.x;
  if (differentiate) pass.PointJacobian(0).setIdentity();
  for (Index first = 0; first < num_evaluations(); first += tableau_.size) {
    const Index next = first + tableau_.size;
    if (is_implicit()) {
      if (!points_are_known && !SolveStep(at, shared, first, pass)) {
        for (Index e = first + 1; e <= num_evaluations(); ++e) {
          pass.Point(e).setConstant(kNan);
        }
        points_are_known = true;
      }
      if (differentiate) DifferentiateStep(at, first, pass);
      continue;
    }
    for (Index i = 0; i < tableau_.size; ++i) {
      EvaluateRate(at, shared, first + i, differentiate, pass);
      if (i + 1 == tableau_.size) break;
      advance(first, tableau_.link[i], pass.Rate(first + i),
              pass.RateJacobian(first + i), first + i + 1);
    }
    if (scheme_ == Scheme::kSemiImplicitEuler) {
      // The new velocity is found first, and then moves the position.
      const Index m = rate_->size();
      Vector from = pass.Point(first);
      Vector to = pass.Point(next);
      if (!points_are_known) {
        to.tail(m) = from.tail(m) + h * pass.Rate(first).tail(m);
        to.head(m) = from.head(m) + h * to.tail(m);
      }
      if (!differentiate) continue;
      Matrix d_from = pass.PointJacobian(first);
      Matrix d_to = pass.PointJacobian(next);
      d_to.bottomRows(m) =
          d_from.bottomRows(m) + h * pass.RateJacobian(first).bottomRows(m);
      if (column >= 0) {
        d_to.col(column).tail(m) += dh * pass.Rate(first).tail(m);
      }
      d_to.topRows(m) = d_from.topRows(m) + h * d_to.bottomRows(m);
      if (column >= 0) d_to.col(column).head(m) += dh * to.tail(m);
    } else if (tableau_.size == 1) {
      advance(first, 1.0, pass.Rate(first), pass.RateJacobian(first), next);
    } else {
      // The next point's rate is not known yet, so its place is free.
      Vector sum = pass.Rate(next);
      sum = pass.Rate(first);
      for (Index i = 1; i < tableau_.size; ++i) {
        sum += tableau_.weight[i] * pass.Rate(first + i);
      }
      if (differentiate) {
        Matrix d_sum = pass.RateJacobian(next);
        d_sum = pass.RateJacobian(first);
        for (Index i = 1; i < tableau_.size; ++i) {
          d_sum += tableau_.weight[i] * pass.RateJacobian(first + i);
        }
      }
      advance(first, 1.0 / tableau_.divisor, sum, pass.RateJacobian(next),
              next);
    }
  }
}

// The matrix of Newton's method for the points of a step, and of their
// derivatives: I - h * kRadau[i][j] * df/dY_j.
void Interval::FactorNewton(double h, Index first, const Pass& pass,
                            Factors& factors) const {
  const Index m = rate_->size();
  const Index nx = pass.nx;
  Scratch<double> memory(kPoints * nx * kPoints * nx);
  Matrix matrix(memory.data(), kPoints * nx, kPoints * nx);
  matrix.setIdentity();
  for (Index j = 0; j < kPoints; ++j) {
    const Matrix jacobian = pass.FunctionJacobian(first + 1 + j);
    for (Index i = 0; i < kPoints; ++i) {
      const double scale = h * kRadau[i][j];
      auto block = matrix.block(i * nx, j * nx, nx, nx);
      block.bottomRows(m) -= scale * jacobian.leftCols(nx);
      if (is_acceleration_) {
        block.topRightCorner(m, m).diagonal().array() -= scale;
      }
    }
  }
  factors.compute(matrix);
}

// Newton's method, from the state at the start. Leaves the rates of the points
// and their Jacobians. Returns false if it does not converge.
bool Interval::SolveStep(const StagePoint& at, SharedAt shared, Index first,
                         const Pass& pass) const {
  const double h = StepSize(at);
  const Index nx = pass.nx;
  Scratch<Factors> factors(1);
  Scratch<double> memory(2 * kPoints * nx);
  Vector residual(memory.data(), kPoints * nx);
  Vector change(residual.data() + kPoints * nx, kPoints * nx);
  const auto evaluate = [&] {
    for (Index i = 1; i <= kPoints; ++i) {
      EvaluateRate(at, shared, first + i, true, pass);
    }
  };
  for (Index i = 1; i <= kPoints; ++i) {
    pass.Point(first + i) = pass.Point(first);
  }
  for (int iteration = 0; iteration < kNewtonIterations; ++iteration) {
    evaluate();
    for (Index i = 0; i < kPoints; ++i) {
      auto r = residual.segment(i * nx, nx);
      r = pass.Point(first + 1 + i) - pass.Point(first);
      for (Index j = 0; j < kPoints; ++j) {
        r -= (h * kRadau[i][j]) * pass.Rate(first + 1 + j);
      }
    }
    FactorNewton(h, first, pass, factors[0]);
    SolveIntervalSystem(factors[0], residual, change);
    if (!change.allFinite()) return false;
    double largest = largest_base_;
    for (Index i = 0; i < kPoints; ++i) {
      Vector point = pass.Point(first + 1 + i);
      point -= change.segment(i * nx, nx);
      largest = std::max(largest, point.lpNorm<Eigen::Infinity>());
    }
    bool is_done = true;
    for (Index i = 0; i < kPoints; ++i) {
      const Vector point = pass.Point(first + 1 + i);
      is_done &= (change.segment(i * nx, nx).array().abs() <=
                  kNewtonTolerance * point.array().abs().max(1.0) +
                      kNewtonRoundoff * largest)
                     .all();
    }
    if (is_done) {
      evaluate();
      return true;
    }
  }
  return false;
}

// By the implicit function theorem.
void Interval::DifferentiateStep(const StagePoint& at, Index first,
                                 const Pass& pass) const {
  const double h = StepSize(at);
  const Index m = rate_->size();
  const Index nx = pass.nx;
  const Index n = pass.n;
  Scratch<Factors> factors(1);
  FactorNewton(h, first, pass, factors[0]);
  Scratch<double> memory(2 * kPoints * nx * n);
  Matrix right(memory.data(), kPoints * nx, n);
  Matrix solution(right.data() + kPoints * nx * n, kPoints * nx, n);
  for (Index i = 0; i < kPoints; ++i) {
    auto rows = right.middleRows(i * nx, nx);
    rows = pass.PointJacobian(first);
    for (Index j = 0; j < kPoints; ++j) {
      const double a = kRadau[i][j];
      rows.bottomRows(m).rightCols(n - nx) +=
          (h * a) * pass.FunctionJacobian(first + 1 + j).rightCols(n - nx);
      if (h_.is_variable()) {
        rows.col(h_.Column(at)) +=
            (a * h_.factor() / steps_) * pass.Rate(first + 1 + j);
      }
    }
  }
  SolveIntervalSystem(factors[0], right, solution);
  for (Index i = 0; i < kPoints; ++i) {
    pass.PointJacobian(first + 1 + i) = solution.middleRows(i * nx, nx);
    ChainRate(first + 1 + i, pass);
  }
}

// Multipliers go back through the steps, from the weights of the last state to
// each evaluation of the rate.
void Interval::AddHessian(
    const StagePoint& at, SharedAt shared, const Pass& pass,
    const ConstVectorRef& weights,
    absl::FunctionRef<void(Index e, VectorRef gradient)> add_gradient,
    MatrixRef hessian) const {
  const double h = StepSize(at);
  const bool has_products = HessianNeedsJacobians();
  const Index m = rate_->size();
  const Index nx = pass.nx;
  const Index n = pass.n;
  const Index rest = n - nx;
  auto out = hessian.dense();

  Scratch<double> memory(4 * nx + m + n + 2 * n * n);
  Vector lambda(memory.data(), nx);  // Of the state after the current step.
  Vector before(lambda.data() + nx, nx);
  Vector nu(before.data() + nx, nx);  // Of a rate, divided by h.
  Vector eta(nu.data() + nx, nx);     // Of the point it was evaluated at.
  Vector function_weights(eta.data() + nx, m);
  Vector slope(function_weights.data() + m, n);  // D of d(lambda' x) / dh.
  Matrix inner(slope.data() + n, n, n);
  Matrix product(inner.data() + n * n, n, n);
  lambda = weights;
  add_gradient(num_evaluations(), lambda);
  slope.setZero();

  // Adds what evaluation e contributes, and sets eta.
  const auto go_back = [&](Index e) {
    if (h_.is_variable()) {
      slope.noalias() += pass.RateJacobian(e).transpose() * nu;
    }
    function_weights = h * nu.tail(m);
    if (has_products) {
      eta.noalias() =
          pass.FunctionJacobian(e).leftCols(nx).transpose() * function_weights;
      if (is_acceleration_) eta.tail(m) += h * nu.head(m);
    }
    const StagePoint inside = {at.index, pass.Point(e), at.u, at.parameters};
    if (e == 0) {  // The point is x itself.
      rate_->AddHessian(inside, shared(e, inside), function_weights, hessian);
      return;
    }
    inner.setZero();
    rate_->AddHessian(inside, shared(e, inside), function_weights, Ref(inner));
    inner.triangularView<Eigen::StrictlyUpper>() = inner.transpose();
    const Matrix d_point = pass.PointJacobian(e);
    product.noalias() = inner.leftCols(nx) * d_point;
    product.rightCols(rest) += inner.rightCols(rest);
    inner.noalias() = d_point.transpose() * product.topRows(nx);
    inner.bottomRows(rest) += product.bottomRows(rest);
    out.triangularView<Eigen::Lower>() += inner;
  };

  for (Index first = num_evaluations() - tableau_.size; first >= 0;
       first -= tableau_.size) {
    if (is_implicit()) {
      // Of the equations that define the step's points.
      Scratch<Factors> factors(1);
      FactorNewton(h, first, pass, factors[0]);
      Scratch<double> step_memory(2 * kPoints * nx);
      Vector right(step_memory.data(), kPoints * nx);
      Matrix mu(right.data() + kPoints * nx, nx, kPoints);
      right.setZero();
      for (Index i = 0; i + 1 < kPoints; ++i) {
        add_gradient(first + 1 + i, right.segment(i * nx, nx));
      }
      right.tail(nx) = lambda;
      const auto& lu = factors[0].matrixLU();
      lu.triangularView<Eigen::Upper>().transpose().solveInPlace(right);
      lu.triangularView<Eigen::UnitLower>().transpose().solveInPlace(right);
      const auto& order = factors[0].permutationP().indices();
      for (Index i = 0; i < right.size(); ++i) mu.data()[i] = right[order[i]];
      for (Index j = 0; j < kPoints; ++j) {
        nu.setZero();
        for (Index i = 0; i < kPoints; ++i) nu += kRadau[i][j] * mu.col(i);
        go_back(first + 1 + j);
      }
      lambda = mu.rowwise().sum();
      if (first > 0) add_gradient(first, lambda);
      continue;
    }
    before = lambda;
    if (scheme_ == Scheme::kSemiImplicitEuler) {
      nu.head(m).setZero();
      nu.tail(m) = lambda.tail(m) + h * lambda.head(m);
      if (h_.is_variable()) {
        slope.noalias() +=
            pass.PointJacobian(first + 1).bottomRows(m).transpose() *
            lambda.head(m);
      }
      go_back(first);
      if (first == 0) break;
      before.tail(m) += h * lambda.head(m);
      before += eta;
    } else {
      for (Index i = tableau_.size - 1; i >= 0; --i) {
        nu = (tableau_.weight[i] / tableau_.divisor) * lambda;
        if (i + 1 < tableau_.size) nu += tableau_.link[i] * eta;
        go_back(first + i);
        if (has_products) before += eta;
      }
    }
    if (first > 0) add_gradient(first, before);
    lambda = before;
  }

  if (!h_.is_variable()) return;
  const double dh = h_.factor() / steps_;
  const Index column = h_.Column(at);
  out.row(column).head(column) += dh * slope.head(column).transpose();
  out.col(column).tail(n - column) += dh * slope.tail(n - column);
  out(column, column) += dh * slope[column];
}

}  // namespace slop
