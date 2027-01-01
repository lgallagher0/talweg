#include "slop/algorithms/interior_point/barrier_handler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace slop {
namespace {

constexpr double kDamping = 1e-5;
constexpr double kInitialMultiplier = 1.0;
// Multipliers larger than this after restoration are not worth keeping.
constexpr double kLargestKeptMultiplier = 1e3;
// Larger multipliers are taken as a sign that the feasible set has no interior.
// With 1e8 or 1e6, more bounds move and the CUTEst problem QPCBOEI1 does not
// converge.
constexpr double kNoInterior = 1e10;

bool HasMultipliers(const Iterate& it) {
  return !it.lambda.isZero(0.0) || !it.z_lower.isZero(0.0) ||
         !it.z_upper.isZero(0.0);
}

}  // namespace

BarrierHandler::BarrierHandler(const Barrier& options,
                               const Tolerances& tolerances,
                               const ProblemInfo& info,
                               const std::vector<RowTreatment>& treatments)
    : options_(options),
      tolerances_(tolerances),
      info_(info),
      weights_(info.num_rows, 0.0),
      is_exact_(info.num_rows, 0),
      is_elastic_(info.num_rows, 0),
      mu_(options.mu0),
      push_(options.bound_push) {
  const auto add = [](Index index, Index point, bool lower, bool upper,
                      std::vector<Bound>& bounds) {
    if (!lower && !upper) return;
    const double damping = lower == upper ? 0.0 : lower ? kDamping : -kDamping;
    bounds.push_back({.index = index,
                      .point = point,
                      .has_lower = lower,
                      .has_upper = upper,
                      .damping = damping});
  };
  for (Index j = 0; j < info.num_steps; ++j) {
    if (info.fixed[j] || info.point_of_step[j] < 0) continue;
    add(j, info.point_of_step[j], info.has_lower(j), info.has_upper(j),
        variables_);
  }
  for (Index i = 0; i < info.num_rows; ++i) {
    const RowTreatment& row = treatments[i];
    is_exact_[i] = row.method == RowMethod::kExact;
    if (row.barrier) {
      add(i, i, info.row_has_lower(i), info.row_has_upper(i), slacks_);
    }
    if (row.elastic) {
      elastics_.push_back(i);
      weights_[i] = row.weight;
      is_elastic_[i] = 1;
    }
  }
  ResetBounds();
}

void BarrierHandler::SetWeights(const std::vector<RowTreatment>& treatments) {
  for (const Index i : elastics_) weights_[i] = treatments[i].weight;
}

void BarrierHandler::ResetBounds() {
  for (Bound& b : variables_) {
    b.lower = info_.lower[b.index];
    b.upper = info_.upper[b.index];
  }
  for (Bound& b : slacks_) {
    b.lower = info_.row_lower[b.index];
    b.upper = info_.row_upper[b.index];
  }
}

double BarrierHandler::FinalMu() const {
  // Products of the user's problem are objective_scale times smaller. The
  // factor leaves room for the error of the last inner problem.
  return info_.objective_scale * tolerances_.complementarity /
         (options_.subproblem_tolerance + 1.0);
}

double BarrierHandler::SmallestGap(double bound) const {
  return std::numeric_limits<double>::epsilon() *
         std::max(std::min(1.0, mu_), std::abs(bound));
}

double BarrierHandler::FractionToBoundary() const {
  return std::max(options_.min_fraction_to_boundary, 1.0 - mu_);
}

double BarrierHandler::Push(double value, const Bound& b) const {
  const auto [lower, upper] = std::pair(b.lower, b.upper);
  const double gap = upper - lower;  // Perhaps infinite.
  if (lower > -kInfinity) {
    const double push = std::min(push_ * std::max(1.0, std::abs(lower)),
                                 options_.bound_fraction * gap);
    value = std::max(value, lower + push);
  }
  if (upper < kInfinity) {
    const double push = std::min(push_ * std::max(1.0, std::abs(upper)),
                                 options_.bound_fraction * gap);
    value = std::min(value, upper - push);
  }
  return value;
}

template <typename IterateType, typename Visitor>
void BarrierHandler::ForEachPair(IterateType& it, const Visitor& visit) const {
  for (const Bound& b : variables_) {
    const double x = it.x[b.point];
    if (b.has_lower) visit(x - b.lower, it.z_lower[b.index]);
    if (b.has_upper) visit(b.upper - x, it.z_upper[b.index]);
  }
  for (const Bound& b : slacks_) {
    const Index i = b.index;
    const double s = it.slack[i];
    if (b.has_lower) visit(s - b.lower, it.slack_z_lower[i]);
    if (b.has_upper) visit(b.upper - s, it.slack_z_upper[i]);
  }
  for (const Index i : elastics_) {
    visit(it.above[i], it.above_z[i]);
    visit(it.below[i], it.below_z[i]);
  }
}

void BarrierHandler::PreparePoint(const Trajectory* warm, Iterate* it) {
  ResetBounds();
  push_ = options_.bound_push;
  if (warm != nullptr && HasMultipliers(*it)) {
    push_ = std::min(push_, std::sqrt(std::max(warm->barrier, FinalMu())));
  }
  for (const Bound& b : variables_) {
    double& x = it->x[b.point];
    x = Push(x, b);
  }
}

void BarrierHandler::Initialize(const Trajectory* warm, const Values& values,
                                Iterate* it) {
  mu_ = options_.mu0;
  if (warm != nullptr && warm->barrier > 0.0) {
    mu_ = std::max(warm->barrier, FinalMu());
  }
  for (const Bound& b : slacks_) {
    const Index i = b.index;
    it->slack[i] = Push(values.rows[i], b);
    // A warm start knows lambda, which is their difference.
    if (b.has_lower) it->slack_z_lower[i] = std::max(0.0, -it->lambda[i]);
    if (b.has_upper) it->slack_z_upper[i] = std::max(0.0, it->lambda[i]);
  }
  if (warm != nullptr && warm->barrier <= 0.0) {
    double sum = 0.0;
    Index count = 0;
    // Elastics are not set yet.
    for (const Index i : elastics_) it->above_z[i] = it->below_z[i] = 0.0;
    ForEachPair(*it, [&](double gap, double z) {
      if (z == 0.0) return;
      sum += gap * z;
      ++count;
    });
    if (count > 0) {
      const double mean = sum / static_cast<double>(count);
      mu_ = std::clamp(mean, FinalMu(), std::max(FinalMu(), options_.mu0));
    }
  }
  SetElastics(values, it);
  ForEachPair(*it, [&](double gap, double& z) {
    if (z == 0.0) z = warm == nullptr ? kInitialMultiplier : mu_ / gap;
  });
  StepAccepted(values, it);
}

void BarrierHandler::SetElastics(const Values& values, Iterate* it) const {
  for (const Index i : elastics_) {
    // Minimizes w * (a + b) - mu * (log(a) + log(b)) subject to a - b = r.
    const double r = values.rows[i] - it->slack[i];
    const double w = weights_[i];
    const double half = 0.5 * std::abs(r);
    const double t = mu_ / (2.0 * w);
    // The smaller one of the two, without cancellation.
    const double root = std::sqrt(half * half + t * t);
    const double smaller = t + (half > 0.0 ? t * t / (root + half) : root);
    const double larger = smaller + std::abs(r);
    it->above[i] = r > 0.0 ? larger : smaller;
    it->below[i] = r > 0.0 ? smaller : larger;
    it->above_z[i] = mu_ / it->above[i];
    it->below_z[i] = mu_ / it->below[i];
  }
}

BarrierHandler::Terms BarrierHandler::BoundTerms(const Bound& b, double value,
                                                 double z_lower,
                                                 double z_upper) const {
  Terms t{.sigma = 0.0, .gradient = b.damping * mu_};
  if (b.has_lower) {
    const double gap = value - b.lower;
    t.sigma += z_lower / gap;
    t.gradient -= mu_ / gap;
  }
  if (b.has_upper) {
    const double gap = b.upper - value;
    t.sigma += z_upper / gap;
    t.gradient += mu_ / gap;
  }
  return t;
}

BarrierHandler::Terms BarrierHandler::VariableTerms(const Iterate& it,
                                                    const Bound& b) const {
  const Index j = b.index;
  return BoundTerms(b, it.x[b.point], it.z_lower[j], it.z_upper[j]);
}

BarrierHandler::Terms BarrierHandler::SlackTerms(const Iterate& it,
                                                 const Bound& b) const {
  const Index i = b.index;
  return BoundTerms(b, it.slack[i], it.slack_z_lower[i], it.slack_z_upper[i]);
}

BarrierHandler::Terms BarrierHandler::AboveTerms(const Iterate& it,
                                                 Index i) const {
  return {.sigma = it.above_z[i] / it.above[i],
          .gradient = weights_[i] - it.lambda[i] - mu_ / it.above[i]};
}

BarrierHandler::Terms BarrierHandler::BelowTerms(const Iterate& it,
                                                 Index i) const {
  return {.sigma = it.below_z[i] / it.below[i],
          .gradient = weights_[i] + it.lambda[i] - mu_ / it.below[i]};
}

void BarrierHandler::AddMeasures(const Iterate& it, const Values&,
                                 Measures* measures) const {
  double logs = 0.0;
  double damping = 0.0;
  // Rounding can put a variable on its bound. StepAccepted then moves the
  // bound, so such a point is valid.
  const auto add_log = [&](double gap, double bound) {
    const double smallest = SmallestGap(bound);
    logs += std::log(gap > -smallest ? std::max(gap, smallest) : gap);
  };
  const auto add = [&](const Bound& b, double value) {
    if (b.has_lower) add_log(value - b.lower, b.lower);
    if (b.has_upper) add_log(b.upper - value, b.upper);
    if (b.damping == 0.0) return;
    damping += b.has_lower ? value - b.lower : b.upper - value;
  };
  for (const Bound& b : variables_) add(b, it.x[b.point]);
  for (const Bound& b : slacks_) add(b, it.slack[b.point]);
  for (const Index i : elastics_) {
    logs += std::log(it.above[i]) + std::log(it.below[i]);
  }
  measures->objective += mu_ * (kDamping * damping - logs);
  for (const Index i : elastics_) {
    measures->objective += weights_[i] * (it.above[i] + it.below[i]);
  }
}

void BarrierHandler::AddKkt(const Iterate& it, const Values&, KktSystem* system,
                            VectorRef rhs) const {
  for (const Bound& b : variables_) {
    const Terms t = VariableTerms(it, b);
    rhs[b.index] -= t.gradient;
    if (system != nullptr) system->diagonal[b.index] += t.sigma;
  }
  auto rhs_rows = rhs.tail(info_.num_rows);
  const auto add_row = [&](Index i, double d, double r) {
    rhs_rows[i] += r;
    if (system == nullptr) return;
    system->d[i] += d;
    system->kinds[i] = RowKind::kRegularized;
  };
  for (const Bound& b : slacks_) {
    const Index i = b.index;
    const Terms t = SlackTerms(it, b);
    add_row(i, 1.0 / t.sigma, (it.lambda[i] - t.gradient) / t.sigma);
  }
  for (const Index i : elastics_) {
    const Terms above = AboveTerms(it, i);
    const Terms below = BelowTerms(it, i);
    // Riccati divides by it, and loses all digits if it is as small as 1e-13.
    add_row(i, std::max(1e-10, 1.0 / above.sigma + 1.0 / below.sigma),
            below.gradient / below.sigma - above.gradient / above.sigma);
  }
}

void BarrierHandler::CompleteStep(const Iterate& it, const Values& values,
                                  Step* step) const {
  const double fraction = FractionToBoundary();
  // One gap and its multiplier. Returns the multiplier's step.
  const auto pair = [&](double gap, double z, double d_gap) {
    const double dz = (mu_ - z * d_gap) / gap - z;
    if (d_gap < 0.0) {
      step->max_primal = std::min(step->max_primal, -fraction * gap / d_gap);
    }
    if (dz < 0.0) step->max_dual = std::min(step->max_dual, -fraction * z / dz);
    return dz;
  };
  StepModel& model = step->model;
  for (const Bound& b : variables_) {
    const Index j = b.index;
    const double dx = step->dx[j];
    const Terms t = VariableTerms(it, b);
    model.linear += t.gradient * dx;
    model.quadratic += t.sigma * dx * dx;
    const double x = it.x[b.point];
    if (b.has_lower) {
      step->z_lower[j] = pair(x - b.lower, it.z_lower[j], dx);
    }
    if (b.has_upper) {
      step->z_upper[j] = pair(b.upper - x, it.z_upper[j], -dx);
    }
  }
  for (const Bound& b : slacks_) {
    const Index i = b.index;
    const Terms t = SlackTerms(it, b);
    // Both formulas agree in exact arithmetic. The second one keeps the row
    // satisfied, while the first keeps errors away from the multipliers.
    double ds = (step->lambda[i] + it.lambda[i] - t.gradient) / t.sigma;
    if (t.sigma < 1.0 && is_exact_[i] && !is_elastic_[i]) {
      ds = it.Residual(values, i) + step->jacobian_dx[i];
    }
    step->slack[i] = ds;
    model.linear += t.gradient * ds;
    model.quadratic += t.sigma * ds * ds;
    const double s = it.slack[i];
    if (b.has_lower) {
      step->slack_z_lower[i] = pair(s - b.lower, it.slack_z_lower[i], ds);
    }
    if (b.has_upper) {
      step->slack_z_upper[i] = pair(b.upper - s, it.slack_z_upper[i], -ds);
    }
  }
  for (const Index i : elastics_) {
    const Terms above = AboveTerms(it, i);
    const Terms below = BelowTerms(it, i);
    const double up = (step->lambda[i] - above.gradient) / above.sigma;
    const double down = (-step->lambda[i] - below.gradient) / below.sigma;
    step->above[i] = up;
    step->below[i] = down;
    const double w = weights_[i];
    model.linear +=
        (w - mu_ / it.above[i]) * up + (w - mu_ / it.below[i]) * down;
    model.quadratic += above.sigma * up * up + below.sigma * down * down;
    step->above_z[i] = pair(it.above[i], it.above_z[i], up);
    step->below_z[i] = pair(it.below[i], it.below_z[i], down);
  }
}

void BarrierHandler::StepAccepted(const Values&, Iterate* it) {
  const double kLargestMove =
      std::pow(std::numeric_limits<double>::epsilon(), 0.75);
  // How far to move a bound away. `original` is where the user put it, and
  // `unit` the scaling of its row.
  const auto move = [&](double gap, double z, double bound, double original,
                        double unit) {
    const double smallest = SmallestGap(bound);
    // A multiplier this large says that the feasible set has no interior here.
    // It would grow until nothing else can be computed, so make some room, far
    // below the tolerance.
    if (z > kNoInterior && gap < mu_ / kNoInterior) {
      const double tolerance = tolerances_.primal * unit;
      const double room =
          tolerance * std::min(0.01 * std::max(1.0, std::abs(original)), 0.1);
      const double moved =
          std::min(mu_ / kNoInterior - gap, room - std::abs(bound - original));
      // Less than rounding can show would leave the variable on its bound.
      if (moved > 0.0 && gap + moved >= smallest) return moved;
    }
    // Gaps the size of roundoff get room too. Without it, the CUTEst problems
    // EIGMAXC, EIGMINC, OPTCNTRL, SPANHYD and GPP fail.
    if (gap >= smallest) return 0.0;
    return std::min(std::max(mu_ / z, smallest),
                    kLargestMove * std::max(1.0, std::abs(bound))) -
           gap;
  };
  for (Bound& b : variables_) {
    const double x = it->x[b.point];
    if (b.has_lower) {
      b.lower -= move(x - b.lower, it->z_lower[b.index], b.lower,
                      info_.lower[b.index], 1.0);
    }
    if (b.has_upper) {
      b.upper += move(b.upper - x, it->z_upper[b.index], b.upper,
                      info_.upper[b.index], 1.0);
    }
  }
  for (Bound& b : slacks_) {
    const double s = it->slack[b.point];
    if (b.has_lower) {
      b.lower -= move(s - b.lower, it->slack_z_lower[b.index], b.lower,
                      info_.row_lower[b.index], info_.row_scale[b.index]);
    }
    if (b.has_upper) {
      b.upper += move(b.upper - s, it->slack_z_upper[b.index], b.upper,
                      info_.row_upper[b.index], info_.row_scale[b.index]);
    }
  }
  // Keeps z * gap within this factor of mu, as in Waechter and Biegler (2006).
  constexpr double k = 1e10;
  ForEachPair(*it, [&](double gap, double& z) {
    const double target = mu_ / gap;
    z = std::clamp(z, target / k, target * k);
  });
}

double BarrierHandler::Error(const ConstVectorRef& gradient,
                             const Values& values, const Iterate& it,
                             double mu) const {
  double dual = 0.0;
  double primal = 0.0;
  double products = 0.0;
  double sum_z = 0.0;
  Index num_z = 0;
  ForEachPair(it, [&](double gap, double z) {
    products = std::max(products, std::abs(gap * z - mu));
    sum_z += z;
    ++num_z;
  });
  size_t next = 0;  // In variables_, which is sorted.
  for (Index j = 0; j < info_.num_steps; ++j) {
    double g = gradient[j];
    if (next < variables_.size() && variables_[next].index == j) {
      g += variables_[next++].damping * mu;
    }
    if (!info_.fixed[j]) dual = std::max(dual, std::abs(g));
  }
  for (const Bound& b : slacks_) {
    const Index i = b.index;
    dual = std::max(dual, std::abs(it.slack_z_upper[i] - it.slack_z_lower[i] -
                                   it.lambda[i] + b.damping * mu));
  }
  for (const Index i : elastics_) {
    const double w = weights_[i];
    dual = std::max({dual, std::abs(w - it.lambda[i] - it.above_z[i]),
                     std::abs(w + it.lambda[i] - it.below_z[i])});
  }
  for (Index i = 0; i < info_.num_rows; ++i) {
    if (is_exact_[i]) {
      primal = std::max(primal, std::abs(it.Residual(values, i)));
    }
  }
  constexpr double kScaleLimit = 100.0;
  const auto scale = [kScaleLimit](double sum, Index count) {
    const double mean = count > 0 ? sum / static_cast<double>(count) : 0.0;
    return std::max(kScaleLimit, mean) / kScaleLimit;
  };
  const double s_dual =
      scale(sum_z + it.lambda.lpNorm<1>(), num_z + info_.num_rows);
  return std::max({dual / s_dual, primal, products / scale(sum_z, num_z)});
}

bool BarrierHandler::Update(const ConstVectorRef& gradient,
                            const Values& values, Iterate* it) {
  const double last = FinalMu();
  if (mu_ <= last) return false;
  if (!(Error(gradient, values, *it, mu_) <=
        options_.subproblem_tolerance * mu_)) {
    return false;
  }
  mu_ = std::max(last, std::min(options_.linear_decrease * mu_,
                                std::pow(mu_, options_.superlinear_decrease)));
  return true;
}

void BarrierHandler::SaveParameters(Trajectory* trajectory) const {
  trajectory->barrier = mu_;
}

void BarrierHandler::MoveMultipliers(const Iterate& from, Iterate* to) const {
  // Visits (gap, z) before and the entry to write, for x and slacks.
  const auto visit = [&](const auto& f) {
    for (const Bound& b : variables_) {
      const Index j = b.index;
      const double dx = to->x[b.point] - from.x[b.point];
      if (b.has_lower) {
        f(from.x[b.point] - b.lower, dx, from.z_lower[j], to->z_lower[j]);
      }
      if (b.has_upper) {
        f(b.upper - from.x[b.point], -dx, from.z_upper[j], to->z_upper[j]);
      }
    }
    for (const Bound& b : slacks_) {
      const Index i = b.index;
      const double ds = to->slack[i] - from.slack[i];
      if (b.has_lower) {
        f(from.slack[i] - b.lower, ds, from.slack_z_lower[i],
          to->slack_z_lower[i]);
      }
      if (b.has_upper) {
        f(b.upper - from.slack[i], -ds, from.slack_z_upper[i],
          to->slack_z_upper[i]);
      }
    }
  };
  double alpha = 1.0;
  double largest = 0.0;
  const double fraction = FractionToBoundary();
  visit([&](double gap, double d_gap, double z, double& out) {
    out = (mu_ - z * d_gap) / gap - z;
    if (out < 0.0) alpha = std::min(alpha, -fraction * z / out);
  });
  visit([&](double, double, double z, double& out) {
    out = z + alpha * out;
    largest = std::max(largest, out);
  });
  if (largest <= kLargestKeptMultiplier) return;
  visit([](double, double, double, double& out) { out = kInitialMultiplier; });
}

}  // namespace slop
