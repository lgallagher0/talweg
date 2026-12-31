// The name of every option and setting of a config. config_text.cc writes and
// reads configs with it, and python/ makes classes of it.

#pragma once

#include <string_view>
#include <type_traits>
#include <vector>

#include "slop/solver/config.h"

namespace slop::config_internal {

// ---- Names ----

template <typename T>
struct Name;
#define SLOP_NAME(type)                     \
  template <>                               \
  struct Name<type> {                       \
    static constexpr char kValue[] = #type; \
  }
SLOP_NAME(GaussNewton);
SLOP_NAME(ExactHessian);
SLOP_NAME(QuasiNewton);
SLOP_NAME(LBfgs);
SLOP_NAME(ZeroCurvature);
SLOP_NAME(LineSearch);
SLOP_NAME(TrustRegion);
SLOP_NAME(LevenbergMarquardt);
SLOP_NAME(MeritFunction);
SLOP_NAME(Filter);
SLOP_NAME(Funnel);
SLOP_NAME(NoRelaxation);
SLOP_NAME(Restoration);
SLOP_NAME(Elastic);
SLOP_NAME(LinearStep);
SLOP_NAME(NonlinearRollout);
SLOP_NAME(Auto);
SLOP_NAME(Riccati);
SLOP_NAME(Ldl);
SLOP_NAME(Cholesky);
SLOP_NAME(QpSolver);
SLOP_NAME(LpSolver);
SLOP_NAME(Exact);
SLOP_NAME(AugmentedLagrangian);
SLOP_NAME(Barrier);
SLOP_NAME(Shift);
SLOP_NAME(NoConvexification);
SLOP_NAME(NoScaling);
SLOP_NAME(GradientScaling);
SLOP_NAME(UserScaling);
#undef SLOP_NAME

// In the order of the enumerators.
inline std::vector<std::string_view> EnumNames(HessianFallback) {
  return {"Shift", "GaussNewton", "Projection"};
}
inline std::vector<std::string_view> EnumNames(SecantUpdate) {
  return {"Bfgs", "Sr1"};
}
inline std::vector<std::string_view> EnumNames(LdlBackend) {
  return {"Auto", "Dense", "Mumps"};
}
inline std::vector<std::string_view> EnumNames(CholeskyBackend) {
  return {"Auto", "Dense", "Sparse", "Schur"};
}
inline std::vector<std::string_view> EnumNames(QpBackendType) {
  return {"Auto", "Piqp", "Daqp", "Interior"};
}

// ---- Settings ----

// Visit(s, v) calls v(name, setting) for each setting. The structured bindings
// fail to compile when someone adds a setting without listing it here.

template <typename S, typename V>
void Visit(S& s, V&& v) {
  using T = std::remove_const_t<S>;
  if constexpr (std::is_empty_v<T>) {
    // No settings.
  } else if constexpr (std::is_same_v<T, ExactHessian>) {
    auto& [dynamics, constraints, residuals, fall_back] = s;
    v("dynamics", dynamics);
    v("constraints", constraints);
    v("residuals", residuals);
    v("fall_back", fall_back);
  } else if constexpr (std::is_same_v<T, QuasiNewton>) {
    auto& [update] = s;
    v("update", update);
  } else if constexpr (std::is_same_v<T, LBfgs>) {
    auto& [update, memory] = s;
    v("update", update);
    v("memory", memory);
  } else if constexpr (std::is_same_v<T, LineSearch>) {
    auto& [shrink, max_corrections] = s;
    v("shrink", shrink);
    v("max_corrections", max_corrections);
  } else if constexpr (std::is_same_v<T, TrustRegion>) {
    auto& [initial_radius, max_radius, shrink, grow, max_corrections] = s;
    v("initial_radius", initial_radius);
    v("max_radius", max_radius);
    v("shrink", shrink);
    v("grow", grow);
    v("max_corrections", max_corrections);
  } else if constexpr (std::is_same_v<T, LevenbergMarquardt>) {
    auto& [initial_damping, min_damping, max_damping, floor, min_gain_ratio] =
        s;
    v("initial_damping", initial_damping);
    v("min_damping", min_damping);
    v("max_damping", max_damping);
    v("floor", floor);
    v("min_gain_ratio", min_gain_ratio);
  } else if constexpr (std::is_same_v<T, MeritFunction>) {
    auto& [armijo, max_infeasibility] = s;
    v("armijo", armijo);
    v("max_infeasibility", max_infeasibility);
  } else if constexpr (std::is_same_v<T, Filter>) {
    auto& [infeasibility_margin, objective_margin, switching_factor,
           switching_infeasibility_power, switching_objective_power, armijo,
           max_infeasibility, min_infeasibility] = s;
    v("infeasibility_margin", infeasibility_margin);
    v("objective_margin", objective_margin);
    v("switching_factor", switching_factor);
    v("switching_infeasibility_power", switching_infeasibility_power);
    v("switching_objective_power", switching_objective_power);
    v("armijo", armijo);
    v("max_infeasibility", max_infeasibility);
    v("min_infeasibility", min_infeasibility);
  } else if constexpr (std::is_same_v<T, Funnel>) {
    auto& [shrink, margin, switching_factor, armijo] = s;
    v("shrink", shrink);
    v("margin", margin);
    v("switching_factor", switching_factor);
    v("armijo", armijo);
  } else if constexpr (std::is_same_v<T, Restoration>) {
    auto& [proximity, required_reduction, max_iterations] = s;
    v("proximity", proximity);
    v("required_reduction", required_reduction);
    v("max_iterations", max_iterations);
  } else if constexpr (std::is_same_v<T, Elastic>) {
    auto& [initial_weight, growth, max_weight] = s;
    v("initial_weight", initial_weight);
    v("growth", growth);
    v("max_weight", max_weight);
  } else if constexpr (std::is_same_v<T, NonlinearRollout>) {
    auto& [close_gaps_gradually, box_controls] = s;
    v("close_gaps_gradually", close_gaps_gradually);
    v("box_controls", box_controls);
  } else if constexpr (std::is_same_v<T, Ldl> || std::is_same_v<T, Cholesky>) {
    auto& [backend] = s;
    v("backend", backend);
  } else if constexpr (std::is_same_v<T, QpSolver>) {
    auto& [backend, equality_step] = s;
    v("backend", backend);
    v("equality_step", equality_step);
  } else if constexpr (std::is_same_v<T, LpSolver>) {
    auto& [equality_step] = s;
    v("equality_step", equality_step);
  } else if constexpr (std::is_same_v<T, AugmentedLagrangian>) {
    auto& [initial_penalty, growth, max_penalty, required_reduction] = s;
    v("initial_penalty", initial_penalty);
    v("growth", growth);
    v("max_penalty", max_penalty);
    v("required_reduction", required_reduction);
  } else if constexpr (std::is_same_v<T, Barrier>) {
    auto& [mu0, linear_decrease, superlinear_decrease, subproblem_tolerance,
           min_fraction_to_boundary, bound_push, bound_fraction] = s;
    v("mu0", mu0);
    v("linear_decrease", linear_decrease);
    v("superlinear_decrease", superlinear_decrease);
    v("subproblem_tolerance", subproblem_tolerance);
    v("min_fraction_to_boundary", min_fraction_to_boundary);
    v("bound_push", bound_push);
    v("bound_fraction", bound_fraction);
  } else if constexpr (std::is_same_v<T, Shift>) {
    auto& [initial, growth, shrink, min, max] = s;
    v("initial", initial);
    v("growth", growth);
    v("shrink", shrink);
    v("min", min);
    v("max", max);
  } else if constexpr (std::is_same_v<T, GradientScaling>) {
    auto& [max_gradient] = s;
    v("max_gradient", max_gradient);
  } else if constexpr (std::is_same_v<T, UserScaling>) {
    auto& [objective, constraints, variables] = s;
    v("objective", objective);
    v("constraints", constraints);
    v("variables", variables);
  } else if constexpr (std::is_same_v<T, Tolerances>) {
    auto& [primal, dual, complementarity, dual_cap, complementarity_cap,
           acceptable_factor] = s;
    v("primal", primal);
    v("dual", dual);
    v("complementarity", complementarity);
    v("dual_cap", dual_cap);
    v("complementarity_cap", complementarity_cap);
    v("acceptable_factor", acceptable_factor);
  } else {
    static_assert(std::is_same_v<T, SolverConfig>);
    auto& [curvature, mechanism, acceptance, relaxation, step, subproblem,
           equalities, dynamics, inequalities, convexification, scaling,
           tolerances, max_iterations, max_seconds, threads, feedback_gains] =
        s;
    v("curvature", curvature);
    v("mechanism", mechanism);
    v("acceptance", acceptance);
    v("relaxation", relaxation);
    v("step", step);
    v("subproblem", subproblem);
    v("equalities", equalities);
    v("dynamics", dynamics);
    v("inequalities", inequalities);
    v("convexification", convexification);
    v("scaling", scaling);
    v("tolerances", tolerances);
    v("max_iterations", max_iterations);
    v("max_seconds", max_seconds);
    v("threads", threads);
    v("feedback_gains", feedback_gains);
  }
}

}  // namespace slop::config_internal
