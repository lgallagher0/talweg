// Runs Uno on one benchmark problem, through the library that CasADi bundles.
// See solver_args.h for the arguments. `preset=<name>` picks filtersqp
// (default), ipopt, funnelsqp or filterslp; other options are Uno's own names.

#include <Uno_C_API.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

#include "bench/common/solution_file.h"
#include "bench/nlp/nlp_problem.h"
#include "bench/nlp/solver_args.h"

namespace {

bench::NlpProblem& Problem(void* user_data) {
  return *static_cast<bench::NlpProblem*>(user_data);
}

// Uno expects a positive return value when a function is undefined.
uno_int Failed(const double* values, uno_int size) {
  return std::all_of(values, values + size,
                     [](double v) { return std::isfinite(v); })
             ? 0
             : 1;
}

uno_int Objective(uno_int, const double* x, double* value, void* data) {
  *value = Problem(data).Objective(x);
  return Failed(value, 1);
}

uno_int Gradient(uno_int n, const double* x, double* gradient, void* data) {
  Problem(data).Gradient(x, gradient);
  return Failed(gradient, n);
}

uno_int Constraints(uno_int, uno_int m, const double* x, double* values,
                    void* data) {
  Problem(data).Constraints(x, values);
  return Failed(values, m);
}

uno_int Jacobian(uno_int, uno_int nnz, const double* x, double* values,
                 void* data) {
  Problem(data).Jacobian(x, values);
  return Failed(values, nnz);
}

uno_int Hessian(uno_int, uno_int, uno_int nnz, const double* x,
                double objective_scale, const double* lambda, double* values,
                void* data) {
  Problem(data).LagrangianHessian(x, objective_scale, lambda, values);
  return Failed(values, nnz);
}

bool SetOption(void* solver, const std::string& name,
               const std::string& value) {
  if (name == "preset") return uno_set_solver_preset(solver, value.c_str());
  switch (uno_get_solver_option_type(solver, name.c_str())) {
    case 0:
      return uno_set_solver_integer_option(solver, name.c_str(),
                                           std::atoi(value.c_str()));
    case 1:
      return uno_set_solver_double_option(solver, name.c_str(),
                                          std::atof(value.c_str()));
    case 2:
      return uno_set_solver_bool_option(solver, name.c_str(),
                                        value == "yes" || value == "true");
    case 3:
      return uno_set_solver_string_option(solver, name.c_str(), value.c_str());
    default:
      return false;
  }
}

void SetStatus(void* solver, bench::SolutionFile* solution) {
  const uno_int optimization = uno_get_optimization_status(solver);
  const uno_int iterate = uno_get_solution_status(solver);
  solution->message = "Uno optimization status " +
                      std::to_string(optimization) + ", solution status " +
                      std::to_string(iterate);
  if (optimization == UNO_ITERATION_LIMIT) {
    solution->claimed_status = "max_iterations";
  } else if (optimization == UNO_TIME_LIMIT) {
    solution->claimed_status = "time_limit";
  } else if (optimization != UNO_SUCCESS) {
    solution->claimed_status = "failed";
  } else if (iterate == UNO_FEASIBLE_KKT_POINT) {
    solution->claimed_status = "converged";
  } else if (iterate == UNO_FEASIBLE_FJ_POINT ||
             iterate == UNO_FEASIBLE_SMALL_STEP) {
    solution->claimed_status = "acceptable";
  } else if (iterate == UNO_INFEASIBLE_STATIONARY_POINT) {
    solution->claimed_status = "infeasible";
  } else if (iterate == UNO_UNBOUNDED) {
    solution->claimed_status = "unbounded";
  } else {
    solution->claimed_status = "failed";
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    uno_int major = 0, minor = 0, patch = 0;
    uno_get_version(&major, &minor, &patch);
    std::printf("%d.%d.%d\n", major, minor, patch);
    return 0;
  }
  bench::SolverArgs args;
  if (!bench::ParseSolverArgs(argc, argv, &args)) return 2;
  std::string error;
  auto problem = bench::OpenProblem(args.problem, &error);
  if (problem == nullptr) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  const int n = problem->num_variables();
  const int m = problem->num_constraints();

  void* solver = uno_create_solver();
  uno_set_solver_preset(solver, "filtersqp");
  // A preset resets other options, so it goes first.
  std::stable_partition(args.options.begin(), args.options.end(),
                        [](const auto& o) { return o.first == "preset"; });
  SetOption(solver, "logger", "SILENT");
  bool options_ok =
      SetOption(solver, "time_limit", std::to_string(args.time_limit));
  for (const auto& [name, value] : args.options) {
    if (!SetOption(solver, name, value)) {
      std::fprintf(stderr, "bad Uno option %s=%s\n", name.c_str(),
                   value.c_str());
      options_ok = false;
    }
  }
  if (!options_ok) return 2;

  void* model =
      uno_create_model(UNO_PROBLEM_NONLINEAR, n, problem->x_lower().data(),
                       problem->x_upper().data(), UNO_ZERO_BASED_INDEXING);
  bool model_ok =
      uno_set_user_data(model, problem.get()) &&
      uno_set_lagrangian_sign_convention(model, UNO_MULTIPLIER_POSITIVE) &&
      uno_set_objective(model, UNO_MINIMIZE, Objective, Gradient) &&
      uno_set_lagrangian_hessian(
          model, static_cast<uno_int>(problem->hessian_rows().size()),
          UNO_LOWER_TRIANGLE, problem->hessian_rows().data(),
          problem->hessian_cols().data(), Hessian) &&
      uno_set_initial_primal_iterate(model, problem->x_start().data());
  if (m > 0) {
    model_ok =
        model_ok && uno_set_constraints(
                        model, m, Constraints, problem->c_lower().data(),
                        problem->c_upper().data(),
                        static_cast<uno_int>(problem->jacobian_rows().size()),
                        problem->jacobian_rows().data(),
                        problem->jacobian_cols().data(), Jacobian);
  }
  if (!model_ok) {
    std::fprintf(stderr, "Uno rejected the model\n");
    return 2;
  }

  const auto start = std::chrono::steady_clock::now();
  uno_optimize(solver, model);
  bench::SolutionFile solution;
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  SetStatus(solver, &solution);
  solution.iterations = uno_get_number_iterations(solver);
  const bench::EvaluationCounts& counts = problem->counts();
  solution.evaluation_seconds = problem->seconds();
  solution.objective_evaluations = counts.objective;
  solution.gradient_evaluations = counts.gradient;
  solution.constraint_evaluations = counts.constraints;
  solution.jacobian_evaluations = counts.jacobian;
  solution.hessian_evaluations = counts.hessian;
  solution.x.resize(n);
  solution.lambda.resize(m);
  std::vector<double> z_lower(n), z_upper(n);
  uno_get_primal_solution(solver, solution.x.data());
  if (m > 0) uno_get_constraint_dual_solution(solver, solution.lambda.data());
  uno_get_lower_bound_dual_solution(solver, z_lower.data());
  uno_get_upper_bound_dual_solution(solver, z_upper.data());
  // Uno reports lower-bound multipliers as negative with this sign convention,
  // so the two parts add up to z.
  solution.z.resize(n);
  for (int j = 0; j < n; ++j) solution.z[j] = z_lower[j] + z_upper[j];
  uno_destroy_model(model);
  uno_destroy_solver(solver);
  return bench::WriteSolutionFile(args.solution_path, solution) ? 0 : 2;
}
