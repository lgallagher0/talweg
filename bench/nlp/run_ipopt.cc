// Runs IPOPT on one benchmark problem. See solver_args.h for the arguments.
// Options are IPOPT's own names. Without any, IPOPT runs with its defaults.

#include <IpIpoptApplication.hpp>
#include <IpIpoptData.hpp>
#include <IpTNLP.hpp>
#include <chrono>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>

#include "bench/common/solution_file.h"
#include "bench/nlp/nlp_problem.h"
#include "bench/nlp/solver_args.h"

namespace {

using Ipopt::Index;
using Ipopt::Number;

class ProblemTnlp final : public Ipopt::TNLP {
 public:
  ProblemTnlp(bench::NlpProblem* problem, bench::SolutionFile* solution)
      : problem_(*problem), solution_(*solution) {}

  bool get_nlp_info(Index& n, Index& m, Index& nnz_jacobian, Index& nnz_hessian,
                    IndexStyleEnum& index_style) override {
    n = problem_.num_variables();
    m = problem_.num_constraints();
    nnz_jacobian = static_cast<Index>(problem_.jacobian_rows().size());
    nnz_hessian = static_cast<Index>(problem_.hessian_rows().size());
    index_style = C_STYLE;
    return true;
  }

  bool get_bounds_info(Index n, Number* x_lower, Number* x_upper, Index m,
                       Number* c_lower, Number* c_upper) override {
    // IPOPT reads anything beyond 1e19 as infinite.
    std::copy_n(problem_.x_lower().begin(), n, x_lower);
    std::copy_n(problem_.x_upper().begin(), n, x_upper);
    std::copy_n(problem_.c_lower().begin(), m, c_lower);
    std::copy_n(problem_.c_upper().begin(), m, c_upper);
    return true;
  }

  bool get_starting_point(Index n, bool, Number* x, bool, Number*, Number*,
                          Index, bool, Number*) override {
    std::copy_n(problem_.x_start().begin(), n, x);
    return true;
  }

  // IPOPT treats a non-finite value as an evaluation error.
  bool eval_f(Index, const Number* x, bool, Number& value) override {
    value = problem_.Objective(x);
    return true;
  }

  bool eval_grad_f(Index, const Number* x, bool, Number* gradient) override {
    problem_.Gradient(x, gradient);
    return true;
  }

  bool eval_g(Index, const Number* x, bool, Index, Number* c) override {
    problem_.Constraints(x, c);
    return true;
  }

  bool eval_jac_g(Index, const Number* x, bool, Index, Index nnz, Index* rows,
                  Index* cols, Number* values) override {
    if (values == nullptr) {
      std::copy_n(problem_.jacobian_rows().begin(), nnz, rows);
      std::copy_n(problem_.jacobian_cols().begin(), nnz, cols);
    } else {
      problem_.Jacobian(x, values);
    }
    return true;
  }

  bool eval_h(Index, const Number* x, bool, Number objective_factor, Index,
              const Number* lambda, bool, Index nnz, Index* rows, Index* cols,
              Number* values) override {
    if (values == nullptr) {
      std::copy_n(problem_.hessian_rows().begin(), nnz, rows);
      std::copy_n(problem_.hessian_cols().begin(), nnz, cols);
    } else {
      problem_.LagrangianHessian(x, objective_factor, lambda, values);
    }
    return true;
  }

  // IPOPT's Lagrangian is f + lambda' c - z_lower' x + z_upper' x.
  void finalize_solution(Ipopt::SolverReturn, Index n, const Number* x,
                         const Number* z_lower, const Number* z_upper, Index m,
                         const Number*, const Number* lambda, Number,
                         const Ipopt::IpoptData* data,
                         Ipopt::IpoptCalculatedQuantities*) override {
    solution_.x.assign(x, x + n);
    solution_.lambda.assign(lambda, lambda + m);
    solution_.z.resize(n);
    for (Index j = 0; j < n; ++j) solution_.z[j] = z_upper[j] - z_lower[j];
    if (data != nullptr) solution_.iterations = data->iter_count();
  }

 private:
  bench::NlpProblem& problem_;
  bench::SolutionFile& solution_;
};

void SetStatus(Ipopt::ApplicationReturnStatus status,
               bench::SolutionFile* solution) {
  const auto set = [&](const char* claimed, const char* message) {
    solution->claimed_status = claimed;
    solution->message = message;
  };
  switch (status) {
    case Ipopt::Solve_Succeeded:
      return set("converged", "Solve_Succeeded");
    case Ipopt::Feasible_Point_Found:
      return set("converged", "Feasible_Point_Found");
    case Ipopt::Solved_To_Acceptable_Level:
      return set("acceptable", "Solved_To_Acceptable_Level");
    case Ipopt::Infeasible_Problem_Detected:
      return set("infeasible", "Infeasible_Problem_Detected");
    case Ipopt::Diverging_Iterates:
      return set("unbounded", "Diverging_Iterates");
    case Ipopt::Maximum_Iterations_Exceeded:
      return set("max_iterations", "Maximum_Iterations_Exceeded");
    case Ipopt::Maximum_CpuTime_Exceeded:
    case Ipopt::Maximum_WallTime_Exceeded:
      return set("time_limit", "Maximum_WallTime_Exceeded");
    case Ipopt::Search_Direction_Becomes_Too_Small:
      return set("failed", "Search_Direction_Becomes_Too_Small");
    case Ipopt::Restoration_Failed:
      return set("failed", "Restoration_Failed");
    case Ipopt::Error_In_Step_Computation:
      return set("failed", "Error_In_Step_Computation");
    case Ipopt::Not_Enough_Degrees_Of_Freedom:
      return set("failed", "Not_Enough_Degrees_Of_Freedom");
    case Ipopt::Invalid_Number_Detected:
      return set("failed", "Invalid_Number_Detected");
    default:
      set("failed", "");
      solution->message = "Ipopt status " + std::to_string(status);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::printf("%s\n", IPOPT_VERSION);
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

  Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
  app->Options()->SetStringValue("sb", "yes");
  app->Options()->SetIntegerValue("print_level", 0);
  app->Options()->SetNumericValue("max_wall_time", args.time_limit);
  std::stringstream options;  // In the format of an IPOPT options file.
  for (const auto& [name, value] : args.options) {
    options << name << " " << value << "\n";
  }
  if (app->Initialize(options) != Ipopt::Solve_Succeeded) return 2;

  bench::SolutionFile solution;
  Ipopt::SmartPtr<ProblemTnlp> tnlp = new ProblemTnlp(problem.get(), &solution);
  const auto start = std::chrono::steady_clock::now();
  const Ipopt::ApplicationReturnStatus status = app->OptimizeTNLP(tnlp);
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  SetStatus(status, &solution);
  const bench::EvaluationCounts& counts = problem->counts();
  solution.evaluation_seconds = problem->seconds();
  solution.objective_evaluations = counts.objective;
  solution.gradient_evaluations = counts.gradient;
  solution.constraint_evaluations = counts.constraints;
  solution.jacobian_evaluations = counts.jacobian;
  solution.hessian_evaluations = counts.hessian;
  // IPOPT can stop before it has a point, for example with too few degrees of
  // freedom. The start then stands in for it.
  if (solution.x.empty()) {
    solution.x = problem->x_start();
    solution.lambda.assign(problem->num_constraints(), 0.0);
    solution.z.assign(problem->num_variables(), 0.0);
  }
  return bench::WriteSolutionFile(args.solution_path, solution) ? 0 : 2;
}
