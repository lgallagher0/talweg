// Runs IPOPT on one control problem, as a sparse NLP. See
// bench/nlp/solver_args.h for the arguments. Options are IPOPT's own names,
// plus gauss_newton=1 to leave out second derivatives of residuals. With the
// name of a sequence, runs all of it: see bench/ocp/sequence.h. Options that
// start with when_warm_ hold for warm starts only.

#include <IpIpoptApplication.hpp>
#include <IpIpoptData.hpp>
#include <IpTNLP.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <sstream>
#include <string>

#include "bench/common/solution_file.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/flat_ocp.h"
#include "bench/ocp/sequence.h"

namespace {

using Ipopt::Index;
using Ipopt::Number;

class OcpTnlp final : public Ipopt::TNLP {
 public:
  // `start` is a warm start, or null.
  OcpTnlp(bench::FlatOcp* problem, const bench::SolutionFile* start,
          bench::SolutionFile* solution)
      : problem_(*problem), start_(start), solution_(*solution) {}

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
    std::copy_n(problem_.x_lower().begin(), n, x_lower);
    std::copy_n(problem_.x_upper().begin(), n, x_upper);
    std::copy_n(problem_.c_lower().begin(), m, c_lower);
    std::copy_n(problem_.c_upper().begin(), m, c_upper);
    return true;
  }

  bool get_starting_point(Index n, bool, Number* x, bool with_z,
                          Number* z_lower, Number* z_upper, Index m,
                          bool with_lambda, Number* lambda) override {
    if (start_ == nullptr) {
      std::copy_n(problem_.x_start().begin(), n, x);
      return !with_z && !with_lambda;
    }
    std::copy_n(start_->x.begin(), n, x);
    for (Index j = 0; with_z && j < n; ++j) {
      z_lower[j] = std::max(0.0, -start_->z[j]);
      z_upper[j] = std::max(0.0, start_->z[j]);
    }
    if (with_lambda) std::copy_n(start_->lambda.begin(), m, lambda);
    return true;
  }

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
  bench::FlatOcp& problem_;
  const bench::SolutionFile* start_;
  bench::SolutionFile& solution_;
};

const char* Claim(Ipopt::ApplicationReturnStatus status) {
  switch (status) {
    case Ipopt::Solve_Succeeded:
    case Ipopt::Feasible_Point_Found:
      return "converged";
    case Ipopt::Solved_To_Acceptable_Level:
      return "acceptable";
    case Ipopt::Infeasible_Problem_Detected:
      return "infeasible";
    case Ipopt::Diverging_Iterates:
      return "unbounded";
    case Ipopt::Maximum_Iterations_Exceeded:
      return "max_iterations";
    case Ipopt::Maximum_CpuTime_Exceeded:
    case Ipopt::Maximum_WallTime_Exceeded:
      return "time_limit";
    default:
      return "failed";
  }
}

struct BadOption {};

bench::SolutionFile Solve(const bench::SolverArgs& args,
                          bench::FlatOcp& problem,
                          const bench::SolutionFile* start_point) {
  const double evaluated_before = problem.evaluation_seconds();
  Ipopt::SmartPtr<Ipopt::IpoptApplication> app = IpoptApplicationFactory();
  app->Options()->SetStringValue("sb", "yes");
  app->Options()->SetIntegerValue("print_level", 0);
  app->Options()->SetNumericValue("max_wall_time", args.time_limit);
  std::stringstream options;  // In the format of an IPOPT options file.
  for (const auto& [name, value] : args.options) {
    if (name == "gauss_newton") {
      problem.set_gauss_newton(value == "1");
    } else if (name.rfind("when_warm_", 0) == 0) {
      if (start_point != nullptr) {
        options << name.substr(10) << " " << value << "\n";
      }
    } else if (!bench::IsSequenceOption(name)) {
      options << name << " " << value << "\n";
    }
  }
  if (app->Initialize(options) != Ipopt::Solve_Succeeded) throw BadOption();

  bench::SolutionFile solution;
  Ipopt::SmartPtr<OcpTnlp> tnlp = new OcpTnlp(&problem, start_point, &solution);
  const auto start = std::chrono::steady_clock::now();
  const Ipopt::ApplicationReturnStatus status = app->OptimizeTNLP(tnlp);
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  solution.claimed_status = Claim(status);
  solution.message = "Ipopt status " + std::to_string(status);
  solution.evaluation_seconds = problem.evaluation_seconds() - evaluated_before;
  const bench::OcpEvaluationCounts& counts = problem.counts();
  solution.objective_evaluations = counts.objective;
  solution.gradient_evaluations = counts.gradient;
  solution.constraint_evaluations = counts.constraints;
  solution.jacobian_evaluations = counts.jacobian;
  solution.hessian_evaluations = counts.hessian;
  if (solution.x.empty()) {  // It stopped before it had a point.
    solution.x = problem.x_start();
    solution.lambda.assign(problem.num_constraints(), 0.0);
    solution.z.assign(problem.num_variables(), 0.0);
  }
  return solution;
}

int Run(const bench::SolverArgs& args) {
  if (bench::IsSequence(args)) {
    return bench::RunSequence(
        args, [&](bench::FlatOcp& problem, const bench::SolutionFile* start) {
          return Solve(args, problem, start);
        });
  }
  bench::FlatOcp problem(bench::CompiledOcp::LoadById(args.problem));
  bench::PerturbFlat(args, &problem);
  return bench::WriteSolutionFile(args.solution_path,
                                  Solve(args, problem, nullptr))
             ? 0
             : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::printf("%s\n", IPOPT_VERSION);
    return 0;
  }
  bench::SolverArgs args;
  if (!bench::ParseSolverArgs(argc, argv, &args)) return 2;
  try {
    return Run(args);
  } catch (const BadOption&) {
    std::fprintf(stderr, "IPOPT rejects an option\n");
    return 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
