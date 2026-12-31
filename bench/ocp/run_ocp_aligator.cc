// Runs Aligator's ProxDDP on one control problem. See bench/nlp/solver_args.h
// for the arguments. Options:
//
//   threads=<n>                              The default is 1.
//   lq=serial|parallel                       Riccati, or one leg per thread.
//   rollout=linear|nonlinear                 The second needs lq=serial.
//   hessian=exact|gauss_newton
//   linesearch=nonmonotone|armijo|filter
//   tol, mu_init, penalty_factor, max_iterations, max_outer_iterations
//   verbose=1                                Prints its table of iterations.
//   perturb, perturb_size                    See sequence.h.
//
// All else is Aligator's default. States are vectors, as for IPOPT and FATROP,
// also where they hold quaternions. Parameters become states that stay
// constant, and bounds become constraints of their stage.

#include <omp.h>

#include <aligator/core/cost-abstract.hpp>
#include <aligator/core/explicit-dynamics.hpp>
#include <aligator/core/traj-opt-problem.hpp>
#include <aligator/core/unary-function.hpp>
#include <aligator/core/vector-space.hpp>
#include <aligator/gar/riccati-base.hpp>
#include <aligator/modelling/constraints/box-constraint.hpp>
#include <aligator/modelling/constraints/equality-constraint.hpp>
#include <aligator/solvers/proxddp/solver-proxddp.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bench/common/solution_file.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/flat_ocp.h"
#include "bench/ocp/sequence.h"

namespace {

using aligator::context::ConstVectorRef;
using bench::CompiledFunction;
using bench::Pattern;
using bench::ScopedTimer;
using bench::StageFunctions;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Space = aligator::VectorSpaceTpl<double, Eigen::Dynamic>;
using Solver = aligator::SolverProxDDPTpl<double>;

// The functions of stage k. Each user has a copy, as several threads evaluate.
// Our columns are [x, u, p]. Aligator's are [x, p, u].
struct Stage {
  int k = 0;
  mutable StageFunctions f;

  int nx() const { return f.num_states; }
  int nu() const { return f.num_controls; }
  int np() const { return f.num_parameters; }
  int ndx() const { return nx() + np(); }
  int Column(int local) const {
    if (local < nx()) return local;
    return local < nx() + nu() ? local + np() : local - nu();
  }
  bool Call(CompiledFunction& g, const ConstVectorRef& x,
            const ConstVectorRef& u, const double* weights, double* out0,
            double* out1 = nullptr) const {
    return g(k, x.data(), u.data(), x.data() + nx(), weights, out0, out1);
  }
  // Adds a lower triangle to both triangles of `out`.
  void AddHessian(const Pattern& pattern, const std::vector<double>& values,
                  MatrixXd* out) const {
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      const int i = Column(pattern.row[e]), j = Column(pattern.col[e]);
      (*out)(i, j) += values[e];
      if (i != j) (*out)(j, i) += values[e];
    }
  }
};

// A few scalars, wherever it is used.
thread_local std::vector<double> values, vector, weights;

void Reserve(std::vector<double>* v, int size) {
  if (static_cast<int>(v->size()) < size) v->resize(size);
}

class Cost final : public aligator::CostAbstractTpl<double> {
 public:
  explicit Cost(Stage stage)
      : CostAbstractTpl(Space(stage.ndx()), stage.nu()),
        stage_(std::move(stage)) {}

  void evaluate(const ConstVectorRef& x, const ConstVectorRef& u,
                CostData& data) const override {
    StageFunctions& f = stage_.f;
    data.value_ = 0.0;
    if (f.residuals) {
      Reserve(&vector, f.num_residuals);
      stage_.Call(f.residuals, x, u, nullptr, vector.data());
      for (int i = 0; i < f.num_residuals; ++i) {
        data.value_ += 0.5 * vector[i] * vector[i];
      }
    }
    if (f.cost) {
      double cost = 0.0;
      stage_.Call(f.cost, x, u, nullptr, &cost);
      data.value_ += cost;
    }
  }

  void computeGradients(const ConstVectorRef& x, const ConstVectorRef& u,
                        CostData& data) const override {
    StageFunctions& f = stage_.f;
    data.grad_.setZero();
    if (f.residuals_jacobian) {
      const Pattern& pattern = f.residuals_jacobian.output(1);
      Reserve(&vector, f.num_residuals);
      Reserve(&values, pattern.nonzeros());
      stage_.Call(f.residuals_jacobian, x, u, nullptr, vector.data(),
                  values.data());
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        data.grad_[stage_.Column(pattern.col[e])] +=
            values[e] * vector[pattern.row[e]];
      }
    }
    if (f.cost_gradient) {
      double cost = 0.0;
      Reserve(&values, f.num_variables());
      stage_.Call(f.cost_gradient, x, u, nullptr, &cost, values.data());
      for (int i = 0; i < f.num_variables(); ++i) {
        data.grad_[stage_.Column(i)] += values[i];
      }
    }
  }

  void computeHessians(const ConstVectorRef& x, const ConstVectorRef& u,
                       CostData& data) const override {
    StageFunctions& f = stage_.f;
    data.hess_.setZero();
    if (f.residuals_jacobian) {
      const Pattern& pattern = f.residuals_jacobian.output(1);
      Reserve(&vector, f.num_residuals);
      Reserve(&values, pattern.nonzeros());
      stage_.Call(f.residuals_jacobian, x, u, nullptr, vector.data(),
                  values.data());
      jacobian_.setZero(f.num_residuals, f.num_variables());
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        jacobian_(pattern.row[e], stage_.Column(pattern.col[e])) = values[e];
      }
      data.hess_.noalias() += jacobian_.transpose() * jacobian_;
      if (f.residuals_hessian && exact_) {
        Reserve(&values, f.residuals_hessian.output(0).nonzeros());
        stage_.Call(f.residuals_hessian, x, u, vector.data(), values.data());
        stage_.AddHessian(f.residuals_hessian.output(0), values, &data.hess_);
      }
    }
    if (f.cost_hessian) {
      Reserve(&values, f.cost_hessian.output(0).nonzeros());
      stage_.Call(f.cost_hessian, x, u, nullptr, values.data());
      stage_.AddHessian(f.cost_hessian.output(0), values, &data.hess_);
    }
  }

  static inline bool exact_ = true;  // Else without the residuals' curvature.

 private:
  Stage stage_;
  mutable MatrixXd jacobian_;
};

class Dynamics final : public aligator::ExplicitDynamicsModelTpl<double> {
 public:
  Dynamics(Stage stage, int next_states)
      : ExplicitDynamicsModelTpl(Space(stage.ndx()), stage.nu()),
        stage_(std::move(stage)) {
    space_next_ = Space(next_states + stage_.np());
  }

  void forward(const ConstVectorRef& x, const ConstVectorRef& u,
               Data& data) const override {
    stage_.Call(stage_.f.dynamics, x, u, nullptr, data.xnext_.data());
    data.xnext_.tail(stage_.np()) = x.tail(stage_.np());
  }

  void dForward(const ConstVectorRef& x, const ConstVectorRef& u,
                Data& data) const override {
    const Pattern& pattern = stage_.f.dynamics_jacobian.output(1);
    Reserve(&values, pattern.nonzeros());
    stage_.Call(stage_.f.dynamics_jacobian, x, u, nullptr, nullptr,
                values.data());
    data.jac_buffer_.setZero();
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      data.jac_buffer_(pattern.row[e], stage_.Column(pattern.col[e])) =
          values[e];
    }
    const int np = stage_.np();
    data.jac_buffer_.block(ndx2() - np, stage_.nx(), np, np).setIdentity();
  }

 private:
  Stage stage_;
};

// One bounded variable, in Aligator's order, or one constraint.
struct Row {
  bool is_constraint = false;
  int index = 0;
  double lower = 0.0, upper = 0.0;
};

// Rows of a stage, minus their target if they are equalities.
class Rows final : public aligator::StageFunctionTpl<double> {
 public:
  Rows(Stage stage, std::vector<Row> rows, bool equalities)
      : StageFunctionTpl(stage.ndx(), stage.nu(),
                         static_cast<int>(rows.size())),
        stage_(std::move(stage)),
        rows_(std::move(rows)),
        equalities_(equalities) {
    for (const Row& row : rows_) has_constraints_ |= row.is_constraint;
  }

  void evaluate(const ConstVectorRef& x, const ConstVectorRef& u,
                Data& data) const override {
    if (has_constraints_) {
      Reserve(&values, stage_.f.num_constraints);
      stage_.Call(stage_.f.constraints, x, u, nullptr, values.data());
    }
    for (int i = 0; i < nr; ++i) {
      const Row& row = rows_[i];
      const double value = row.is_constraint      ? values[row.index]
                           : row.index < x.size() ? x[row.index]
                                                  : u[row.index - x.size()];
      data.value_[i] = value - (equalities_ ? row.lower : 0.0);
    }
  }

  void computeJacobians(const ConstVectorRef& x, const ConstVectorRef& u,
                        Data& data) const override {
    data.jac_buffer_.setZero();
    if (has_constraints_) {
      const Pattern& pattern = stage_.f.constraints_jacobian.output(1);
      Reserve(&values, pattern.nonzeros());
      stage_.Call(stage_.f.constraints_jacobian, x, u, nullptr, nullptr,
                  values.data());
      position_.assign(stage_.f.num_constraints, -1);
      for (int i = 0; i < nr; ++i) {
        if (rows_[i].is_constraint) position_[rows_[i].index] = i;
      }
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        const int at = position_[pattern.row[e]];
        if (at >= 0) {
          data.jac_buffer_(at, stage_.Column(pattern.col[e])) = values[e];
        }
      }
    }
    for (int i = 0; i < nr; ++i) {
      if (!rows_[i].is_constraint) data.jac_buffer_(i, rows_[i].index) = 1.0;
    }
  }

  void computeVectorHessianProducts(const ConstVectorRef& x,
                                    const ConstVectorRef& u,
                                    const ConstVectorRef& multipliers,
                                    Data& data) const override {
    data.vhp_buffer_.setZero();
    CompiledFunction& f = stage_.f.constraints_hessian;
    if (!has_constraints_ || !f) return;
    weights.assign(stage_.f.num_constraints, 0.0);
    for (int i = 0; i < nr; ++i) {
      if (rows_[i].is_constraint) weights[rows_[i].index] = multipliers[i];
    }
    Reserve(&values, f.output(0).nonzeros());
    stage_.Call(f, x, u, weights.data(), values.data());
    stage_.AddHessian(f.output(0), values, &data.vhp_buffer_);
  }

 private:
  Stage stage_;
  std::vector<Row> rows_;
  bool equalities_, has_constraints_ = false;
  mutable std::vector<int> position_;
};

// The fixed entries of the first state.
class FixedStart final : public aligator::UnaryFunctionTpl<double> {
 public:
  FixedStart(int ndx, int nu, std::vector<Row> rows)
      : UnaryFunctionTpl(ndx, nu, static_cast<int>(rows.size())),
        rows_(std::move(rows)) {}
  using UnaryFunctionTpl::computeJacobians;
  using UnaryFunctionTpl::evaluate;
  void evaluate(const ConstVectorRef& x, Data& data) const override {
    for (int i = 0; i < nr; ++i) {
      data.value_[i] = x[rows_[i].index] - rows_[i].lower;
    }
  }
  void computeJacobians(const ConstVectorRef&, Data& data) const override {
    data.Jx_.setZero();
    for (int i = 0; i < nr; ++i) data.Jx_(i, rows_[i].index) = 1.0;
  }

 private:
  std::vector<Row> rows_;
};

// Aligator's own solver of the linear-quadratic problems, timed.
class TimedRiccati final : public aligator::gar::RiccatiSolverBase<double> {
 public:
  using Base = aligator::gar::RiccatiSolverBase<double>;
  TimedRiccati(std::unique_ptr<Base> solver, double* seconds)
      : solver_(std::move(solver)), seconds_(seconds) {}
  bool backward(const double mu) override {
    ScopedTimer timer(seconds_);
    return solver_->backward(mu);
  }
  bool forward(std::vector<VectorXs>& xs, std::vector<VectorXs>& us,
               std::vector<VectorXs>& vs, std::vector<VectorXs>& lambdas,
               const std::optional<ConstVectorRef>& theta) const override {
    ScopedTimer timer(seconds_);
    return solver_->forward(xs, us, vs, lambdas, theta);
  }
  void cycleAppend(const LqrKnot& knot) override { solver_->cycleAppend(knot); }
  void collapseFeedback() override { solver_->collapseFeedback(); }
  VectorRef getFeedforward(size_t i) override {
    return solver_->getFeedforward(i);
  }
  RowMatrixRef getFeedback(size_t i) override {
    return solver_->getFeedback(i);
  }

 private:
  std::unique_ptr<Base> solver_;
  double* seconds_;
};

struct StageRows {
  std::vector<Row> equalities, inequalities;
};

class Problem {
 public:
  explicit Problem(bench::FlatOcp* flat) : flat_(*flat), ocp_(flat->ocp()) {
    const OcpProblemData& data = ocp_.data();
    const int np = ocp_.num_parameters();
    for (int k = 0; k <= ocp_.horizon(); ++k) {
      const Stage stage{k, ocp_.stage(k)};
      StageRows rows;
      const auto add = [&](bool is_constraint, int index, double lower,
                           double upper) {
        if (std::isinf(lower) && std::isinf(upper)) return;
        (lower == upper ? rows.equalities : rows.inequalities)
            .push_back({is_constraint, index, lower, upper});
      };
      for (int i = 0; i < stage.nx(); ++i) {
        if (k == 0 && data.initial_free[i] == 0) {
          start_.push_back({false, i, data.initial_state[i], 0.0});
        } else {
          add(false, i, data.x_lower[ocp_.x_offset(k) + i],
              data.x_upper[ocp_.x_offset(k) + i]);
        }
      }
      for (int i = 0; i < np && k == 0; ++i) {
        add(false, stage.nx() + i, data.p_lower[i], data.p_upper[i]);
      }
      for (int i = 0; i < stage.nu(); ++i) {
        add(false, stage.ndx() + i, data.u_lower[ocp_.u_offset(k) + i],
            data.u_upper[ocp_.u_offset(k) + i]);
      }
      for (int i = 0; i < stage.f.num_constraints; ++i) {
        add(true, i, data.c_lower[ocp_.c_offset(k) + i],
            data.c_upper[ocp_.c_offset(k) + i]);
      }
      stages_.push_back(stage);
      rows_.push_back(rows);
    }
    if (stages_.back().nu() != 0) {
      throw std::runtime_error("controls on the last stage");
    }
  }

  aligator::TrajOptProblemTpl<double> Build() const {
    using StageModel = aligator::StageModelTpl<double>;
    std::vector<xyz::polymorphic<StageModel>> stages;
    const int n = ocp_.horizon();
    for (int k = 0; k < n; ++k) {
      StageModel model(Cost(stages_[k]),
                       Dynamics(stages_[k], stages_[k + 1].nx()));
      AddRows(k, [&](const Rows& f, const auto& set) {
        model.addConstraint(f, set);
      });
      stages.emplace_back(std::move(model));
    }
    const Stage& first = stages_.front();
    const Cost last(stages_.back());
    auto problem =
        fixed_start()
            ? aligator::TrajOptProblemTpl<double>(
                  VectorXd(Eigen::Map<const VectorXd>(ocp_.data().initial_state,
                                                      first.nx())),
                  stages, last)
            : aligator::TrajOptProblemTpl<double>(
                  FixedStart(first.ndx(), first.nu(), start_), stages, last);
    AddRows(n, [&](const Rows& f, const auto& set) {
      problem.addTerminalConstraint(f, set);
    });
    return problem;
  }

  // Whether the whole first state is given.
  bool fixed_start() const {
    return static_cast<int>(start_.size()) == stages_.front().ndx();
  }

  std::vector<VectorXd> States() const {
    std::vector<VectorXd> xs;
    for (int k = 0; k <= ocp_.horizon(); ++k) {
      VectorXd x(stages_[k].ndx());
      for (int i = 0; i < stages_[k].nx(); ++i) {
        x[i] = flat_.x_start()[flat_.state_offset(k) + i];
      }
      for (int i = 0; i < stages_[k].np(); ++i) {
        x[stages_[k].nx() + i] = flat_.x_start()[flat_.parameter_offset() + i];
      }
      xs.push_back(x);
    }
    for (const Row& row : start_) xs[0][row.index] = row.lower;
    return xs;
  }
  std::vector<VectorXd> Controls() const {
    std::vector<VectorXd> us;
    for (int k = 0; k < ocp_.horizon(); ++k) {
      us.push_back(Eigen::Map<const VectorXd>(
          flat_.x_start().data() + flat_.control_offset(k), stages_[k].nu()));
    }
    return us;
  }

  void Unpack(const aligator::ResultsTpl<double>& results,
              bench::SolutionFile* out) const {
    out->x.assign(flat_.num_variables(), 0.0);
    out->z.assign(flat_.num_variables(), 0.0);
    out->lambda.assign(flat_.num_constraints(), 0.0);
    const auto variable = [&](int k, int i) {
      const Stage& stage = stages_[k];
      if (i < stage.nx()) return flat_.state_offset(k) + i;
      if (i < stage.ndx()) return flat_.parameter_offset() + i - stage.nx();
      return flat_.control_offset(k) + i - stage.ndx();
    };
    for (int k = 0; k <= ocp_.horizon(); ++k) {
      const Stage& stage = stages_[k];
      for (int i = 0; i < stage.nx(); ++i) {
        out->x[flat_.state_offset(k) + i] = results.xs[k][i];
      }
      for (int i = 0; i < stage.nu(); ++i) {
        out->x[flat_.control_offset(k) + i] = results.us[k][i];
      }
      for (int i = 0; k < ocp_.horizon() && i < stages_[k + 1].nx(); ++i) {
        out->lambda[flat_.gap_offset(k) + i] = results.lams[k + 1][i];
      }
      int at = 0;
      for (const auto* rows : {&rows_[k].equalities, &rows_[k].inequalities}) {
        for (const Row& row : *rows) {
          const double y = results.vs[k][at++];
          if (row.is_constraint) {
            out->lambda[flat_.constraint_offset(k) + row.index] = y;
          } else {
            out->z[variable(k, row.index)] = y;
          }
        }
      }
    }
    for (int i = 0; i < stages_[0].np(); ++i) {
      out->x[flat_.parameter_offset() + i] = results.xs[0][stages_[0].nx() + i];
    }
    // Aligator does not compute the multipliers of a given first state. They
    // are what makes the Lagrangian stationary.
    std::vector<double> gradient(flat_.num_variables());
    std::vector<double> jacobian(flat_.jacobian_rows().size());
    flat_.Gradient(out->x.data(), gradient.data());
    flat_.Jacobian(out->x.data(), jacobian.data());
    for (size_t e = 0; e < jacobian.size(); ++e) {
      gradient[flat_.jacobian_cols()[e]] +=
          jacobian[e] * out->lambda[flat_.jacobian_rows()[e]];
    }
    for (const Row& row : start_) {
      const int i = variable(0, row.index);
      out->z[i] = -gradient[i];
    }
  }

 private:
  template <typename Add>
  void AddRows(int k, const Add& add) const {
    const StageRows& rows = rows_[k];
    if (!rows.equalities.empty()) {
      add(Rows(stages_[k], rows.equalities, true),
          aligator::EqualityConstraintTpl<double>());
    }
    if (rows.inequalities.empty()) return;
    VectorXd lower(rows.inequalities.size()), upper = lower;
    for (size_t i = 0; i < rows.inequalities.size(); ++i) {
      lower[i] = rows.inequalities[i].lower;
      upper[i] = rows.inequalities[i].upper;
    }
    add(Rows(stages_[k], rows.inequalities, false),
        aligator::BoxConstraintTpl<double>(lower, upper));
  }

  bench::FlatOcp& flat_;
  const bench::CompiledOcp& ocp_;
  std::vector<Stage> stages_;
  std::vector<StageRows> rows_;
  std::vector<Row> start_;
};

int Run(const bench::SolverArgs& args) {
  using aligator::StepAcceptanceStrategy;
  bench::FlatOcp flat(bench::CompiledOcp::LoadById(args.problem));
  bench::PerturbFlat(args, &flat);
  Solver solver(1e-6);
  solver.hess_approx_ = aligator::HessianApprox::EXACT;
  size_t threads = 1;
  for (const auto& [name, value] : args.options) {
    if (name == "threads") {
      threads = std::stoi(value);
    } else if (name == "lq" && value == "parallel") {
      solver.linear_solver_choice = aligator::LQSolverChoice::PARALLEL;
    } else if (name == "lq" && value == "serial") {
    } else if (name == "rollout" && value == "nonlinear") {
      solver.rollout_type_ = aligator::RolloutType::NONLINEAR;
    } else if (name == "rollout" && value == "linear") {
    } else if (name == "hessian" && value == "gauss_newton") {
      solver.hess_approx_ = aligator::HessianApprox::GAUSS_NEWTON;
      Cost::exact_ = false;
    } else if (name == "hessian" && value == "exact") {
    } else if (name == "linesearch" && value == "armijo") {
      solver.sa_strategy_ = StepAcceptanceStrategy::LINESEARCH_ARMIJO;
    } else if (name == "linesearch" && value == "filter") {
      solver.sa_strategy_ = StepAcceptanceStrategy::FILTER;
    } else if (name == "linesearch" && value == "nonmonotone") {
    } else if (name == "tol") {
      solver.target_tol_ = std::stod(value);
    } else if (name == "mu_init") {
      solver.mu_init_ = std::stod(value);
    } else if (name == "max_iterations") {
      solver.max_iters = std::stoi(value);
    } else if (name == "max_outer_iterations") {
      solver.max_al_iters = std::stoi(value);
    } else if (name == "verbose") {
      solver.verbose_ = value == "1" ? aligator::VERBOSE : aligator::QUIET;
    } else if (bench::IsSequenceOption(name)) {
    } else if (name == "penalty_factor") {
      solver.bcl_params.mu_update_factor = std::stod(value);
    } else {
      std::fprintf(stderr, "unknown option %s=%s\n", name.c_str(),
                   value.c_str());
      return 2;
    }
  }
  const Problem problem(&flat);
  auto model = problem.Build();
  const std::vector<VectorXd> xs = problem.States(), us = problem.Controls();
  solver.force_initial_condition_ = problem.fixed_start();
  solver.setNumThreads(threads);
  // Aligator lets OpenMP use fewer threads when the machine has been busy in
  // the last 15 minutes, which would make its times depend on what ran before.
  omp_set_dynamic(0);

  bench::SolutionFile solution;
  double riccati_seconds = 0.0;
  const auto start = std::chrono::steady_clock::now();
  solver.setup(model);
  solver.linear_solver_ = std::make_unique<TimedRiccati>(
      std::move(solver.linear_solver_), &riccati_seconds);
  bool converged = false;
  solution.message = "aligator";
  try {
    converged = solver.run(model, xs, us);
    solution.claimed_status = converged ? "converged" : "max_iterations";
  } catch (const std::exception& error) {
    solution.claimed_status = "failed";
    solution.message = "aligator threw";
    std::fprintf(stderr, "%s\n", error.what());
  }
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  solution.iterations = static_cast<int>(solver.results_.num_iters);
  solution.details.emplace_back("riccati_seconds", riccati_seconds);
  solution.details.emplace_back("outer_iterations",
                                static_cast<double>(solver.results_.al_iter));
  problem.Unpack(solver.results_, &solution);
  return bench::WriteSolutionFile(args.solution_path, solution) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::printf("%s\n", ALIGATOR_VERSION);
    return 0;
  }
  bench::SolverArgs args;
  if (!bench::ParseSolverArgs(argc, argv, &args)) return 2;
  try {
    return Run(args);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
