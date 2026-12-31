// Runs acados on one control problem, or on a sequence, through its C
// interface. See bench/nlp/solver_args.h for the arguments. Options are those
// of ocp_nlp_solver_opts_set, such as qp_warm_start=2, and:
//
//   hessian=exact|gauss_newton
//   regularize=none|mirror|project|project_reduc_hess|convexify|gershgorin
//   globalization=fixed_step|merit|funnel
//   nlp_solver=sqp|feasible_qp     The second relaxes infeasible QPs.
//   condense=<n>                   Condenses n stages into one, or all with 0.
//   mark_equalities=1              Tells HPIPM which rows are equalities.
//   when_warm_<option>=<value>     Only for warm starts. Any option, so that a
//                                  sequence can begin with other settings.
//   start=<solution file>          Starts there, multipliers too, moved with
//                                  perturb. With the exact Hessian and
//                                  print_level=1 it shows whether convergence
//                                  is quadratic.
//
// Defaults are those of acados's Python interface. acados has no free
// parameters, so problems with them are not run.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bench/common/solution_file.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/flat_ocp.h"
#include "bench/ocp/sequence.h"

// After ours: BLASFEO defines short macros.
#include <acados/utils/external_function_generic.h>
#include <acados_c/ocp_nlp_interface.h>
#include <blasfeo_d_aux.h>
#include <blasfeo_d_aux_ext_dep.h>
#include <blasfeo_d_blasfeo_api.h>

namespace {

using bench::CompiledFunction;
using bench::Pattern;
using bench::StageFunctions;

using Options = std::vector<std::pair<std::string, std::string>>;

struct BadOption : std::runtime_error {
  using std::runtime_error::runtime_error;
};

template <typename T>
T Choose(const std::map<std::string, T>& choices, const std::string& name) {
  const auto found = choices.find(name);
  if (found == choices.end()) throw BadOption("unknown choice " + name);
  return found->second;
}

// acados wants the type of every option to be known. All others are doubles.
const std::set<std::string> kIntegers = {
    "max_iter",
    "print_level",
    "nlp_qp_tol_strategy",
    "search_direction_mode",
    "qp_iter_max",
    "qp_warm_start",
    "qp_ric_alg",
    "qp_cond_ric_alg",
    "qp_t0_init",
    "qp_itref_corr_max",
    "qp_lq_fact",
    "globalization_use_SOC",
    "globalization_full_step_dual",
    "globalization_line_search_use_sufficient_descent"};
const std::set<std::string> kBooleans = {
    "warm_start_first_qp",
    "warm_start_first_qp_from_nlp",
    "eval_residual_at_max_iter",
    "reg_adaptive_eps",
    "with_adaptive_levenberg_marquardt",
    "with_anderson_acceleration",
    "allow_direction_mode_switch_to_nominal",
    "use_constraint_hessian_in_feas_qp",
    "globalization_funnel_use_merit_fun_only"};

// The rows of one stage in acados's order: bounded controls, bounded states,
// then the constraints. Multipliers of lower sides come first, then upper ones.
struct Stage {
  int nx = 0, nu = 0, nh = 0;
  std::vector<int> controls, states;  // Which of them have bounds.
  // Positions in the lists above, or of constraints, where both sides agree.
  std::vector<int> fixed_controls, fixed_states, equalities;

  bool operator==(const Stage&) const = default;
  int rows() const {
    return static_cast<int>(controls.size() + states.size()) + nh;
  }
};

class AcadosOcp {
 public:
  AcadosOcp(const Options& options, bool one_iteration)
      : options_(options), one_iteration_(one_iteration) {}
  ~AcadosOcp() { Free(); }
  AcadosOcp(const AcadosOcp&) = delete;
  AcadosOcp& operator=(const AcadosOcp&) = delete;

  // Keeps the solver while the structure and what it is made of stay the same.
  // `start` is a warm start, or null.
  bench::SolutionFile Solve(bench::FlatOcp* flat,
                            const bench::SolutionFile* start) {
    const auto begin = std::chrono::steady_clock::now();
    flat_ = flat;
    std::vector<Stage> stages = Stages();
    warm_ = start != nullptr;
    std::vector<std::string> parts = {one_iteration_ && warm_ ? "rti" : ""};
    for (const char* name : {"hessian", "regularize", "globalization",
                             "nlp_solver", "condense", "mark_equalities"}) {
      parts.push_back(Get(name, ""));
    }
    const bool keep =
        solver_ != nullptr && stages == stages_ && parts == parts_;
    if (!keep) {
      Free();
      stages_ = std::move(stages);
      parts_ = std::move(parts);
      rti_ = one_iteration_ && warm_;
      Create();
    }
    SetBounds();
    SetOptions();
    if (!keep) {
      solver_ = ocp_nlp_solver_create(config_, dims_, options_struct_, in_);
      ocp_nlp_precompute(solver_, in_, out_);
    } else if (start == nullptr) {
      ocp_nlp_solver_reset_qp_memory(solver_, in_, out_);
    }
    SetStart(start);
    counts_ = {};
    const int status = ocp_nlp_solve(solver_, in_, out_);
    bench::SolutionFile solution;
    solution.solve_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
            .count();
    Report(status, &solution);
    return solution;
  }

 private:
  struct Function {
    external_function_generic base;  // First: acados sees only this.
    AcadosOcp* owner;
    int k;
  };
  using Method = void (AcadosOcp::*)(int k, const double* x, const double* u,
                                     void** in, void** out);

  template <Method method>
  static void Evaluate(void* self, ext_fun_arg_t*, void** in, ext_fun_arg_t*,
                       void** out) {
    const auto* f = static_cast<Function*>(self);
    (f->owner->*method)(f->k, Values(in[0]), Values(in[1]), in, out);
  }

  template <Method method>
  void* MakeFunction(int k) {
    functions_.push_back(std::make_unique<Function>());
    Function& f = *functions_.back();
    f.base.evaluate = Evaluate<method>;
    f.base.get_external_workspace_requirement = [](void*) { return size_t{0}; };
    f.base.set_external_workspace = [](void*, void*) {};
    f.owner = this;
    f.k = k;
    return &f;
  }

  static double* Values(void* argument) {
    const auto* v = static_cast<blasfeo_dvec_args*>(argument);
    return v->x->pa + v->xi;
  }

  std::vector<Stage> Stages() const {
    const bench::CompiledOcp& ocp = flat_->ocp();
    std::vector<Stage> stages(ocp.horizon() + 1);
    for (int k = 0; k <= ocp.horizon(); ++k) {
      Stage& stage = stages[k];
      stage.nx = ocp.stage(k).num_states;
      stage.nu = ocp.stage(k).num_controls;
      stage.nh = ocp.stage(k).num_constraints;
      const auto bounds = [&](int offset, int size, std::vector<int>* bounded,
                              std::vector<int>* fixed) {
        for (int i = 0; i < size; ++i) {
          const double lower = flat_->x_lower()[offset + i];
          const double upper = flat_->x_upper()[offset + i];
          if (std::isinf(lower) && std::isinf(upper)) continue;
          if (lower == upper) fixed->push_back(bounded->size());
          bounded->push_back(i);
        }
      };
      bounds(flat_->control_offset(k), stage.nu, &stage.controls,
             &stage.fixed_controls);
      bounds(flat_->state_offset(k), stage.nx, &stage.states,
             &stage.fixed_states);
      for (int i = 0; i < stage.nh; ++i) {
        const int row = flat_->constraint_offset(k) + i;
        if (flat_->c_lower()[row] == flat_->c_upper()[row]) {
          stage.equalities.push_back(i);
        }
      }
    }
    return stages;
  }

  std::string Get(const std::string& name, const std::string& otherwise) const {
    std::string found = otherwise;
    for (const auto& [key, value] : options_) {
      if (key == name) found = value;
      if (warm_ && key == "when_warm_" + name) found = value;
    }
    return found;
  }

  void Create() {
    const int horizon = static_cast<int>(stages_.size()) - 1;
    const int condense = std::stoi(Get("condense", "1"));
    exact_ = Choose<bool>({{"exact", true}, {"gauss_newton", false}},
                          Get("hessian", "gauss_newton"));
    ocp_nlp_plan_t* plan = ocp_nlp_plan_create(horizon);
    plan->ocp_qp_solver_plan.qp_solver =
        condense == 0 ? FULL_CONDENSING_HPIPM : PARTIAL_CONDENSING_HPIPM;
    plan->relaxed_ocp_qp_solver_plan = plan->ocp_qp_solver_plan;
    plan->nlp_solver =
        rti_ ? SQP_RTI
             : Choose<ocp_nlp_solver_t>(
                   {{"sqp", SQP}, {"feasible_qp", SQP_WITH_FEASIBLE_QP}},
                   Get("nlp_solver", "sqp"));
    plan->regularization =
        Choose<ocp_nlp_reg_t>({{"none", NO_REGULARIZE},
                               {"mirror", MIRROR},
                               {"project", PROJECT},
                               {"project_reduc_hess", PROJECT_REDUC_HESS},
                               {"convexify", CONVEXIFY},
                               {"gershgorin", GERSHGORIN_LEVENBERG_MARQUARDT}},
                              Get("regularize", "none"));
    plan->globalization = Choose<ocp_nlp_globalization_t>(
        {{"fixed_step", FIXED_STEP},
         {"merit", MERIT_BACKTRACKING},
         {"funnel", FUNNEL_L1PEN_LINESEARCH}},
        rti_ ? "fixed_step" : Get("globalization", "fixed_step"));
    funnel_ = plan->globalization == FUNNEL_L1PEN_LINESEARCH;
    for (int k = 0; k <= horizon; ++k) {
      plan->nlp_cost[k] = EXTERNAL;
      plan->nlp_constraints[k] = BGH;
      if (k < horizon) plan->nlp_dynamics[k] = DISCRETE_MODEL;
    }
    config_ = ocp_nlp_config_create(*plan);
    ocp_nlp_plan_destroy(plan);

    dims_ = ocp_nlp_dims_create(config_);
    std::vector<int> nx, nu, zero(horizon + 1, 0);
    int largest = 1;
    for (const Stage& stage : stages_) {
      nx.push_back(stage.nx);
      nu.push_back(stage.nu);
      largest = std::max(largest, stage.nx + stage.nu);
    }
    ocp_nlp_dims_set_opt_vars(config_, dims_, "nx", nx.data());
    ocp_nlp_dims_set_opt_vars(config_, dims_, "nu", nu.data());
    for (const char* name : {"nz", "ns", "np"}) {
      ocp_nlp_dims_set_opt_vars(config_, dims_, name, zero.data());
    }
    const bool mark = Get("mark_equalities", "0") == "1";
    for (int k = 0; k <= horizon; ++k) {
      const Stage& stage = stages_[k];
      const auto set = [&](const char* name, size_t size) {
        const int value = static_cast<int>(size);
        ocp_nlp_dims_set_constraints(config_, dims_, k, name, &value);
      };
      set("nbx", stage.states.size());
      set("nbu", stage.controls.size());
      set("nh", stage.nh);
      // It eliminates fixed states of the first stage, and takes no others.
      if (k == 0) set("nbxe", stage.fixed_states.size());
      if (mark) {
        set("nbue", stage.fixed_controls.size());
        set("nhe", stage.equalities.size());
      }
      const StageFunctions& f = flat_->ocp().stage(k);
      for (const CompiledFunction* part :
           {&f.dynamics_jacobian, &f.residuals_jacobian,
            &f.constraints_jacobian}) {
        if (*part) largest = std::max(largest, part->output(1).nonzeros());
      }
      for (const CompiledFunction* part :
           {&f.cost_hessian, &f.dynamics_hessian, &f.constraints_hessian,
            &f.residuals_hessian}) {
        if (*part) largest = std::max(largest, part->output(0).nonzeros());
      }
      largest = std::max(largest, f.num_residuals);
    }
    values_.resize(largest);
    residuals_.resize(largest);

    in_ = ocp_nlp_in_create(config_, dims_);
    out_ = ocp_nlp_out_create(config_, dims_);
    double one = 1.0;
    for (int k = 0; k <= horizon; ++k) {
      Stage& stage = stages_[k];
      if (k < horizon) {
        const auto set = [&](const char* name, void* f) {
          ocp_nlp_dynamics_model_set(config_, dims_, in_, k, name, f);
        };
        ocp_nlp_in_set(config_, dims_, in_, k, "Ts", &one);
        set("disc_dyn_fun", MakeFunction<&AcadosOcp::Dynamics>(k));
        set("disc_dyn_fun_jac", MakeFunction<&AcadosOcp::DynamicsJacobian>(k));
        set("disc_dyn_fun_jac_hess",
            MakeFunction<&AcadosOcp::DynamicsHessian>(k));
      }
      const auto set_cost = [&](const char* name, void* value) {
        ocp_nlp_cost_model_set(config_, dims_, in_, k, name, value);
      };
      set_cost("scaling", &one);
      set_cost("ext_cost_fun", MakeFunction<&AcadosOcp::Cost>(k));
      set_cost("ext_cost_fun_jac_hess",
               MakeFunction<&AcadosOcp::CostHessian>(k));
      const auto set = [&](const char* name, void* value) {
        ocp_nlp_constraints_model_set(config_, dims_, in_, out_, k, name,
                                      value);
      };
      if (!stage.controls.empty()) set("idxbu", stage.controls.data());
      if (!stage.states.empty()) set("idxbx", stage.states.data());
      if (k == 0 && !stage.fixed_states.empty()) {
        set("idxbxe", stage.fixed_states.data());
      }
      if (mark && !stage.fixed_controls.empty()) {
        set("idxbue", stage.fixed_controls.data());
      }
      if (mark && !stage.equalities.empty()) {
        set("idxhe", stage.equalities.data());
      }
      if (stage.nh > 0) {
        set("nl_constr_h_fun", MakeFunction<&AcadosOcp::Constraints>(k));
        set("nl_constr_h_fun_jac",
            MakeFunction<&AcadosOcp::ConstraintsJacobian>(k));
        set("nl_constr_h_fun_jac_hess",
            MakeFunction<&AcadosOcp::ConstraintsHessian>(k));
      }
    }

    options_struct_ = ocp_nlp_solver_opts_create(config_, dims_);
    int exact = exact_;
    Set("exact_hess", &exact);
    if (condense > 0) {
      int blocks = std::max(1, (horizon + condense - 1) / condense);
      Set("qp_cond_N", &blocks);
    }
  }

  void Set(const std::string& name, void* value) {
    ocp_nlp_solver_opts_set(config_, options_struct_, name.c_str(), value);
  }

  void Set(const std::string& name, const std::string& value) {
    int integer = std::atoi(value.c_str());
    bool boolean = integer != 0;
    double real = std::atof(value.c_str());
    if (name == "qp_hpipm_mode") {
      Set(name, const_cast<char*>(value.c_str()));
    } else if (kIntegers.count(name) > 0) {
      Set(name, &integer);
    } else if (kBooleans.count(name) > 0) {
      Set(name, &boolean);
    } else {
      Set(name, &real);
    }
  }

  void SetOptions() {
    Set("warm_start_first_qp", "0");  // A warm start may have set it.
    Set("tol_min_step_norm", funnel_ ? "1e-12" : "0");
    if (funnel_) {
      Set("globalization_alpha_min", "1e-17");
      Set("globalization_eps_sufficient_descent", "1e-6");
      Set("globalization_full_step_dual", "1");
      Set("eval_residual_at_max_iter", "1");
    }
    static const std::set<std::string> ours = {
        "hessian",  "regularize", "globalization",   "nlp_solver",
        "condense", "time_limit", "mark_equalities", "start"};
    // Those of the QP last: setting tol_stat sets qp_tol_stat too.
    for (const bool qp : {false, true}) {
      for (auto [name, value] : options_) {
        if (name.rfind("when_warm_", 0) == 0) {
          if (!warm_) continue;
          name = name.substr(10);
        }
        if ((name.rfind("qp_", 0) == 0) != qp || ours.count(name) > 0 ||
            bench::IsSequenceOption(name)) {
          continue;
        }
        // One iteration has no use for these.
        if (rti_ &&
            (name == "max_iter" || name == "eval_residual_at_max_iter" ||
             name.rfind("globalization_", 0) == 0)) {
          continue;
        }
        Set(name, value);
      }
    }
    if (!rti_) Set("timeout_max_time", Get("time_limit", "0"));
  }

  void SetBounds() {
    const auto bounds =
        [&](int k, const char* lower_name, const char* upper_name,
            const std::vector<double>& lower, const std::vector<double>& upper,
            int offset, const std::vector<int>* which, int size) {
          if (size == 0) return;
          std::vector<double> l(size), u(size);
          for (int i = 0; i < size; ++i) {
            const int at = offset + (which != nullptr ? (*which)[i] : i);
            // What acados takes for infinity.
            l[i] = std::max(lower[at], -ACADOS_INFTY);
            u[i] = std::min(upper[at], ACADOS_INFTY);
          }
          ocp_nlp_constraints_model_set(config_, dims_, in_, out_, k,
                                        lower_name, l.data());
          ocp_nlp_constraints_model_set(config_, dims_, in_, out_, k,
                                        upper_name, u.data());
        };
    for (int k = 0; k < static_cast<int>(stages_.size()); ++k) {
      const Stage& stage = stages_[k];
      bounds(k, "lbu", "ubu", flat_->x_lower(), flat_->x_upper(),
             flat_->control_offset(k), &stage.controls,
             static_cast<int>(stage.controls.size()));
      bounds(k, "lbx", "ubx", flat_->x_lower(), flat_->x_upper(),
             flat_->state_offset(k), &stage.states,
             static_cast<int>(stage.states.size()));
      bounds(k, "lh", "uh", flat_->c_lower(), flat_->c_upper(),
             flat_->constraint_offset(k), nullptr, stage.nh);
    }
  }

  // Calls f(row, multiplier) for every row of a stage, where the multiplier is
  // its place in a flat solution.
  template <typename Solution, typename F>
  void ForEachMultiplier(int k, Solution* solution, const F& f) const {
    const Stage& stage = stages_[k];
    int row = 0;
    for (const int i : stage.controls) {
      f(row++, &solution->z[flat_->control_offset(k) + i]);
    }
    for (const int i : stage.states) {
      f(row++, &solution->z[flat_->state_offset(k) + i]);
    }
    for (int i = 0; i < stage.nh; ++i) {
      f(row++, &solution->lambda[flat_->constraint_offset(k) + i]);
    }
  }

  void SetStart(const bench::SolutionFile* start) {
    const std::vector<double>& x =
        start != nullptr ? start->x : flat_->x_start();
    for (int k = 0; k < static_cast<int>(stages_.size()); ++k) {
      const auto set = [&](const char* name, const double* values) {
        ocp_nlp_out_set(config_, dims_, out_, in_, k, name,
                        const_cast<double*>(values));
      };
      set("x", x.data() + flat_->state_offset(k));
      set("u", x.data() + flat_->control_offset(k));
      const int rows = stages_[k].rows();
      std::vector<double> lam(2 * rows, 0.0);
      if (start != nullptr) {
        ForEachMultiplier(k, start, [&](int row, const double* y) {
          lam[row] = std::max(-*y, 0.0);
          lam[rows + row] = std::max(*y, 0.0);
        });
      }
      set("lam", lam.data());
      if (k + 1 == static_cast<int>(stages_.size())) break;
      const std::vector<double> zero(stages_[k + 1].nx, 0.0);
      set("pi", start != nullptr ? &start->lambda[flat_->gap_offset(k)]
                                 : zero.data());
    }
  }

  void Report(int status, bench::SolutionFile* solution) {
    const auto seconds = [&](const char* name) {
      double value = 0.0;
      ocp_nlp_get(solver_, name, &value);
      return value;
    };
    static const std::map<int, const char*> kClaims = {
        {ACADOS_SUCCESS, "converged"},
        {ACADOS_MAXITER, "max_iterations"},
        {ACADOS_TIMEOUT, "time_limit"},
        {ACADOS_INFEASIBLE, "infeasible"},
        {ACADOS_UNBOUNDED, "unbounded"}};
    static const std::map<int, const char*> kNames = {
        {ACADOS_NAN_DETECTED, "NaN"},
        {ACADOS_MINSTEP, "smallest step"},
        {ACADOS_QP_FAILURE, "QP failed"}};
    const auto claim = kClaims.find(status);
    solution->claimed_status =
        claim == kClaims.end() ? "failed" : claim->second;
    // One iteration does not test anything.
    if (rti_ && status == ACADOS_SUCCESS) {
      solution->claimed_status = "max_iterations";
    }
    const auto name = kNames.find(status);
    solution->message = "acados status " + std::to_string(status);
    if (name != kNames.end()) {
      solution->message += std::string(", ") + name->second;
    }
    int iterations = 1, qp_iterations = 0;
    if (!rti_) {
      ocp_nlp_get(solver_, "sqp_iter", &iterations);
    }
    int rows = 0, columns = 0;
    double* table = nullptr;
    ocp_nlp_get(solver_, "stat_m", &rows);
    ocp_nlp_get(solver_, "stat_n", &columns);
    ocp_nlp_get(solver_, "stat", &table);
    // Columns: four residuals, then status and iterations of the QP. One
    // iteration writes only the last two.
    const int column = rti_ ? 1 : 5;
    for (int i = 1; i < std::min(rows, iterations + 1); ++i) {
      qp_iterations += static_cast<int>(table[i * columns + column]);
    }
    solution->iterations = iterations;
    // acados reads its clock once per horizon. This includes its own products
    // with the Jacobians and, in line searches, its merit function.
    solution->evaluation_seconds = seconds("time_lin") + seconds("time_glob");
    solution->objective_evaluations = counts_.objective;
    solution->gradient_evaluations = counts_.gradient;
    solution->constraint_evaluations = counts_.constraints;
    solution->jacobian_evaluations = counts_.jacobian;
    solution->hessian_evaluations = counts_.hessian;
    solution->details = {{"qp_iterations", qp_iterations},
                         {"linear_algebra", seconds("time_qp")},
                         {"condensing", seconds("time_qp_xcond")},
                         {"regularization", seconds("time_reg")}};
    if (rti_)
      solution->details.emplace_back("feedback", seconds("time_feedback"));

    solution->x.assign(flat_->num_variables(), 0.0);
    solution->z.assign(flat_->num_variables(), 0.0);
    solution->lambda.assign(flat_->num_constraints(), 0.0);
    for (int k = 0; k < static_cast<int>(stages_.size()); ++k) {
      const auto get = [&](const char* name, double* values) {
        ocp_nlp_out_get(config_, dims_, out_, k, name, values);
      };
      get("x", solution->x.data() + flat_->state_offset(k));
      get("u", solution->x.data() + flat_->control_offset(k));
      if (k + 1 < static_cast<int>(stages_.size())) {
        get("pi", &solution->lambda[flat_->gap_offset(k)]);
      }
      const int size = stages_[k].rows();
      std::vector<double> lam(2 * size);
      get("lam", lam.data());
      ForEachMultiplier(k, solution, [&](int row, double* y) {
        *y = lam[size + row] - lam[row];
      });
    }
  }

  void Free() {
    if (solver_ != nullptr) ocp_nlp_solver_destroy(solver_);
    if (options_struct_ != nullptr)
      ocp_nlp_solver_opts_destroy(options_struct_);
    if (in_ != nullptr) ocp_nlp_in_destroy(in_);
    if (out_ != nullptr) ocp_nlp_out_destroy(out_);
    if (dims_ != nullptr) ocp_nlp_dims_destroy(dims_);
    if (config_ != nullptr) ocp_nlp_config_destroy(config_);
    solver_ = nullptr;
    options_struct_ = nullptr;
    in_ = nullptr;
    out_ = nullptr;
    dims_ = nullptr;
    config_ = nullptr;
    functions_.clear();
  }

  // Our columns are [x, u]; acados's are [u, x].
  int Column(int k, int local) const {
    const Stage& stage = stages_[k];
    return local < stage.nx ? stage.nu + local : local - stage.nx;
  }

  // Writes the transpose of a Jacobian in values_.
  void WriteJacobian(int k, const Pattern& pattern, blasfeo_dmat* out,
                     int column) const {
    blasfeo_dgese(stages_[k].nx + stages_[k].nu, pattern.rows, 0.0, out, 0,
                  column);
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      BLASFEO_DMATEL(out, Column(k, pattern.col[e]), column + pattern.row[e]) =
          values_[e];
    }
  }

  // Adds a sum of second derivatives. acados reads lower triangles only.
  void AddHessian(CompiledFunction& f, int k, const double* x, const double* u,
                  const double* weights, blasfeo_dmat* out) {
    if (!f || f.output(0).nonzeros() == 0) return;
    f(k, x, u, nullptr, weights, values_.data());
    const Pattern& pattern = f.output(0);
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      const int i = Column(k, pattern.row[e]), j = Column(k, pattern.col[e]);
      BLASFEO_DMATEL(out, std::max(i, j), std::min(i, j)) += values_[e];
    }
  }

  void Dynamics(int k, const double* x, const double* u, void**, void** out) {
    counts_.constraints += k == 0;
    flat_->functions(k).dynamics(k, x, u, nullptr, nullptr, Values(out[0]));
  }

  void DynamicsJacobian(int k, const double* x, const double* u, void**,
                        void** out) {
    counts_.jacobian += k == 0;
    CompiledFunction& f = flat_->functions(k).dynamics_jacobian;
    f(k, x, u, nullptr, nullptr, Values(out[0]), values_.data());
    const auto* jacobian = static_cast<blasfeo_dmat_args*>(out[1]);
    WriteJacobian(k, f.output(1), jacobian->A, jacobian->aj);
  }

  void DynamicsHessian(int k, const double* x, const double* u, void** in,
                       void** out) {
    DynamicsJacobian(k, x, u, in, out);
    const int n = stages_[k].nx + stages_[k].nu;
    blasfeo_dmat* hessian = static_cast<blasfeo_dmat_args*>(out[2])->A;
    blasfeo_dgese(n, n, 0.0, hessian, 0, 0);
    AddHessian(flat_->functions(k).dynamics_hessian, k, x, u, Values(in[2]),
               hessian);
  }

  void Constraints(int k, const double* x, const double* u, void**,
                   void** out) {
    flat_->functions(k).constraints(k, x, u, nullptr, nullptr, Values(out[0]));
  }

  void ConstraintsJacobian(int k, const double* x, const double* u, void**,
                           void** out) {
    CompiledFunction& f = flat_->functions(k).constraints_jacobian;
    f(k, x, u, nullptr, nullptr, Values(out[0]), values_.data());
    const auto* jacobian = static_cast<blasfeo_dmat_args*>(out[1]);
    WriteJacobian(k, f.output(1), jacobian->A, jacobian->aj);
  }

  void ConstraintsHessian(int k, const double* x, const double* u, void** in,
                          void** out) {
    ConstraintsJacobian(k, x, u, in, out);
    const int n = stages_[k].nx + stages_[k].nu;
    blasfeo_dmat* hessian = static_cast<blasfeo_dmat_args*>(out[2])->A;
    blasfeo_dgese(n, n, 0.0, hessian, 0, 0);
    AddHessian(flat_->functions(k).constraints_hessian, k, x, u, Values(in[2]),
               hessian);
  }

  void Cost(int k, const double* x, const double* u, void**, void** out) {
    counts_.objective += k == 0;
    StageFunctions& f = flat_->functions(k);
    double value = 0.0;
    if (f.cost) f.cost(k, x, u, nullptr, nullptr, &value);
    if (f.residuals) {
      f.residuals(k, x, u, nullptr, nullptr, residuals_.data());
      for (int i = 0; i < f.num_residuals; ++i) {
        value += 0.5 * residuals_[i] * residuals_[i];
      }
    }
    *static_cast<double*>(out[0]) = value;
  }

  void CostHessian(int k, const double* x, const double* u, void**,
                   void** out) {
    counts_.gradient += k == 0;
    counts_.hessian += k == 0;
    StageFunctions& f = flat_->functions(k);
    const int n = f.num_variables();
    double value = 0.0;
    double* gradient = static_cast<blasfeo_dvec*>(out[1])->pa;
    auto* hessian = static_cast<blasfeo_dmat*>(out[2]);
    std::fill_n(gradient, n, 0.0);
    blasfeo_dgese(n, n, 0.0, hessian, 0, 0);
    if (f.cost_gradient) {
      f.cost_gradient(k, x, u, nullptr, nullptr, &value, values_.data());
      for (int i = 0; i < n; ++i) gradient[Column(k, i)] = values_[i];
      AddHessian(f.cost_hessian, k, x, u, nullptr, hessian);
    }
    if (f.residuals_jacobian) {
      f.residuals_jacobian(k, x, u, nullptr, nullptr, residuals_.data(),
                           values_.data());
      const Pattern& pattern = f.residuals_jacobian.output(1);
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        gradient[Column(k, pattern.col[e])] +=
            values_[e] * residuals_[pattern.row[e]];
      }
      for (int i = 0; i < f.num_residuals; ++i) {
        value += 0.5 * residuals_[i] * residuals_[i];
      }
      blasfeo_dmat& jacobian = Scratch(n, f.num_residuals);
      WriteJacobian(k, pattern, &jacobian, 0);
      blasfeo_dsyrk_ln(n, f.num_residuals, 1.0, &jacobian, 0, 0, &jacobian, 0,
                       0, 1.0, hessian, 0, 0, hessian, 0, 0);
      if (exact_) {
        AddHessian(f.residuals_hessian, k, x, u, residuals_.data(), hessian);
      }
    }
    *static_cast<double*>(out[0]) = value;
  }

  // One matrix for each shape.
  blasfeo_dmat& Scratch(int rows, int columns) {
    const auto [at, is_new] = scratch_.try_emplace({rows, columns});
    if (is_new) blasfeo_allocate_dmat(rows, columns, &at->second);
    return at->second;
  }

  const Options options_;
  const bool one_iteration_;
  bench::FlatOcp* flat_ = nullptr;
  std::vector<Stage> stages_;
  std::vector<std::string> parts_;
  bool warm_ = false, rti_ = false, exact_ = false, funnel_ = false;
  ocp_nlp_config* config_ = nullptr;
  ocp_nlp_dims* dims_ = nullptr;
  ocp_nlp_in* in_ = nullptr;
  ocp_nlp_out* out_ = nullptr;
  void* options_struct_ = nullptr;
  ocp_nlp_solver* solver_ = nullptr;
  std::vector<std::unique_ptr<Function>> functions_;
  std::vector<double> values_, residuals_;
  std::map<std::pair<int, int>, blasfeo_dmat> scratch_;
  bench::OcpEvaluationCounts counts_;
};

int Run(const bench::SolverArgs& args) {
  Options options = args.options;
  options.emplace_back("time_limit", std::to_string(args.time_limit));
  AcadosOcp solver(options, bench::Option(args, "one_iteration", "0") == "1");
  const auto solve = [&](bench::FlatOcp& problem,
                         const bench::SolutionFile* start) {
    if (problem.ocp().num_parameters() > 0) {
      bench::SolutionFile none;
      none.message = "acados has no free parameters";
      none.x = problem.x_start();
      none.z.assign(problem.num_variables(), 0.0);
      none.lambda.assign(problem.num_constraints(), 0.0);
      return none;
    }
    return solver.Solve(&problem, start);
  };
  if (bench::IsSequence(args)) return bench::RunSequence(args, solve);
  bench::FlatOcp flat(bench::CompiledOcp::LoadById(args.problem));
  const std::string path = bench::Option(args, "start", "");
  bench::SolutionFile start;
  if (!path.empty()) {
    if (!bench::ReadSolutionFile(path, &start)) {
      throw BadOption("cannot read " + path);
    }
    flat.set_x_start(start.x);
  }
  bench::PerturbFlat(args, &flat);
  start.x = flat.x_start();
  const bench::SolutionFile solution =
      solve(flat, path.empty() ? nullptr : &start);
  return bench::WriteSolutionFile(args.solution_path, solution) ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::printf("0.6.2\n");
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
