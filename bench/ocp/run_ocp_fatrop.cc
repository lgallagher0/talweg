// Runs FATROP on one control problem, stage by stage through its C interface.
// See bench/nlp/solver_args.h for the arguments. Options are FATROP's own
// names, plus gauss_newton=1 to leave out second derivatives of residuals and
// undo_bound_relaxation=1 to cancel its built-in relaxation of bounds.
//
// FATROP has no global parameters, so they become extra states that stay
// constant. It has no variable bounds either, so those become inequality rows,
// which is also what CasADi does for it.

#include <fatrop/ocp/OCPCInterface.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "bench/common/solution_file.h"
#include "bench/nlp/solver_args.h"
#include "bench/ocp/flat_ocp.h"
#include "bench/ocp/sequence.h"

namespace {

using bench::AddToDense;
using bench::CompiledFunction;

using bench::Pattern;
using bench::ScopedTimer;
using bench::StageFunctions;

// One equality or inequality row: a bounded variable or a constraint.
struct Row {
  bool is_constraint = false;
  int index = 0;        // Constraint index, or position among [u, x, p].
  double target = 0.0;  // For equalities.
  double lower = 0.0, upper = 0.0;
};

struct Stage {
  int nx = 0;  // Own states, without the parameters.
  int nu = 0;
  std::vector<Row> equalities, inequalities;
};

class FatropOcp {
 public:
  // `start` is a warm start, or null. FATROP's C interface takes no
  // multipliers.
  FatropOcp(bench::FlatOcp* flat, const bench::SolutionFile* start)
      : flat_(*flat), ocp_(flat->ocp()), start_(start) {
    const bench::CompiledOcp& ocp = ocp_;
    const OcpProblemData& data = ocp.data();
    np_ = ocp.num_parameters();
    size_t largest = 1;
    for (int k = 0; k <= ocp.horizon(); ++k) {
      const StageFunctions& f = ocp.stage(k);
      Stage stage;
      stage.nx = f.num_states;
      stage.nu = f.num_controls;
      auto bound = [&](int index, double lower, double upper) {
        if (std::isinf(lower) && std::isinf(upper)) return;
        Row row;
        row.index = index;
        row.target = row.lower = lower;
        row.upper = upper;
        (lower == upper ? stage.equalities : stage.inequalities).push_back(row);
      };
      for (int i = 0; i < stage.nu; ++i) {
        bound(i, data.u_lower[ocp.u_offset(k) + i],
              data.u_upper[ocp.u_offset(k) + i]);
      }
      for (int i = 0; i < stage.nx; ++i) {
        if (k == 0 && data.initial_free[i] == 0) {
          bound(stage.nu + i, data.initial_state[i], data.initial_state[i]);
        } else {
          bound(stage.nu + i, data.x_lower[ocp.x_offset(k) + i],
                data.x_upper[ocp.x_offset(k) + i]);
        }
      }
      if (k == 0) {
        for (int i = 0; i < np_; ++i) {
          bound(stage.nu + stage.nx + i, data.p_lower[i], data.p_upper[i]);
        }
      }
      for (int i = 0; i < f.num_constraints; ++i) {
        Row row;
        row.is_constraint = true;
        row.index = i;
        row.target = row.lower = data.c_lower[ocp.c_offset(k) + i];
        row.upper = data.c_upper[ocp.c_offset(k) + i];
        if (std::isinf(row.lower) && std::isinf(row.upper)) continue;
        (row.lower == row.upper ? stage.equalities : stage.inequalities)
            .push_back(row);
      }
      const size_t n = f.num_variables() + 1;
      const size_t rows = std::max<size_t>(
          {n + np_, static_cast<size_t>(f.num_constraints + 1),
           static_cast<size_t>(f.num_residuals + 1),
           stage.equalities.size() + 1, stage.inequalities.size() + 1});
      largest = std::max(largest, (n + np_ + 1) * rows);
      stages_.push_back(std::move(stage));
    }
    values_.resize(largest);
    dense_.resize(largest);
    vector_.resize(largest);
  }

  FatropOcpCInterface Interface() {
    FatropOcpCInterface c = {};
    c.get_nx = [](int k, void* self) { return Self(self).states(k); };
    c.get_nu = [](int k, void* self) { return Self(self).stages_[k].nu; };
    c.get_ng = [](int k, void* self) {
      return static_cast<int>(Self(self).stages_[k].equalities.size());
    };
    c.get_ng_ineq = [](int k, void* self) {
      return static_cast<int>(Self(self).stages_[k].inequalities.size());
    };
    c.get_n_stage_params = [](int, void*) { return 0; };
    c.get_n_global_params = [](void*) { return 0; };
    c.get_default_stage_params = [](double*, int, void*) { return 0; };
    c.get_default_global_params = [](double*, void*) { return 0; };
    c.get_horizon_length = [](void* self) {
      return Self(self).ocp_.horizon() + 1;
    };
    c.get_bounds = [](double* lower, double* upper, int k, void* self) {
      const bool tighten = Self(self).undo_relaxation_;
      const auto relaxation = [&](double bound) {
        if (!tighten || std::isinf(bound)) return 0.0;
        return kRelaxation * std::max(1.0, std::abs(bound));
      };
      for (const Row& row : Self(self).stages_[k].inequalities) {
        *lower++ = row.lower + relaxation(row.lower);
        *upper++ = row.upper - relaxation(row.upper);
      }
      return 0;
    };
    c.get_initial_xk = [](double* x, int k, void* self) {
      const FatropOcp& ocp = Self(self);
      const double* guess = ocp.guess();
      std::copy_n(guess + ocp.flat_.state_offset(k), ocp.stages_[k].nx, x);
      std::copy_n(guess + ocp.flat_.parameter_offset(), ocp.np_,
                  x + ocp.stages_[k].nx);
      return 0;
    };
    c.get_initial_uk = [](double* u, int k, void* self) {
      const FatropOcp& ocp = Self(self);
      std::copy_n(ocp.guess() + ocp.flat_.control_offset(k), ocp.stages_[k].nu,
                  u);
      return 0;
    };
    // Evaluations over the whole horizon. Returning 0 would mean "not
    // implemented": FATROP 1.1.8 then takes the objective to be zero and
    // evaluates the rest again stage by stage, through eval_BAbt and so on.
    // Those are left null, so that this mistake crashes.
    constexpr int kHandled = 1;
    c.full_eval_lag_hess = [](double scale, const double* primal,
                              const double* dual, const double*, const double*,
                              blasfeo_dmat* out, const FatropOcpCDims* dims,
                              void* self) {
      ScopedTimer timer(&Self(self).evaluation_seconds_);
      ++Self(self).counts_.hessian;
      for (int k = 0; k < dims->K; ++k) {
        const double* u = primal + dims->ux_offs[k];
        const double* dynamics =
            k + 1 < dims->K ? dual + dims->dyn_eq_offs[k] : nullptr;
        Self(self).Hessian(scale, u, u + dims->nu[k], dynamics,
                           dual + dims->g_offs[k], dual + dims->g_ineq_offs[k],
                           out + k, k);
      }
      return kHandled;
    };
    c.full_eval_constr_jac = [](const double* primal, const double*,
                                const double*, blasfeo_dmat* dynamics,
                                blasfeo_dmat* equalities,
                                blasfeo_dmat* inequalities,
                                const FatropOcpCDims* dims, void* self) {
      ScopedTimer timer(&Self(self).evaluation_seconds_);
      ++Self(self).counts_.jacobian;
      for (int k = 0; k < dims->K; ++k) {
        const double* u = primal + dims->ux_offs[k];
        const double* x = u + dims->nu[k];
        const Stage& stage = Self(self).stages_[k];
        if (k + 1 < dims->K) Self(self).Dynamics(u, x, dynamics + k, k);
        Self(self).RowJacobian(stage.equalities, u, x, equalities + k, k);
        Self(self).RowJacobian(stage.inequalities, u, x, inequalities + k, k);
      }
      return kHandled;
    };
    c.full_eval_contr_viol = [](const double* primal, const double*,
                                const double*, double* out,
                                const FatropOcpCDims* dims, void* self) {
      ScopedTimer timer(&Self(self).evaluation_seconds_);
      ++Self(self).counts_.constraints;
      for (int k = 0; k < dims->K; ++k) {
        const double* u = primal + dims->ux_offs[k];
        const double* x = u + dims->nu[k];
        const Stage& stage = Self(self).stages_[k];
        if (k + 1 < dims->K) {
          const double* next = primal + dims->ux_offs[k + 1] + dims->nu[k + 1];
          Self(self).Gap(next, u, x, out + dims->dyn_eq_offs[k], k);
        }
        Self(self).RowValues(stage.equalities, true, u, x,
                             out + dims->g_offs[k], k);
        Self(self).RowValues(stage.inequalities, false, u, x,
                             out + dims->g_ineq_offs[k], k);
      }
      return kHandled;
    };
    c.full_eval_obj_grad = [](double scale, const double* primal, const double*,
                              const double*, double* out,
                              const FatropOcpCDims* dims, void* self) {
      ScopedTimer timer(&Self(self).evaluation_seconds_);
      ++Self(self).counts_.gradient;
      for (int k = 0; k < dims->K; ++k) {
        const double* u = primal + dims->ux_offs[k];
        Self(self).Gradient(scale, u, u + dims->nu[k], out + dims->ux_offs[k],
                            k);
      }
      return kHandled;
    };
    c.full_eval_obj = [](double scale, const double* primal, const double*,
                         const double*, double* out, const FatropOcpCDims* dims,
                         void* self) {
      ScopedTimer timer(&Self(self).evaluation_seconds_);
      ++Self(self).counts_.objective;
      *out = 0.0;
      for (int k = 0; k < dims->K; ++k) {
        const double* u = primal + dims->ux_offs[k];
        double value = 0.0;
        Self(self).Cost(scale, u, u + dims->nu[k], &value, k);
        *out += value;
      }
      return kHandled;
    };
    c.user_data = this;
    return c;
  }

  // Translates FATROP's order, [u_0, x_0, u_1, ...] and multipliers by kind of
  // row, into the flat one.
  void Unpack(const std::vector<double>& primal,
              const std::vector<double>& dual, const FatropOcpCDims& dims,
              bench::SolutionFile* solution) const {
    solution->x.assign(flat_.num_variables(), 0.0);
    solution->z.assign(flat_.num_variables(), 0.0);
    solution->lambda.assign(flat_.num_constraints(), 0.0);
    for (int k = 0; k <= ocp_.horizon(); ++k) {
      const Stage& stage = stages_[k];
      const double* u = primal.data() + dims.ux_offs[k];
      const double* x = u + stage.nu;
      std::copy_n(x, stage.nx, &solution->x[flat_.state_offset(k)]);
      std::copy_n(u, stage.nu, solution->x.data() + flat_.control_offset(k));
      if (k == 0) {
        std::copy_n(x + stage.nx, np_,
                    solution->x.data() + flat_.parameter_offset());
      }
      if (k < ocp_.horizon()) {
        std::copy_n(dual.data() + dims.dyn_eq_offs[k], stages_[k + 1].nx,
                    &solution->lambda[flat_.gap_offset(k)]);
      }
      const auto unpack = [&](const std::vector<Row>& rows, const double* y) {
        for (const Row& row : rows) {
          if (row.is_constraint) {
            solution->lambda[flat_.constraint_offset(k) + row.index] = *y++;
          } else if (row.index < stage.nu) {
            solution->z[flat_.control_offset(k) + row.index] = *y++;
          } else if (row.index < stage.nu + stage.nx) {
            solution->z[flat_.state_offset(k) + row.index - stage.nu] = *y++;
          } else {
            solution->z[flat_.parameter_offset() + row.index - stage.nu -
                        stage.nx] = *y++;
          }
        }
      };
      unpack(stage.equalities, dual.data() + dims.g_offs[k]);
      unpack(stage.inequalities, dual.data() + dims.g_ineq_offs[k]);
    }
  }

  // FATROP moves every bound out by kRelaxation * max(1, |bound|) and has no
  // option for it. This moves them in first, so that it solves the problem as
  // stated, like bound_relax_factor=0 does for IPOPT.
  void set_undo_relaxation(bool value) { undo_relaxation_ = value; }

  const bench::OcpEvaluationCounts& counts() const { return counts_; }
  double evaluation_seconds() const { return evaluation_seconds_; }

 private:
  // In the order of flat_ocp.h. Without a warm start, the problem's own guess,
  // moved if PerturbFlat was asked to.
  const double* guess() const {
    return start_ != nullptr ? start_->x.data() : flat_.x_start().data();
  }

  static FatropOcp& Self(void* self) { return *static_cast<FatropOcp*>(self); }

  int states(int k) const { return stages_[k].nx + np_; }
  StageFunctions& functions(int k) { return flat_.functions(k); }

  static void Scatter(const std::vector<Row>& rows, const double* multipliers,
                      std::vector<double>* constraints) {
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].is_constraint) (*constraints)[rows[i].index] = multipliers[i];
    }
  }

  // Our columns are [x, u, p]; FATROP's are [u, x, p].
  static int Column(const Stage& stage, int local) {
    if (local < stage.nx) return stage.nu + local;
    if (local < stage.nx + stage.nu) return local - stage.nx;
    return local;
  }

  int Dynamics(const double* u, const double* x, blasfeo_dmat* out, int k) {
    const Stage& stage = stages_[k];
    CompiledFunction& f = functions(k).dynamics_jacobian;
    f(k, x, u, x + stage.nx, nullptr, nullptr, values_.data());
    const int rows = stage.nu + states(k);
    const int columns = states(k + 1);
    std::fill_n(dense_.begin(), rows * columns, 0.0);
    const Pattern& pattern = f.output(1);
    for (int e = 0; e < pattern.nonzeros(); ++e) {
      dense_[Column(stage, pattern.col[e]) + pattern.row[e] * rows] =
          values_[e];
    }
    for (int i = 0; i < np_; ++i) {
      dense_[stage.nu + stage.nx + i + (stages_[k + 1].nx + i) * rows] = 1.0;
    }
    blasfeo_pack_dmat(rows, columns, dense_.data(), rows, out, 0, 0);
    return 0;
  }

  int Gap(const double* next, const double* u, const double* x, double* out,
          int k) {
    const Stage& stage = stages_[k];
    functions(k).dynamics(k, x, u, x + stage.nx, nullptr, out);
    const int nx = stages_[k + 1].nx;
    for (int i = 0; i < nx; ++i) out[i] -= next[i];
    for (int i = 0; i < np_; ++i) {
      out[nx + i] = x[stage.nx + i] - next[nx + i];
    }
    return 0;
  }

  int RowValues(const std::vector<Row>& rows, bool subtract, const double* u,
                const double* x, double* out, int k) {
    if (rows.empty()) return 0;
    const Stage& stage = stages_[k];
    // Constraints come last, so this tells whether there are any.
    if (rows.back().is_constraint) {
      functions(k).constraints(k, x, u, x + stage.nx, nullptr, values_.data());
    }
    for (const Row& row : rows) {
      double value = row.is_constraint      ? values_[row.index]
                     : row.index < stage.nu ? u[row.index]
                                            : x[row.index - stage.nu];
      *out++ = value - (subtract ? row.target : 0.0);
    }
    return 0;
  }

  int RowJacobian(const std::vector<Row>& rows, const double* u,
                  const double* x, blasfeo_dmat* out, int k) {
    if (rows.empty()) return 0;
    const Stage& stage = stages_[k];
    const int n = stage.nu + states(k);
    const int count = static_cast<int>(rows.size());
    std::fill_n(dense_.begin(), n * count, 0.0);
    if (rows.back().is_constraint) {
      CompiledFunction& f = functions(k).constraints_jacobian;
      f(k, x, u, x + stage.nx, nullptr, nullptr, values_.data());
      position_.assign(ocp_.stage(k).num_constraints, -1);
      for (int i = 0; i < count; ++i) {
        if (rows[i].is_constraint) position_[rows[i].index] = i;
      }
      const Pattern& pattern = f.output(1);
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        const int at = position_[pattern.row[e]];
        if (at >= 0) {
          dense_[Column(stage, pattern.col[e]) + at * n] = values_[e];
        }
      }
    }
    for (int i = 0; i < count; ++i) {
      if (!rows[i].is_constraint) dense_[rows[i].index + i * n] = 1.0;
    }
    blasfeo_pack_dmat(n, count, dense_.data(), n, out, 0, 0);
    return 0;
  }

  int Gradient(double scale, const double* u, const double* x, double* out,
               int k) {
    const Stage& stage = stages_[k];
    StageFunctions& f = functions(k);
    std::fill_n(out, stage.nu + states(k), 0.0);
    if (f.residuals_jacobian) {
      f.residuals_jacobian(k, x, u, x + stage.nx, nullptr, vector_.data(),
                           values_.data());
      const Pattern& pattern = f.residuals_jacobian.output(1);
      for (int e = 0; e < pattern.nonzeros(); ++e) {
        out[Column(stage, pattern.col[e])] +=
            scale * values_[e] * vector_[pattern.row[e]];
      }
    }
    if (f.cost_gradient) {
      double cost = 0.0;
      f.cost_gradient(k, x, u, x + stage.nx, nullptr, &cost, values_.data());
      for (int i = 0; i < f.num_variables(); ++i) {
        out[Column(stage, i)] += scale * values_[i];
      }
    }
    return 0;
  }

  int Cost(double scale, const double* u, const double* x, double* out, int k) {
    const Stage& stage = stages_[k];
    StageFunctions& f = functions(k);
    double value = 0.0;
    if (f.residuals) {
      f.residuals(k, x, u, x + stage.nx, nullptr, vector_.data());
      for (int i = 0; i < f.num_residuals; ++i) {
        value += 0.5 * vector_[i] * vector_[i];
      }
    }
    if (f.cost) {
      double cost = 0.0;
      f.cost(k, x, u, x + stage.nx, nullptr, &cost);
      value += cost;
    }
    *out = scale * value;
    return 0;
  }

  int Hessian(double scale, const double* u, const double* x,
              const double* dynamics, const double* equalities,
              const double* inequalities, blasfeo_dmat* out, int k) {
    const Stage& stage = stages_[k];
    const int n = stage.nu + states(k);
    multipliers_.assign(ocp_.stage(k).num_constraints, 0.0);
    Scatter(stage.equalities, equalities, &multipliers_);
    Scatter(stage.inequalities, inequalities, &multipliers_);
    flat_.StageHessian(k, scale, x, u, x + stage.nx,
                       k < ocp_.horizon() ? dynamics : nullptr,
                       multipliers_.data(), values_.data());
    for (int j = 0; j < n; ++j) {
      for (int i = j; i < n; ++i) {
        const int a = Column(stage, i), b = Column(stage, j);
        dense_[a + b * n] = dense_[b + a * n] = values_[i + j * n];
      }
    }
    blasfeo_pack_dmat(n, n, dense_.data(), n, out, 0, 0);
    return 0;
  }

  static constexpr double kRelaxation = 1e-8;

  bench::FlatOcp& flat_;
  const bench::CompiledOcp& ocp_;
  const bench::SolutionFile* start_;
  bool undo_relaxation_ = false;
  bench::OcpEvaluationCounts counts_;
  double evaluation_seconds_ = 0.0;
  std::vector<Stage> stages_;
  std::vector<double> values_, dense_, vector_, multipliers_;
  std::vector<int> position_;
  int np_ = 0;
};

// The flag in FATROP's statistics. fatrop_ocp_c_solve itself returns 1 for
// every failure.
const char* Claim(int flag) {
  switch (flag) {
    case 0:
      return "converged";
    case 1:
      return "max_iterations";
    case 2:
      return "acceptable";
    case 3:
      return "infeasible";
    default:
      return "failed";
  }
}

// Returns false for an unknown name.
bool SetOption(FatropOcpCSolver* solver, const std::string& name,
               const std::string& value) {
  const char* key = name.c_str();
  switch (fatrop_ocp_c_option_type(key)) {
    case 0:
      fatrop_ocp_c_set_option_double(solver, key, std::atof(value.c_str()));
      return true;
    case 1:
      fatrop_ocp_c_set_option_int(solver, key, std::atoi(value.c_str()));
      return true;
    case 2:
      fatrop_ocp_c_set_option_bool(solver, key, value == "1");
      return true;
    case 3:
      fatrop_ocp_c_set_option_string(solver, key, value.c_str());
      return true;
    default:
      std::fprintf(stderr, "unknown FATROP option %s\n", key);
      return false;
  }
}

std::vector<double> ToVector(const blasfeo_dvec* v) {
  std::vector<double> out(v->m);
  blasfeo_unpack_dvec(v->m, const_cast<blasfeo_dvec*>(v), 0, out.data(), 1);
  return out;
}

struct BadOption {};

bench::SolutionFile Solve(const bench::SolverArgs& args, bench::FlatOcp& flat,
                          const bench::SolutionFile* start_point) {
  FatropOcp problem(&flat, start_point);
  FatropOcpCInterface callbacks = problem.Interface();
  // Includes setting up the solver, as for talweg and IPOPT.
  const auto start = std::chrono::steady_clock::now();
  FatropOcpCSolver* solver = fatrop_ocp_c_create(
      &callbacks,
      [](const char* text, int count) { std::fwrite(text, 1, count, stdout); },
      [] { std::fflush(stdout); });
  SetOption(solver, "print_level", "0");
  // FATROP has no time limit. The harness kills it instead.
  for (const auto& [name, value] : args.options) {
    if (name == "gauss_newton") {
      flat.set_gauss_newton(value == "1");
    } else if (name == "undo_bound_relaxation") {
      problem.set_undo_relaxation(value == "1");
    } else if (name.rfind("when_warm_", 0) == 0) {
      if (start_point != nullptr &&
          !SetOption(solver, name.substr(10), value)) {
        throw BadOption();
      }
    } else if (!bench::IsSequenceOption(name) &&
               !SetOption(solver, name, value)) {
      throw BadOption();
    }
  }

  bench::SolutionFile solution;
  fatrop_ocp_c_solve(solver);
  solution.solve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  const FatropOcpCStats* stats = fatrop_ocp_c_get_stats(solver);
  const int flag = stats->return_flag;
  solution.iterations = stats->iterations_count;
  solution.claimed_status = Claim(flag);
  solution.message = "FATROP flag " + std::to_string(flag);
  solution.evaluation_seconds = problem.evaluation_seconds();
  const bench::OcpEvaluationCounts& counts = problem.counts();
  solution.objective_evaluations = counts.objective;
  solution.gradient_evaluations = counts.gradient;
  solution.constraint_evaluations = counts.constraints;
  solution.jacobian_evaluations = counts.jacobian;
  solution.hessian_evaluations = counts.hessian;
  problem.Unpack(ToVector(fatrop_ocp_c_get_primal(solver)),
                 ToVector(fatrop_ocp_c_get_dual(solver)),
                 *fatrop_ocp_c_get_dims(solver), &solution);
  fatrop_ocp_c_destroy(solver);
  return solution;
}

int Run(const bench::SolverArgs& args) {
  if (bench::IsSequence(args)) {
    return bench::RunSequence(
        args, [&](bench::FlatOcp& problem, const bench::SolutionFile* start) {
          return Solve(args, problem, start);
        });
  }
  bench::FlatOcp flat(bench::CompiledOcp::LoadById(args.problem));
  bench::PerturbFlat(args, &flat);
  return bench::WriteSolutionFile(args.solution_path,
                                  Solve(args, flat, nullptr))
             ? 0
             : 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::printf("1.1.8\n");  // The library does not say.
    return 0;
  }
  bench::SolverArgs args;
  if (!bench::ParseSolverArgs(argc, argv, &args)) return 2;
  try {
    return Run(args);
  } catch (const BadOption&) {
    return 2;  // SetOption said why.
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
  }
}
