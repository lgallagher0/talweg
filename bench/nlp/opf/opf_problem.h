#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "bench/nlp/nlp_problem.h"
#include "bench/nlp/opf/matpower_case.h"

namespace bench {

// AC optimal power flow in polar coordinates, with the flows as variables: the
// model of the PGLib-OPF paper (arXiv 1908.02788), written as PowerModels'
// ACPPowerModel writes it. Powers are per unit of baseMVA, angles in radians,
// the objective in dollars per hour.
//
// Variables, in this order:
//   angle and magnitude of the voltage of each bus,
//   active and reactive power of each generator,
//   for each branch, the flows into it at both ends: p_f, q_f, p_t, q_t.
// Constraints:
//   balance of active, then of reactive power at each bus,
//   for each branch, the four flow equations, |S| <= rate at both ends, and the
//   limits on the difference in angle.
//
// - Like PowerModels, bounds each flow by the rate as well, and starts at a
//   voltage of 1 with everything else 0, moved to the nearest bound if that is
//   outside.
// - The reference angle is fixed by its bounds.
// - Isolated buses are left out, with whatever is connected to them, and so are
//   generators and branches that are switched off.
class OpfProblem final : public NlpProblem {
 public:
  // Opens case <name> of PGLib-OPF, such as opf_case118_ieee__api, from
  // ~/.cache/talweg/pglib-opf or $TALWEG_PGLIB. Returns null and sets `error`
  // on failure.
  static std::unique_ptr<OpfProblem> Open(const std::string& name,
                                          std::string* error);
  static std::unique_ptr<OpfProblem> Create(const std::string& name,
                                            const MatpowerCase& data,
                                            std::string* error);

 protected:
  double EvalObjective(const double* x) override;
  void EvalGradient(const double* x, double* gradient) override;
  void EvalConstraints(const double* x, double* values) override;
  void EvalJacobian(const double* x, double* values) override;
  void EvalHessian(const double* x, double objective_scale,
                   const double* lambda, double* values) override;

 private:
  static constexpr int kFlows = 4;           // p_f, q_f, p_t, q_t.
  static constexpr int kBranchRows = 7;      // Flows, two limits, angle.
  static constexpr int kBranchHessian = 10;  // Of two angles, two magnitudes.

  // Flow k is  a[k] * v^2 + v_f * v_t * (c[k] * cos(d) + s[k] * sin(d)),
  // where v is the voltage at the flow's own end and d = angle_f - angle_t.
  struct Branch {
    int from, to;
    std::array<double, kFlows> a, c, s;
    // Hessian entries, ordered as in EvalHessian.
    std::array<int, kBranchHessian> slots;
  };
  struct Generator {
    double c2, c1;     // For per-unit power.
    int hessian_slot;  // -1 if the cost is linear.
  };

  OpfProblem() = default;
  void BuildPatterns(const std::vector<int>& generator_bus);

  int angle(int bus) const { return bus; }
  int magnitude(int bus) const { return num_buses_ + bus; }
  int p_generator(int k) const { return 2 * num_buses_ + k; }
  int q_generator(int k) const { return p_generator(num_generators_) + k; }
  int flow(int branch, int k) const {
    return q_generator(num_generators_) + kFlows * branch + k;
  }
  int branch_row(int branch) const {
    return 2 * num_buses_ + kBranchRows * branch;
  }

  int num_buses_ = 0;
  int num_generators_ = 0;
  double fixed_cost_ = 0.0;
  std::vector<double> g_shunt_, b_shunt_;  // Per bus.
  std::vector<Generator> generators_;
  std::vector<Branch> branches_;
  std::vector<int> magnitude_slots_;  // Per bus, the Hessian's diagonal.
  std::vector<int> flow_slots_;       // Per flow, likewise.
};

}  // namespace bench
