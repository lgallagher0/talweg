// The nonlinear rollout.

#include "slop/algorithms/ddp/ddp.h"

#include <algorithm>

#include "slop/problem/manifold.h"
#include "slop/solver/newton.h"

namespace slop {
namespace {

class Rollout final : public StepApplier {
 public:
  explicit Rollout(const NonlinearRollout& options) : options_(options) {}

  // Simulates the controls of the guess, so that iterations start without gaps.
  // If the simulation diverges, the guess stays as it is, and its gaps close
  // step by step.
  void PreparePoint(Evaluator& evaluator, Iterate* iterate) override {
    if (options_.close_gaps_gradually) return;
    const ProblemInfo& info = evaluator.info();
    const OcpProblem& problem = *evaluator.ocp_problem();
    guess_ = iterate->x;
    Eigen::VectorXd& x = iterate->x;

    const Manifold& manifold = *problem.stage(0).structure().state;
    auto first = x.segment(info.stage_points[0].x, info.stage_points[0].nx);
    offset_.resize(manifold.tangent_size());
    manifold.Difference(problem.initial_state(), first, offset_);
    for (const Index i : problem.initial_fixed()) offset_[i] = 0.0;
    manifold.Integrate(problem.initial_state(), offset_, first);

    for (Index k = 0; k + 1 < problem.num_stages(); ++k) {
      const StagePoints& next = info.stage_points[k + 1];
      if (!evaluator.PredictNextState(k, x, x.segment(next.x, next.nx))) {
        x = guess_;
        return;
      }
      RestoreFixed(info, guess_, k + 1, &x);
    }
  }

  bool Apply(const Point& current, const Step& step, double primal, double dual,
             Evaluator& evaluator, Iterate* trial) override {
    const ProblemInfo& info = evaluator.info();
    const OcpProblem& problem = *evaluator.ocp_problem();
    const Iterate& at = current.iterate;
    const FeedbackGains* gains = step.box_gains ? step.box_gains
                                 : step.kkt_solver == nullptr
                                     ? nullptr
                                     : step.kkt_solver->gains();
    if (gains == nullptr) return false;
    Reserve(problem);
    MoveAllButX(at, step, primal, dual, trial);

    const OcpOffsets& offsets = *info.ocp;
    const Index np = offsets.num_parameters;
    const auto dp = step.dx.tail(np);
    trial->x.tail(np) = at.x.tail(np) + primal * dp;

    const StagePoints& first = info.stage_points[0];
    const StageOffsets& first_step = offsets.stages[0];
    problem.stage(0).structure().state->Integrate(
        at.x.segment(first.x, first.nx),
        scratch_.head(first_step.nx) =
            primal * step.dx.segment(first_step.x, first_step.nx),
        trial->x.segment(first.x, first.nx));

    for (Index k = 0; k < problem.num_stages(); ++k) {
      const StagePoints& point = info.stage_points[k];
      const StageOffsets& s = offsets.stages[k];
      const Manifold& manifold = *problem.stage(k).structure().state;
      if (s.nu > 0) {
        // du = alpha * (step - K dx) + K * (new state (-) old state). The
        // parameters' part, alpha * Kp dp, is already inside of the step.
        auto e = scratch_.head(s.nx);
        manifold.Difference(at.x.segment(point.x, point.nx),
                            trial->x.segment(point.x, point.nx), e);
        e -= primal * step.dx.segment(s.x, s.nx);
        auto u = trial->x.segment(point.u, point.nu);
        u = at.x.segment(point.u, point.nu) +
            primal * step.dx.segment(s.x + s.nx, s.nu);
        u.noalias() += gains->state[k] * e;
        for (Index i = 0; i < s.nu; ++i) {
          if (options_.box_controls) {
            u[i] = std::clamp(u[i], info.lower[s.u + i], info.upper[s.u + i]);
          }
          if (info.fixed[s.x + s.nx + i]) u[i] = at.x[point.u + i];
        }
      }
      if (k + 1 == problem.num_stages()) break;

      const StagePoints& next = info.stage_points[k + 1];
      auto next_state = trial->x.segment(next.x, next.nx);
      if (!evaluator.PredictNextState(k, trial->x, next_state)) return false;
      // Keep the share 1 - alpha of the gap, which is the difference from the
      // next state to its prediction.
      const double share = 1.0 - primal;
      auto gap = scratch_.head(s.num_dynamics);
      gap = -share * current.values.rows.segment(s.dynamics, s.num_dynamics)
                         .cwiseQuotient(info.row_scale.segment(s.dynamics,
                                                               s.num_dynamics));
      if (share != 0.0 && (gap.array() != 0.0).any()) {
        problem.stage(k + 1).structure().state->Integrate(next_state, gap,
                                                          next_state);
      }
      RestoreFixed(info, at.x, k + 1, &trial->x);
    }
    return true;
  }

 private:
  void Reserve(const OcpProblem& problem) {
    if (scratch_.size() > 0) return;
    Index size = 1;
    for (Index k = 0; k < problem.num_stages(); ++k) {
      size = std::max(size, problem.stage(k).structure().state->tangent_size());
    }
    scratch_.setZero(size);
  }

  // A state fixed by its bounds stays put. That leaves a gap, which the next
  // step closes with the controls before it.
  static void RestoreFixed(const ProblemInfo& info, const Eigen::VectorXd& from,
                           Index k, Eigen::VectorXd* x) {
    const StageOffsets& s = info.ocp->stages[k];
    for (Index j = s.x; j < s.x + s.nx; ++j) {
      if (info.fixed[j]) {
        (*x)[info.point_of_step[j]] = from[info.point_of_step[j]];
      }
    }
  }

  NonlinearRollout options_;
  Eigen::VectorXd scratch_;
  Eigen::VectorXd guess_;   // Of PreparePoint.
  Eigen::VectorXd offset_;  // Of PreparePoint.
};

}  // namespace

std::unique_ptr<StepApplier> MakeRollout(const NonlinearRollout& options) {
  return std::make_unique<Rollout>(options);
}

}  // namespace slop
