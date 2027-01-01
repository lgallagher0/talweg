#include "problem.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>
#include <utility>
#include <vector>

#include "robot_point.h"
#include "terms.h"

namespace g1 {
namespace {

class Builder {
 public:
  Builder(std::shared_ptr<const Robot> robot,
          std::shared_ptr<const Reference> reference)
      : robot_(std::move(robot)), reference_(std::move(reference)) {}

  // While `feet` are on the ground, or none.
  void AddMotion(const Feet& feet, const slop::Grid& grid,
                 slop::OcpProblem* problem) const {
    slop::Phase phase(States(), kJoints);
    // Pinocchio runs once at each point of each step. All terms that are given
    // `robot` read what it found there.
    const auto robot =
        phase.Share(RobotPoint(robot_, feet, RobotPoint::kMotion));
    phase.SetRate(std::make_shared<Rate>(robot));

    phase.AddResidual("tracking", std::make_shared<Tracking>(reference_));

    const Eigen::VectorXd& limit = robot_->torque_limit;
    phase.SetControlBounds({.lower = -limit, .upper = limit});
    AddPoseLimits(robot, feet, &phase);
    if (!feet.empty()) {
      // Checked at the start of each step. At the end of an interval the next
      // torques are checked, not the ones that led there. For that the plan
      // keeps a tenth of the weight in reserve, and its friction is 0.6 for a
      // ground that has 0.7. This is enough for the default grid. Simulate the
      // plan again for any other.
      phase.AddConstraint("grip",
                          std::make_shared<Grip>(robot, feet, robot_->weight),
                          {.lower = 0.1});
    }
    phase.AddStages(grid, problem);
  }

  // `landing` are those of `feet` that were in the air before.
  void AddImpact(const Feet& feet, const Feet& landing,
                 slop::OcpProblem* problem) const {
    slop::StageBuilder stage(States(), /*num_controls=*/0);
    const auto robot =
        stage.Share(RobotPoint(robot_, feet, RobotPoint::kImpact));
    stage.SetDynamics(std::make_shared<Impact>(robot));
    stage.SetStateBounds(robot_->state_bounds);
    // The impulse of the weight in 0.1 s.
    stage.AddConstraint(
        "grip", std::make_shared<Grip>(robot, feet, 0.1 * robot_->weight),
        {.lower = 0.0});
    // Three corners make a sole flat. It lands 1 mm above the ground, so that
    // it can leave without touching the limit for feet in the air.
    stage.AddConstraint(
        "landing",
        std::make_shared<Heights>(robot, robot_->Corners(landing, 3)),
        slop::Equal(1e-3));
    problem->AddStage(stage.Build());
  }

  // A phase checks nothing at its end, so the last state has its own stage.
  void AddEnd(slop::OcpProblem* problem) const {
    slop::StageBuilder stage(States(), /*num_controls=*/0);
    AddPoseLimits(stage.Share(RobotPoint(robot_, {}, RobotPoint::kMotion)), {},
                  &stage);
    problem->AddStage(stage.Build());
  }

 private:
  template <typename Stage>
  void AddPoseLimits(slop::Shared<RobotPoint> robot, const Feet& planted,
                     Stage* stage) const {
    stage->SetStateBounds(robot_->state_bounds);
    stage->AddConstraint("clearance",
                         std::make_shared<Clearance>(robot, *robot_),
                         {.lower = 0.0});
    Feet swinging;
    for (Side side : {kLeft, kRight}) {
      if (std::ranges::count(planted, side) == 0) swinging.push_back(side);
    }
    if (swinging.empty()) return;
    stage->AddConstraint(
        "ground",
        std::make_shared<Heights>(robot, robot_->Corners(swinging, 4)),
        {.lower = 0.0});
  }

  std::shared_ptr<const Robot> robot_;
  std::shared_ptr<const Reference> reference_;
};

}  // namespace

Program MakeProgram(std::shared_ptr<const Robot> robot,
                    std::shared_ptr<const Reference> reference, double longest,
                    int steps) {
  const std::vector<Contact>& contacts = reference->contacts();
  slop::OcpProblem problem(reference->At(contacts[0].start));
  // All of the first state is chosen but the time, its last entry.
  std::vector<Index> free(kTangent - 1);
  std::iota(free.begin(), free.end(), 0);
  problem.FreeInitialState(free);

  const Builder builder(robot, reference);
  std::vector<double> times;  // Of each stage.
  Feet before = contacts[0].feet;
  for (const auto& [feet, start, end] : contacts) {
    Feet landing;
    std::ranges::set_difference(feet, before, std::back_inserter(landing));
    if (!landing.empty()) {
      builder.AddImpact(feet, landing, &problem);
      times.push_back(start);
    }
    // The solver chooses one state and one set of torques for each interval.
    // The terms of the phase count at each of its steps, which adds evaluations
    // but no variables.
    const double duration = end - start;
    const int intervals = std::ceil(duration / longest - 1e-6);
    builder.AddMotion(
        feet, {.intervals = intervals, .duration = duration, .steps = steps},
        &problem);
    for (int i = 0; i < intervals; ++i) {
      times.push_back(start + duration * i / intervals);
    }
    before = feet;
  }
  builder.AddEnd(&problem);
  times.push_back(contacts.back().end);

  slop::Trajectory guess = problem.MakeTrajectory();
  for (size_t k = 0; k < times.size(); ++k) {
    guess.state(k) = reference->At(times[k]);
  }
  return {std::move(problem), std::move(guess)};
}

}  // namespace g1
