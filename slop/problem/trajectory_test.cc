#include "slop/problem/trajectory.h"

#include <numeric>
#include <vector>

#include "gtest/gtest.h"

namespace slop {
namespace {

using Eigen::VectorXd;

// Stages of different sizes: states on a manifold with one more coordinate than
// steps, except for the first two, and a contact with rows in stage 2 only.
Trajectory Irregular() {
  OcpLayout layout{
      .num_initial_rows = 2,
      .num_parameters = 1,
      .stages = {{.num_states = 3, .num_controls = 1},
                 {.num_states = 3, .num_controls = 2},
                 {.num_states = 4, .num_controls = 1, .num_constraints = 2},
                 {.num_states = 4, .num_constraints = 1}}};
  // Entry 1 of the first state is free.
  Trajectory t(layout, {3, 3, 5, 5}, {0, 2});
  std::iota(t.x.begin(), t.x.end(), 1.0);
  const OcpOffsets offsets(layout);
  t.lambda = VectorXd::LinSpaced(offsets.num_rows, 100, 99 + offsets.num_rows);
  t.z = VectorXd::LinSpaced(offsets.num_steps, 200, 199 + offsets.num_steps);
  t.barrier = 0.5;
  t.penalties = VectorXd::Constant(3, 7.0);
  return t;
}

TEST(TrajectoryTest, ShiftMovesStagesOfDifferentSizes) {
  const Trajectory before = Irregular();
  Trajectory after = before;
  after.ShiftHorizon();
  ASSERT_EQ(after.num_stages(), 4);
  EXPECT_EQ(after.state(0), before.state(1));
  EXPECT_EQ(after.state(1), before.state(2));
  EXPECT_EQ(after.state(2), before.state(3));
  EXPECT_EQ(after.state(3), before.state(3));
  EXPECT_EQ(after.control(0), before.control(1));
  EXPECT_EQ(after.control(1), before.control(2));
  EXPECT_EQ(after.control(2), before.control(2));
  EXPECT_EQ(after.parameters(), before.parameters());

  // Rows 0 and 2 of dynamics that led to the new first state.
  ASSERT_EQ(after.initial_multipliers().size(), 2);
  // The initial rows now also do what the bounds of stage 1 did.
  const auto z = before.state_bound_multipliers(1);
  const auto dynamics = before.dynamics_multipliers(0);
  EXPECT_EQ(after.initial_multipliers()[0], z[0] - dynamics[0]);
  EXPECT_EQ(after.initial_multipliers()[1], z[2] - dynamics[2]);
  EXPECT_EQ(after.dynamics_multipliers(0), before.dynamics_multipliers(1));
  EXPECT_EQ(after.dynamics_multipliers(1), before.dynamics_multipliers(2));
  EXPECT_EQ(after.dynamics_multipliers(2), before.dynamics_multipliers(2));
  EXPECT_EQ(after.constraint_multipliers(0).size(), 0);
  EXPECT_EQ(after.constraint_multipliers(1), before.constraint_multipliers(2));
  EXPECT_EQ(after.constraint_multipliers(2), before.constraint_multipliers(2));
  EXPECT_EQ(after.constraint_multipliers(3), before.constraint_multipliers(3));
  EXPECT_EQ(after.state_bound_multipliers(0), Eigen::Vector3d(0, z[1], 0));
  EXPECT_EQ(after.state_bound_multipliers(1),
            before.state_bound_multipliers(2));
  for (Index k : {0, 1}) {
    EXPECT_EQ(after.control_bound_multipliers(k),
              before.control_bound_multipliers(k + 1));
  }
  EXPECT_EQ(after.z.tail(1), before.z.tail(1));
  EXPECT_EQ(after.barrier, 0.5);
}

TEST(TrajectoryTest, ShiftInPlaceDoesTheSame) {
  const StageSize size{
      .num_states = 2, .num_controls = 1, .num_constraints = 1};
  OcpLayout layout{.num_initial_rows = 2,
                   .stages = {size, size, size, {.num_states = 2}}};
  Trajectory t(layout, {2, 2, 2, 2}, {0, 1});
  std::iota(t.x.begin(), t.x.end(), 0.0);
  t.lambda = VectorXd::LinSpaced(11, 0, 10);
  t.z = VectorXd::LinSpaced(11, 0, 10);
  t.penalties = VectorXd::Constant(2, 3.0);
  const double* memory = t.x.data();
  t.ShiftHorizon();
  EXPECT_EQ(t.x.data(), memory);
  EXPECT_EQ(
      t.x.transpose(),
      (Eigen::RowVectorXd(11) << 3, 4, 5, 6, 7, 8, 9, 10, 8, 9, 10).finished());
  // Initial (2), then dynamics (2) and constraint (1) of each stage.
  EXPECT_EQ(t.lambda.transpose(), (Eigen::RowVectorXd(11) << 3 - 2, 4 - 3, 5, 6,
                                   7, 8, 9, 10, 8, 9, 10)
                                      .finished());
  EXPECT_EQ(t.penalties, VectorXd::Constant(2, 3.0));
}

TEST(TrajectoryTest, ShiftLeavesWhatCannotBeRepeated) {
  Trajectory t(OcpLayout{.stages = {{.num_states = 2}, {.num_states = 3}}},
               {2, 3}, {});
  std::iota(t.x.begin(), t.x.end(), 0.0);
  const VectorXd x = t.x;
  t.ShiftHorizon();
  EXPECT_EQ(t.x, x);
  Trajectory flat(x);
  flat.ShiftHorizon();
  EXPECT_EQ(flat.x, x);
}

TEST(TrajectoryTest, CopyToKeepsWhatFits) {
  const Trajectory from = Irregular();
  // The contact ends a stage earlier, and there is a control less.
  Trajectory to(OcpLayout{.num_initial_rows = 2,
                          .num_parameters = 1,
                          .stages = {{.num_states = 3, .num_controls = 1},
                                     {.num_states = 3, .num_controls = 1},
                                     {.num_states = 4, .num_controls = 1},
                                     {.num_states = 4, .num_constraints = 1}}},
                {3, 3, 5, 5}, {0, 2});
  to.x.setConstant(-1.0);
  from.CopyTo(&to);
  EXPECT_EQ(to.state(2), from.state(2));
  EXPECT_EQ(to.control(1)[0], -1.0);
  EXPECT_EQ(to.control_bound_multipliers(1)[0], 0.0);
  EXPECT_EQ(to.initial_multipliers(), from.initial_multipliers());
  EXPECT_EQ(to.dynamics_multipliers(2), from.dynamics_multipliers(2));
  EXPECT_EQ(to.constraint_multipliers(3), from.constraint_multipliers(3));
  EXPECT_EQ(to.parameters(), from.parameters());
  EXPECT_EQ(to.z.tail(1), from.z.tail(1));
}

}  // namespace
}  // namespace slop
