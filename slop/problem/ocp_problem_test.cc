#include "slop/problem/ocp_problem.h"

#include <memory>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace slop {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;

class TestStage final : public Stage {
 public:
  TestStage(Index nx, Index next, Index nu) {
    structure_.state = Euclidean(nx);
    if (next > 0) structure_.next_state = Euclidean(next);
    structure_.num_controls = nu;
    structure_.num_parameters = 1;
    structure_.constraints.push_back({.name = "c",
                                      .lower = Eigen::VectorXd::Zero(2),
                                      .upper = Eigen::VectorXd::Ones(2),
                                      .soft = {}});
  }
  const StageStructure& structure() const override { return structure_; }
  std::unique_ptr<Stage> Clone() const override {
    return std::make_unique<TestStage>(*this);
  }
  StageStructure structure_;
};

OcpProblem Make() {
  OcpProblem problem(Eigen::Vector2d(3.0, 4.0));
  problem.AddStages(TestStage(2, 2, 1), 3);
  problem.AddStages(TestStage(2, 0, 0), 1);
  return problem;
}

TEST(OcpProblemTest, Layout) {
  OcpProblem problem = Make();
  ASSERT_TRUE(problem.Validate().ok()) << problem.Validate();
  EXPECT_NE(&problem.stage(0), &problem.stage(1));
  EXPECT_THAT(problem.initial_fixed(), ElementsAre(0, 1));
  const OcpLayout layout = problem.layout();
  EXPECT_EQ(layout.num_initial_rows, 2);
  EXPECT_EQ(layout.num_parameters, 1);
  EXPECT_EQ(layout.stages.size(), 4);
  EXPECT_EQ(layout.stages[3].num_constraints, 2);

  problem.FreeInitialState({1});
  EXPECT_THAT(problem.initial_fixed(), ElementsAre(0));
  problem.FreeInitialState();
  EXPECT_EQ(problem.layout().num_initial_rows, 0);
}

TEST(OcpProblemTest, FreeingBeforeAddingStages) {
  OcpProblem problem(Eigen::Vector2d(3.0, 4.0));
  problem.FreeInitialState({0});
  problem.AddStages(TestStage(2, 0, 0), 1);
  EXPECT_THAT(problem.initial_fixed(), ElementsAre(1));
}

TEST(OcpProblemTest, ShiftDistinguishesFreeStartFromNamedCoordinates) {
  for (bool all_free : {false, true}) {
    OcpProblem problem(Eigen::Vector2d::Zero());
    if (all_free) {
      problem.FreeInitialState();
    } else {
      problem.FreeInitialState({0, 1});
    }
    problem.AddStages(TestStage(2, 3, 1), 1);
    problem.AddStages(TestStage(3, 3, 1), 2);
    problem.AddStages(TestStage(3, 0, 0), 1);
    Trajectory guess = problem.MakeTrajectory();
    guess.lambda = Eigen::VectorXd::Ones(OcpOffsets(problem.layout()).num_rows);
    guess.ShiftHorizon();
    ASSERT_TRUE(problem.ShiftHorizon(nullptr, nullptr, &guess).ok());
    EXPECT_EQ(guess.initial_multipliers().size(), all_free ? 0 : 1);
    EXPECT_EQ(guess.lambda.size(), OcpOffsets(problem.layout()).num_rows);
  }
}

TEST(OcpProblemTest, MakeTrajectory) {
  Trajectory guess = Make().MakeTrajectory();
  EXPECT_EQ(guess.x.size(), 3 * 3 + 2 + 1);
  EXPECT_EQ(guess.num_stages(), 4);
  EXPECT_EQ(guess.state(3)[1], 4.0);
  guess.control(1)[0] = 9.0;
  EXPECT_EQ(guess.x[5], 9.0);
  guess.parameters()[0] = 2.0;
  EXPECT_EQ(guess.x[11], 2.0);
}

TEST(OcpProblemTest, ValidateExplainsMistakes) {
  OcpProblem problem = Make();
  problem.AddStages(TestStage(2, 0, 0), 1);
  EXPECT_THAT(problem.Validate().message(), HasSubstr("Stage 3 needs"));

  OcpProblem wrong_size(Eigen::Vector2d(0.0, 0.0));
  wrong_size.AddStages(TestStage(2, 3, 1), 1);
  wrong_size.AddStages(TestStage(2, 0, 0), 1);
  EXPECT_THAT(wrong_size.Validate().message(), HasSubstr("size 3"));

  OcpProblem not_a_rotation(Eigen::Vector4d(0.0, 0.0, 0.0, 2.0));
  TestStage rotation(4, 0, 0);
  rotation.structure_.state = UnitQuaternion();
  not_a_rotation.AddStages(rotation, 1);
  EXPECT_THAT(not_a_rotation.Validate().message(), HasSubstr("length 1"));

  problem = Make();
  problem.FreeInitialState({2});
  EXPECT_THAT(problem.Validate().message(), HasSubstr("coordinate 2"));

  problem = Make();
  problem.SetParameterBounds({.lower = Eigen::VectorXd(Eigen::Vector2d(1, 2))});
  EXPECT_FALSE(problem.Validate().ok());

  TestStage half(2, 0, 0);
  half.structure_.constraints = {{.name = "row",
                                  .lower = Eigen::VectorXd::Zero(1),
                                  .upper = Eigen::VectorXd::Zero(1),
                                  .soft = {},
                                  .hessian = DerivativeSource::kAnalytic}};
  OcpProblem no_source(Eigen::Vector2d(0.0, 0.0));
  no_source.AddStages(half, 1);
  EXPECT_THAT(no_source.Validate().message(), HasSubstr("constraint_hessian"));
}

}  // namespace
}  // namespace slop
