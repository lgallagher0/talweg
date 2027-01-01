#include "slop/ceres/ceres.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Geometry"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "ceres/autodiff_cost_function.h"
#include "ceres/autodiff_manifold.h"
#include "ceres/evaluation_callback.h"
#include "ceres/product_manifold.h"
#include "ceres/rotation.h"
#include "ceres/solver.h"
#include "ceres/sphere_manifold.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "slop/ceres/synthetic_test_util.h"
#include "slop/core/random_test_util.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/check_derivatives.h"
#include "slop/solver/presets.h"
#include "slop/solver/solver.h"

namespace slop {
namespace {

using ::testing::HasSubstr;

// Turns `from` into `to`. Quaternions are (w, x, y, z).
struct Align {
  Eigen::Vector3d from, to;
  template <typename T>
  bool operator()(const T* q, const T* shift, T* residual) const {
    const T p[3] = {T(from[0]), T(from[1]), T(from[2])};
    ceres::QuaternionRotatePoint(q, p, residual);
    for (int i = 0; i < 3; ++i) residual[i] += shift[i] - to[i];
    return true;
  }
};

// The same with (x, y, z, w).
struct AlignEigen {
  Align align;
  template <typename T>
  bool operator()(const T* q, const T* shift, T* residual) const {
    const T reordered[4] = {q[3], q[0], q[1], q[2]};
    return align(reordered, shift, residual);
  }
};

std::vector<Align> Alignments() {
  const Eigen::Quaterniond turn(
      Eigen::AngleAxisd(2.0, Eigen::Vector3d(1.0, 2.0, -1.0).normalized()));
  std::vector<Align> result;
  for (int k = 0; k < 5; ++k) {
    const Eigen::Vector3d from(std::sin(k), std::cos(3.0 * k), 0.4 * k - 1.0);
    // A little inconsistent, so that the cost is not zero.
    const Eigen::Vector3d noise(0.02 * std::sin(7.0 * k), 0.01 * k, 0.0);
    result.push_back({from, turn * from + Eigen::Vector3d(1, 2, 3) + noise});
  }
  return result;
}

SolveResult MustSolve(const NlpBuilder& builder, const Eigen::VectorXd& x,
                      const SolverConfig& config) {
  auto solver = Solver::Create(builder.Build(), config);
  EXPECT_TRUE(solver.ok()) << solver.status();
  return solver.ok() ? solver->Solve(x) : SolveResult{};
}

void ExpectCorrect(const NlpBuilder& builder, const Eigen::VectorXd& x) {
  const auto errors = CheckDerivatives(*builder.Build(), x);
  ASSERT_TRUE(errors.ok()) << errors.status();
  EXPECT_TRUE(errors->empty()) << ToString(*errors);
}

TEST(FromCeresTest, QuaternionOrders) {
  Eigen::VectorXd scalar_first(7), scalar_last(7);
  scalar_first << 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
  scalar_last << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0;
  const auto solve = [](std::shared_ptr<const Manifold> manifold, bool last,
                        const Eigen::VectorXd& start) {
    NlpBuilder builder;
    const BlockId q = builder.AddVariables(std::move(manifold));
    const BlockId shift = builder.AddVariables(3);
    for (const Align& a : Alignments()) {
      ceres::CostFunction* cost;
      if (last) {
        cost = new ceres::AutoDiffCostFunction<AlignEigen, 3, 4, 3>(
            new AlignEigen{a});
      } else {
        cost = new ceres::AutoDiffCostFunction<Align, 3, 4, 3>(new Align(a));
      }
      builder.AddResidual("align", FromCeres(cost), {}, {q, shift});
    }
    Eigen::VectorXd x = start;
    x.head(4) += Eigen::Vector4d(0.1, -0.2, 0.3, 0.1);
    x.head(4).normalize();
    ExpectCorrect(builder, x);
    return MustSolve(builder, start, presets::LevenbergMarquardt());
  };
  const SolveResult first =
      solve(FromCeres(new ceres::QuaternionManifold), false, scalar_first);
  const SolveResult last =
      solve(FromCeres(new ceres::EigenQuaternionManifold), true, scalar_last);
  // Our own manifold has other steps, but the same points.
  const SolveResult own = solve(UnitQuaternion(), true, scalar_last);
  for (const SolveResult* r : {&first, &last, &own}) {
    EXPECT_EQ(r->status, SolveStatus::kConverged);
    EXPECT_NEAR(r->objective, first.objective, 1e-12);
  }
  EXPECT_GT(first.objective, 1e-5);
  const Eigen::Vector4d a = first.solution.x.head(4);
  const Eigen::Vector4d reordered(a[1], a[2], a[3], a[0]);
  EXPECT_NEAR(std::abs(reordered.dot(last.solution.x.head(4))), 1.0, 1e-9);
  EXPECT_NEAR(std::abs(reordered.dot(own.solution.x.head(4))), 1.0, 1e-9);
}

TEST(FromCeresTest, Manifolds) {
  const auto check = [](std::shared_ptr<const Manifold> m, Eigen::VectorXd x) {
    const Index n = m->tangent_size();
    const Eigen::VectorXd dx = Eigen::VectorXd::LinSpaced(n, -0.2, 0.3);
    Eigen::VectorXd y = x;
    m->Integrate(y, dx, y);  // In place.
    Eigen::VectorXd back(n);
    m->Difference(x, y, back);
    EXPECT_LT((back - dx).norm(), 1e-12);
    // Against the slow defaults of the base class.
    Eigen::MatrixXd fast(m->point_size(), n), slow = fast;
    m->IntegrateJacobian(x, fast);
    m->Manifold::IntegrateJacobian(x, slow);
    EXPECT_LT((fast - slow).norm(), 1e-8);
    Eigen::MatrixXd inverse(n, m->point_size());
    m->DifferenceJacobian(x, inverse);
    EXPECT_LT((inverse * fast - Eigen::MatrixXd::Identity(n, n)).norm(), 1e-10);
    Eigen::MatrixXd from(n, n), to(n, n);
    m->DifferenceJacobians(x, x, from, to);
    EXPECT_LT((to - Eigen::MatrixXd::Identity(n, n)).norm(), 1e-8);
    EXPECT_LT((from + Eigen::MatrixXd::Identity(n, n)).norm(), 1e-8);
  };
  const Eigen::VectorXd q = Eigen::Vector4d(0.5, -0.1, 0.7, 0.2).normalized();
  Eigen::VectorXd pose(7);
  pose << 1.0, 2.0, 3.0, q;
  check(FromCeres(new ceres::QuaternionManifold), q);
  check(FromCeres(new ceres::EigenQuaternionManifold), q);
  check(FromCeres(new ceres::SphereManifold<4>), q);
  using Pose = ceres::ProductManifold<ceres::EuclideanManifold<3>,
                                      ceres::EigenQuaternionManifold>;
  const auto product = FromCeres(new Pose);
  check(product, pose);
  EXPECT_FALSE(product->is_euclidean());
  EXPECT_EQ(product->FlatCoordinate(2), 2);
  EXPECT_EQ(product->FlatCoordinate(3), std::nullopt);
  EXPECT_TRUE(FromCeres(new ceres::EuclideanManifold<3>)->is_euclidean());
  const auto subset = FromCeres(new ceres::SubsetManifold(4, {1}));
  check(subset, q);
  EXPECT_FALSE(subset->is_euclidean());
  EXPECT_EQ(subset->FlatCoordinate(0), 0);
  EXPECT_EQ(subset->FlatCoordinate(1), std::nullopt);
  EXPECT_EQ(subset->FlatCoordinate(3), 2);
  EXPECT_EQ(FromCeres(new ceres::SubsetManifold(1, {0}))->tangent_size(), 0);
}

TEST(FromCeresTest, Losses) {
  for (const double s : {0.0, 0.5, 4.0, 30.0}) {
    for (const auto& [ours, theirs] :
         std::vector<std::pair<Loss, ceres::LossFunction*>>{
             {LeastSquares{}, nullptr},
             {LeastSquares{}, new ceres::TrivialLoss},
             {Huber{.delta = 1.5}, new ceres::HuberLoss(1.5)},
             {Cauchy{.delta = 1.5}, new ceres::CauchyLoss(1.5)},
             {Tukey{.delta = 1.5}, new ceres::TukeyLoss(1.5)}}) {
      const LossValue a = EvaluateLoss(ours, s);
      const LossValue b = EvaluateLoss(FromCeres(theirs), s);
      EXPECT_NEAR(a.value, b.value, 1e-14) << s;
      EXPECT_NEAR(a.first, b.first, 1e-14) << s;
      EXPECT_NEAR(a.second, b.second, 1e-14) << s;
    }
  }
}

// Counts how often it is deleted.
class Counted final : public ceres::SizedCostFunction<1, 2> {
 public:
  explicit Counted(int* deleted) : deleted_(deleted) {}
  ~Counted() override { ++*deleted_; }
  bool Evaluate(double const* const* x, double* residuals,
                double** jacobians) const override {
    residuals[0] = x[0][0] * x[0][1] - 1.0;
    if (jacobians != nullptr && jacobians[0] != nullptr) {
      jacobians[0][0] = x[0][1];
      jacobians[0][1] = x[0][0];
    }
    return x[0][0] > 0.5;  // Undefined elsewhere.
  }

 private:
  int* deleted_;
};

// The pose of a robot in the plane, (x, y, angle), moved in its own frame.
// Each step alone looks like that of a plain number.
struct TurnThenDrive {
  template <typename T>
  bool Plus(const T* x, const T* dx, T* result) const {
    const T c = cos(dx[2]), s = sin(dx[2]);
    result[0] = x[0] + c * dx[0] - s * dx[1];
    result[1] = x[1] + s * dx[0] + c * dx[1];
    result[2] = x[2] + dx[2];
    return true;
  }
  template <typename T>
  bool Minus(const T* y, const T* x, T* dx) const {
    dx[2] = y[2] - x[2];
    const T c = cos(dx[2]), s = sin(dx[2]);
    dx[0] = c * (y[0] - x[0]) + s * (y[1] - x[1]);
    dx[1] = -s * (y[0] - x[0]) + c * (y[1] - x[1]);
    return true;
  }
};

// As in the pose graph example of Ceres: an angle in [-pi, pi).
struct Angle {
  template <typename T>
  static T Wrap(const T& angle) {
    const double turn = 2.0 * 3.14159265358979323846;
    return angle - turn * floor((angle + 0.5 * turn) / turn);
  }
  template <typename T>
  bool Plus(const T* x, const T* dx, T* result) const {
    result[0] = Wrap(x[0] + dx[0]);
    return true;
  }
  template <typename T>
  bool Minus(const T* y, const T* x, T* dx) const {
    dx[0] = Wrap(y[0] - x[0]);
    return true;
  }
};

TEST(FromCeresTest, ManifoldsThatOnlyLookFlat) {
  const auto drive =
      FromCeres(new ceres::AutoDiffManifold<TurnThenDrive, 3, 3>);
  EXPECT_FALSE(drive->is_euclidean());
  EXPECT_FALSE(drive->FlatCoordinate(0).has_value());
  EXPECT_EQ(drive->FlatCoordinate(2), 2);
  Eigen::VectorXd result(3);
  drive->Integrate(Eigen::Vector3d(1.0, 2.0, 0.3), Eigen::Vector3d(1, 0, 0.5),
                   result);
  EXPECT_NEAR(result[0], 1.0 + std::cos(0.5), 1e-15);

  const auto angle = FromCeres(new ceres::AutoDiffManifold<Angle, 1, 1>);
  EXPECT_FALSE(angle->is_euclidean());
  Eigen::VectorXd wrapped(1);
  angle->Integrate(Eigen::VectorXd::Constant(1, 3.0),
                   Eigen::VectorXd::Constant(1, 1.0), wrapped);
  EXPECT_LT(wrapped[0], 0.0);

  EXPECT_TRUE(FromCeres(new ceres::EuclideanManifold<4>)->is_euclidean());
}

TEST(FromCeresTest, OwnershipFollowsTheArgument) {
  int deleted = 0;
  {
    const auto owned = FromCeres(new Counted(&deleted));
  }
  EXPECT_EQ(deleted, 1);
  Counted borrowed(&deleted);
  {
    const auto t = FromCeres(&borrowed, ceres::DO_NOT_TAKE_OWNERSHIP);
  }
  EXPECT_EQ(deleted, 1);
  auto shared = std::make_shared<Counted>(&deleted);
  {
    const auto t = FromCeres(std::move(shared));
  }
  EXPECT_EQ(deleted, 2);
}

// Undefined where it has no logarithm.
struct Logarithm {
  template <typename T>
  bool operator()(const T* x, T* residual) const {
    if (x[0] <= 0.0) return false;
    residual[0] = log(x[0]);
    return true;
  }
};

TEST(FromCeresTest, FailedEvaluationsShortenTheStep) {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(1);
  builder.AddResidual(
      "r",
      FromCeres(
          new ceres::AutoDiffCostFunction<Logarithm, 1, 1>(new Logarithm)),
      {}, {x});
  // The first Gauss-Newton step goes to 5 - 5 log(5) < 0.
  const SolveResult result = MustSolve(builder, Eigen::VectorXd::Constant(1, 5),
                                       presets::LevenbergMarquardt());
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_NEAR(result.solution.x[0], 1.0, 1e-5);
  EXPECT_GT(result.stats.rejected_steps, 0);
}

TEST(FromCeresTest, ExplainsWrongSizes) {
  int deleted = 0;
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(3);
  builder.AddResidual("r", FromCeres(new Counted(&deleted)), {}, {x});
  EXPECT_THAT(std::string(builder.Build()->Validate().message()),
              HasSubstr("sizes 3"));
}

// ---- Whole problems ----

double CeresCost(SyntheticProblem& s, bool eliminate) {
  ceres::Solver::Options options;
  options.max_num_iterations = 200;
  options.function_tolerance = 1e-14;
  options.gradient_tolerance = 1e-12;
  options.parameter_tolerance = 1e-12;
  options.linear_solver_type =
      eliminate ? ceres::SPARSE_SCHUR : ceres::SPARSE_NORMAL_CHOLESKY;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  s.Restore();
  ceres::Solve(options, s.problem.get(), &summary);
  s.Restore();
  return summary.final_cost;
}

// With outliers, valleys can be so flat that neither solver gets to the end of
// them in 200 steps. Then the cost must not be higher than that of Ceres.
void CompareWithCeres(SyntheticProblem s, bool eliminate,
                      bool outliers = false) {
  SCOPED_TRACE(s.name);
  const double want = CeresCost(s, eliminate);
  ASSERT_GT(want, 1.0);  // Measurements disagree.
  NlpBuilder builder;
  const auto import = CeresImport::Add(*s.problem, &builder);
  ASSERT_TRUE(import.ok()) << import.status();
  const SolveResult result =
      MustSolve(builder, import->Load(), presets::LevenbergMarquardt());
  const double ratio = result.objective / want;
  EXPECT_NEAR(outliers ? std::max(ratio, 1.0) : ratio, 1.0, 1e-6)
      << ToString(result.status) << " after " << result.stats.iterations
      << " iterations at " << result.objective << ", not " << want;
  // Storing the solution gives Ceres the same cost.
  import->Store(result.solution.x);
  double cost = 0.0;
  s.problem->Evaluate({}, &cost, nullptr, nullptr, nullptr);
  EXPECT_NEAR(cost / result.objective, 1.0, 1e-12);
}

TEST(CeresImportTest, ReachesTheCostOfCeres) {
  CompareWithCeres(MakeBundle({.num_cameras = 8, .num_points = 150}), true);
  CompareWithCeres(
      MakeBundle({.num_cameras = 8, .num_points = 150, .street = false}), true);
  CompareWithCeres(MakePoseGraph({.num_poses = 100}), false);
  CompareWithCeres(MakePoseGraph({.num_poses = 100, .three_d = true}), false);
}

// Roundoff keeps the gradient of a long street above its tolerance. The solver
// must notice, not go on until it runs out of iterations.
TEST(CeresImportTest, StopsWhenOnlyRoundoffIsLeft) {
  const SyntheticProblem s =
      MakeBundle({.num_cameras = 100, .num_points = 4000});
  NlpBuilder builder;
  const auto import = CeresImport::Add(*s.problem, &builder);
  ASSERT_TRUE(import.ok()) << import.status();
  const SolveResult result =
      MustSolve(builder, import->Load(), presets::LevenbergMarquardt());
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  EXPECT_LE(result.stats.iterations + result.stats.rejected_steps, 25);
  EXPECT_LT(result.residuals.dual, 1e-4);
}

// Cameras in a circle, since a street this short has points that only three
// cameras see. With an outlier among those, there can be several minima.
TEST(CeresImportTest, ReachesTheCostOfCeresWithOutliers) {
  CompareWithCeres(MakeBundle({.num_cameras = 8,
                               .num_points = 150,
                               .street = false,
                               .outlier_share = 0.05,
                               .loss = RobustLoss::kHuber}),
                   true, /*outliers=*/true);
  CompareWithCeres(
      MakePoseGraph(
          {.num_poses = 100, .outlier_share = 0.1, .loss = RobustLoss::kHuber}),
      false, /*outliers=*/true);
}

// The cost at every point of a solve.
class CostRecorder : public Observer {
 public:
  Action OnIteration(const IterationView& view) override {
    costs.push_back(view.objective);
    return Action::kContinue;
  }
  std::vector<double> costs;
};

// Rows of every kind through the Schur complement: exact and penalized, on
// cameras, on points, and on pairs of points. Two linear solvers must agree on
// the first steps and on the answer. How many steps the end takes depends on
// roundoff here, since the scene can move freely. The cameras stand in a
// circle: on a street, some random scenes hold together so loosely that the
// solver needs hundreds of steps.
TEST(CeresImportTest, ConstraintsThroughTheSchurComplement) {
  const SyntheticProblem s =
      MakeBundle({.num_cameras = 8, .num_points = 150, .street = false});
  NlpBuilder builder;
  const auto import = CeresImport::Add(*s.problem, &builder);
  ASSERT_TRUE(import.ok()) << import.status();
  const double free_cost =
      MustSolve(builder, import->Load(), presets::LevenbergMarquardt())
          .objective;
  AddBundleConstraints(s, *import, ConstraintKind::kTrue, 12, 40, &builder);
  for (const bool exact : {false, true}) {
    SCOPED_TRACE(exact ? "exact equalities" : "augmented Lagrangian");
    SolverConfig config = presets::LevenbergMarquardt();
    if (exact) config.equalities = Exact{};
    config.subproblem = Ldl{.backend = LdlBackend::kMumps};
    const auto solve = [&](std::vector<double>* costs) {
      auto solver = Solver::Create(builder.Build(), config);
      EXPECT_TRUE(solver.ok()) << solver.status();
      if (!solver.ok()) return SolveResult{};
      const auto recorder = std::make_shared<CostRecorder>();
      solver->AddObserver(recorder);
      SolveResult result = solver->Solve(import->Load());
      *costs = recorder->costs;
      return result;
    };
    std::vector<double> want_costs, got_costs;
    const SolveResult want = solve(&want_costs);
    config.subproblem = Auto{};
    const SolveResult got = solve(&got_costs);
    ASSERT_GT(std::min(want_costs.size(), got_costs.size()), 5);
    for (int k = 0; k <= 5; ++k) {
      EXPECT_NEAR(got_costs[k] / want_costs[k], 1.0, 1e-7) << k;
    }
    EXPECT_EQ(got.config.subproblem,
              Subproblem(Cholesky{.backend = CholeskyBackend::kSchur}));
    EXPECT_EQ(want.status, SolveStatus::kConverged);
    EXPECT_EQ(got.status, SolveStatus::kConverged);
    EXPECT_NEAR(got.objective / want.objective, 1.0, 1e-8);
    // The constraints matter: noise breaks each of the 16 equalities in the
    // free solution, at a cost of about 1/2 each.
    EXPECT_GT(got.objective, free_cost + 0.1);
    EXPECT_LT(got.residuals.primal, 1e-6);
  }
}

// Every bit of the start, the solution and the path between them.
std::string SolveAndDescribe(bool exact, bool mumps) {
  const SyntheticProblem s = MakeBundle({.num_cameras = 8, .num_points = 150});
  NlpBuilder builder;
  const auto import = CeresImport::Add(*s.problem, &builder);
  if (!import.ok()) return import.status().ToString();
  AddBundleConstraints(s, *import, ConstraintKind::kTrue, 12, 40, &builder);
  SolverConfig config = presets::LevenbergMarquardt();
  if (exact) config.equalities = Exact{};
  if (mumps) config.subproblem = Ldl{.backend = LdlBackend::kMumps};
  const Eigen::VectorXd start = import->Load();
  const SolveResult r = MustSolve(builder, start, config);
  double sum = 0.0;  // Depends on the order.
  for (double x : start) sum = 1.37 * std::fmod(sum, 1e3) + x;
  for (double x : r.solution.x) sum = 1.37 * std::fmod(sum, 1e3) + x;
  return absl::StrFormat("%d iterations, %d rejected, cost %a, points %a",
                         r.stats.iterations, r.stats.rejected_steps,
                         r.objective, sum);
}

TEST(CeresImportTest, ThreadsDoNotChangeResults) {
  for (const RobustLoss loss : {RobustLoss::kNone, RobustLoss::kCauchy}) {
    for (const bool street : {true, false}) {
      const SyntheticProblem s = MakeBundle({.num_cameras = street ? 60 : 48,
                                             .num_points = street ? 1500 : 200,
                                             .street = street,
                                             .loss = loss});
      SolveResult first;
      for (const int threads : {1, 2, 5}) {
        SCOPED_TRACE(absl::StrFormat("%s, %d threads", s.name, threads));
        NlpBuilder builder;
        const auto import = CeresImport::Add(*s.problem, &builder);
        ASSERT_TRUE(import.ok()) << import.status();
        SolverConfig config = presets::LevenbergMarquardt();
        config.threads = threads;
        SolveResult result = MustSolve(builder, import->Load(), config);
        if (threads == 1) first = std::move(result);
        if (threads == 1) continue;
        EXPECT_EQ(result.stats.iterations, first.stats.iterations);
        EXPECT_EQ(result.objective, first.objective);
        EXPECT_TRUE(result.solution.x == first.solution.x);
      }
    }
  }
}

// Ceres lists parameter blocks by address, which differs from run to run. The
// path of a solve must not depend on it.
TEST(CeresImportTest, RepeatedSolvesAgreeToTheLastBit) {
  std::string all;
  for (const bool exact : {false, true}) {
    for (const bool mumps : {false, true}) {
      absl::StrAppend(&all, SolveAndDescribe(exact, mumps), "\n");
    }
  }
  // In this process, with memory handed out in another order.
  std::mt19937 random = SeededRandom(1);
  std::vector<std::unique_ptr<double[]>> holes(20000);
  for (auto& hole : holes) hole.reset(new double[1 + random() % 12]);
  for (auto& hole : holes) {
    if (random() % 2 == 0) hole.reset();
  }
  EXPECT_THAT(all, ::testing::StartsWith(SolveAndDescribe(false, false)));

  // In new processes: this style runs the test again from its start in each,
  // and the environment tells them what to expect.
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  constexpr char kName[] = "SLOP_TEST_FIRST_RUN";
  setenv(kName, all.c_str(), /*overwrite=*/0);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EXIT(
        {
          std::fprintf(stderr, "first run:\n%sthis run:\n%s", getenv(kName),
                       all.c_str());
          std::exit(all == getenv(kName) ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
  }
  unsetenv(kName);
}

TEST(CeresImportTest, BlocksWithoutResidualsHaveAStableOrder) {
  for (const bool reversed : {false, true}) {
    // The same three blocks, in memory in two orders.
    double memory[6] = {};
    double* a = memory + (reversed ? 4 : 0);
    double* b = memory + 2;
    double* c = memory + (reversed ? 0 : 4);
    a[0] = 3.0, b[0] = 1.0, c[0] = 2.0;
    ceres::Problem problem;
    for (double* block : {a, b, c}) problem.AddParameterBlock(block, 2);
    NlpBuilder builder;
    const auto import = CeresImport::Add(problem, &builder);
    ASSERT_TRUE(import.ok()) << import.status();
    const Eigen::VectorXd x = import->Load();
    EXPECT_THAT(x, ::testing::ElementsAre(1.0, 0.0, 2.0, 0.0, 3.0, 0.0));
  }
}

// The import reads the blocks at every Load(), constant ones too.
TEST(CeresImportTest, BlocksMayChangeBetweenSolves) {
  double x[3] = {0.0, 0.0, 0.0};
  double q[4] = {1.0, 0.0, 0.0, 0.0};
  ceres::Problem problem;
  problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Align, 3, 4, 3>(
                               new Align{{1.0, 0.0, 0.0}, {1.0, 3.0, 3.0}}),
                           nullptr, q, x);
  problem.SetManifold(q, new ceres::QuaternionManifold);
  problem.SetParameterBlockConstant(q);
  NlpBuilder builder;
  const auto import = CeresImport::Add(problem, &builder);
  ASSERT_TRUE(import.ok()) << import.status();
  auto solver = Solver::Create(builder.Build(), presets::LevenbergMarquardt());
  ASSERT_TRUE(solver.ok()) << solver.status();
  import->Store(solver->Solve(import->Load()).solution.x);
  EXPECT_THAT(x, ::testing::ElementsAre(::testing::DoubleNear(0.0, 1e-6),
                                        ::testing::DoubleNear(3.0, 1e-6),
                                        ::testing::DoubleNear(3.0, 1e-6)));
  // Half a turn about z takes (1, 0, 0) to (-1, 0, 0).
  q[0] = 0.0, q[3] = 1.0;
  import->Store(solver->Solve(import->Load()).solution.x);
  EXPECT_THAT(x, ::testing::ElementsAre(::testing::DoubleNear(2.0, 1e-6),
                                        ::testing::DoubleNear(3.0, 1e-6),
                                        ::testing::DoubleNear(3.0, 1e-6)));
  EXPECT_EQ(q[3], 1.0);
}

TEST(CeresImportTest, BoundsAndConstantBlocks) {
  int deleted = 0;
  double x[2] = {2.0, 2.0};
  double fixed[3] = {1.0, 2.0, 3.0};
  double q[4] = {1.0, 0.0, 0.0, 0.0};
  ceres::Problem problem;
  problem.AddResidualBlock(new Counted(&deleted), nullptr, x);
  problem.AddParameterBlock(q, 4, new ceres::QuaternionManifold);
  problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Align, 3, 4, 3>(
                               new Align{{1.0, 0.0, 0.0}, {1.0, 3.0, 3.0}}),
                           nullptr, q, fixed);
  problem.SetParameterBlockConstant(fixed);
  problem.SetParameterLowerBound(x, 1, 1.2);
  NlpBuilder builder;
  const auto import = CeresImport::Add(problem, &builder);
  ASSERT_TRUE(import.ok()) << import.status();
  // And a constraint that Ceres cannot express: x[0] + x[1] <= 1.9.
  builder.AddConstraint(
      "sum", Autodiff(1, [](auto&& v, auto&& out) { out[0] = v[0] + v[1]; }),
      {.upper = 1.9}, {import->block(x)});
  const SolveResult result =
      MustSolve(builder, import->Load(), presets::LevenbergMarquardt());
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  import->Store(result.solution.x);
  EXPECT_EQ(fixed[1], 2.0);
  EXPECT_NEAR(x[0], 0.7, 1e-5);
  EXPECT_NEAR(x[1], 1.2, 1e-5);

  // Ceres accepts a bound on an entry that its manifold holds.
  double partly[2] = {1.0, 2.0};
  problem.AddParameterBlock(partly, 2, new ceres::SubsetManifold(2, {1}));
  problem.SetParameterUpperBound(partly, 1, 3.0);
  NlpBuilder held;
  EXPECT_TRUE(CeresImport::Add(problem, &held).ok());

  // Unless the bound does not hold. Ceres fails if the whole block is constant
  // and otherwise moves the entry to its bound, which changes a constant.
  const auto refuses = [](const ceres::Problem& problem) {
    NlpBuilder builder;
    return !CeresImport::Add(problem, &builder).ok();
  };
  problem.SetParameterUpperBound(partly, 1, 1.0);
  EXPECT_TRUE(refuses(problem));
  problem.SetParameterUpperBound(partly, 1, 3.0);
  problem.SetParameterUpperBound(fixed, 0, 0.5);
  EXPECT_TRUE(refuses(problem));
  problem.SetParameterUpperBound(fixed, 0, 1.0);
  EXPECT_FALSE(refuses(problem));

  problem.SetParameterLowerBound(q, 1, 0.0);
  EXPECT_TRUE(refuses(problem));
}

TEST(CeresImportTest, RefusesWhatItCannotImport) {
  double x[2] = {0.0, 0.0};
  ceres::Problem plain;
  plain.AddParameterBlock(x, 2);
  NlpBuilder used;
  used.AddVariables(1);
  EXPECT_FALSE(CeresImport::Add(plain, &used).ok());

  // Cost functions may read what the callback computes, and nothing calls it.
  struct Callback final : ceres::EvaluationCallback {
    void PrepareForEvaluation(bool, bool) override {}
  } callback;
  ceres::Problem::Options options;
  options.evaluation_callback = &callback;
  ceres::Problem prepared(options);
  prepared.AddParameterBlock(x, 2);
  NlpBuilder builder;
  EXPECT_FALSE(CeresImport::Add(prepared, &builder).ok());
}

}  // namespace
}  // namespace slop
