#include "talweg/solver/progress_printer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/nlp_builder.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/problem/test_problems_test_util.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/solver.h"

namespace talweg {
namespace {

using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::StartsWith;
using Lines = std::vector<std::string>;

std::shared_ptr<ProgressPrinter> PrintTo(Lines* lines,
                                         ProgressOptions options = {}) {
  options.write = [lines](const std::string& line) { lines->push_back(line); };
  return std::make_shared<ProgressPrinter>(std::move(options));
}

// Counts events, and asks for all of them.
struct Events final : Observer {
  Interest interest() const override {
    return Interest::kIterations | Interest::kTrials | Interest::kSubproblems;
  }
  void OnStart(const StartView& view) override {
    ++starts;
    EXPECT_NE(view.nlp == nullptr, view.ocp == nullptr);
    EXPECT_FALSE(std::holds_alternative<Auto>(view.config->subproblem));
    EXPECT_GT(view.num_variables, 0);
  }
  Action OnIteration(const IterationView& view) override {
    last = view;
    return view.iteration == stop_at ? Action::kStop : Action::kContinue;
  }
  void OnSubproblem(const SubproblemView& view) override {
    EXPECT_NE(view.kkt == nullptr, view.qp == nullptr);
    ++(view.qp == nullptr ? systems : qps);
  }
  void OnFinish(const SolveResult& result) override {
    ++finishes;
    status = result.status;
  }

  int starts = 0, finishes = 0, systems = 0, qps = 0;
  int stop_at = -1;
  IterationView last;
  SolveStatus status = SolveStatus::kConverged;
};

Solver RosenbrockResiduals() {
  NlpBuilder builder;
  const BlockId x = builder.AddVariables(2);
  builder.AddResidual("valley",
                      Autodiff(2,
                               [](auto&& x, auto&& r) {
                                 r[0] = 10.0 * (x[1] - x[0] * x[0]);
                                 r[1] = 1.0 - x[0];
                               }),
                      LeastSquares{}, {x});
  return *Solver::Create(builder.Build(), presets::LevenbergMarquardt());
}

OcpProblem Cart() {
  StageBuilder move(Euclidean(2), 1);
  move.SetDynamics(Autodiff(2, [](auto&& x, auto&& u, auto&& next) {
    next[0] = x[0] + 0.1 * x[1];
    next[1] = x[1] + 0.1 * (u[0] - 0.1 * x[1] * x[1]);
  }));
  move.AddResidual("effort", Autodiff(1, [](auto&&, auto&& u, auto&& r) {
                     r[0] = 0.1 * u[0];
                   }));
  StageBuilder goal(Euclidean(2), 0);
  goal.AddResidual("goal", Autodiff(1, [](auto&& x, auto&&, auto&& r) {
                     r[0] = x[0] - 1.0;
                   }));
  OcpProblem problem(Eigen::Vector2d(0.0, 0.0));
  problem.AddStages(*move.Build(), 20);
  problem.AddStages(*goal.Build(), 1);
  return problem;
}

struct Case {
  std::string name;
  std::string method;
  std::vector<std::string> columns;  // Between compl and step.
  bool has_qp = false;
  Solver (*make)();
  Eigen::VectorXd guess;  // Empty: of the cart.
};

Solver Hs71(const SolverConfig& config) {
  return *Solver::Create(std::make_unique<Hs071>(), config);
}

std::vector<Case> Cases() {
  const Eigen::VectorXd hs71 = Eigen::Vector4d(1.0, 5.0, 5.0, 1.0);
  return {
      {"InteriorPoint",
       "interior point",
       {"mu", "shift"},
       false,
       [] { return Hs71(presets::InteriorPoint()); },
       hs71},
      {"FilterSqp",
       "SQP",
       {"radius", "shift"},
       true,
       [] { return Hs71(presets::FilterSqp()); },
       hs71},
      {"ProximalAl",
       "augmented Lagrangian",
       {"rho", "shift"},
       false,
       [] { return Hs71(presets::ProximalAl()); },
       hs71},
      {"LevenbergMarquardt",
       "Levenberg-Marquardt",
       {"damping"},
       false,
       RosenbrockResiduals,
       Eigen::Vector2d(-1.2, 1.0)},
      {"Ddp",
       "DDP",
       {"rho", "shift"},
       false,
       [] { return *Solver::Create(Cart(), presets::Ddp()); },
       {}},
  };
}

std::vector<std::string> Words(const std::string& line) {
  return absl::StrSplit(line, ' ', absl::SkipEmpty());
}

TEST(ProgressPrinterTest, EveryMethodPrintsItsColumnsAndTheResult) {
  for (const Case& c : Cases()) {
    SCOPED_TRACE(c.name);
    const Trajectory guess =
        c.guess.size() > 0 ? Trajectory(c.guess) : Cart().MakeTrajectory();
    const SolveResult plain = c.make().Solve(guess);
    Solver solver = c.make();
    Lines lines;
    const auto events = std::make_shared<Events>();
    solver.AddObserver(PrintTo(&lines));
    solver.AddObserver(events);
    const SolveResult result = solver.Solve(guess);
    ASSERT_EQ(result.status, SolveStatus::kConverged);

    // Observers change nothing.
    EXPECT_EQ(plain.solution.x, result.solution.x);
    EXPECT_EQ(plain.solution.lambda, result.solution.lambda);
    EXPECT_EQ(plain.stats.iterations, result.stats.iterations);

    ASSERT_GT(lines.size(), 6);
    EXPECT_THAT(lines[0], StartsWith("talweg: " + c.method));
    std::vector<std::string> header = {"iter", "objective", "primal", "dual",
                                       "compl"};
    header.insert(header.end(), c.columns.begin(), c.columns.end());
    header.insert(header.end(), {"step", "tries"});
    EXPECT_EQ(Words(lines[2]), header);
    for (const std::string& line : lines) EXPECT_LE(line.size(), 80) << line;
    int rows = 0;
    for (size_t k = 2; k + 2 < lines.size(); ++k) {
      EXPECT_EQ(lines[k].size(), lines[2].size()) << lines[k];
      EXPECT_EQ(Words(lines[k]).size(), header.size()) << lines[k];
      rows += !absl::StrContains(lines[k], "iter");
    }
    EXPECT_EQ(rows, result.stats.iterations + 1);

    // The last iterate is the result.
    const std::vector<std::string> last = Words(lines[lines.size() - 3]);
    const KktResiduals& r = result.residuals;
    EXPECT_EQ(last[0], absl::StrCat(result.stats.iterations));
    EXPECT_EQ(last[1], absl::StrFormat("%.6e", result.objective));
    EXPECT_EQ(last[2], absl::StrFormat("%.1e", r.primal));
    EXPECT_EQ(last[3], absl::StrFormat("%.1e", r.dual));
    EXPECT_EQ(last[4], absl::StrFormat("%.1e", r.complementarity));
    EXPECT_THAT(lines[lines.size() - 2], StartsWith("converged after "));
    EXPECT_THAT(lines.back(), HasSubstr(absl::StrFormat("objective %.7e, ",
                                                        result.objective)));

    EXPECT_EQ(events->starts, 1);
    EXPECT_EQ(events->finishes, 1);
    EXPECT_EQ(events->qps > 0, c.has_qp);
    EXPECT_EQ(events->systems > 0, !c.has_qp);
    EXPECT_EQ(result.stats.qp_iterations > 0, c.has_qp);
    EXPECT_EQ(events->last.qp_iterations, result.stats.qp_iterations);
    EXPECT_LE(events->last.factorizations, result.stats.factorizations);
    if (!c.has_qp) {
      EXPECT_GT(events->last.factorizations, 0);
    }
  }
}

TEST(ProgressPrinterTest, WarmSolvesOfOneSolverEachPrintATable) {
  Solver solver = *Solver::Create(Cart(), presets::InteriorPoint());
  Lines lines;
  const auto events = std::make_shared<Events>();
  solver.AddObserver(PrintTo(&lines));
  solver.AddObserver(events);
  SolveResult result = solver.Solve(Cart().MakeTrajectory());
  const size_t first = lines.size();
  ASSERT_TRUE(solver.SetInitialState(Eigen::Vector2d(0.05, 0.0)).ok());
  result.solution.ShiftHorizon();
  solver.Solve(result.solution, &result);
  EXPECT_EQ(result.status, SolveStatus::kConverged);
  ASSERT_GT(lines.size(), first + 3);
  EXPECT_THAT(lines[first], StartsWith("talweg: interior point, 21 stages"));
  EXPECT_THAT(lines[first + 2], HasSubstr("objective"));
  EXPECT_THAT(lines[first + 3], StartsWith("   0 "));
  EXPECT_EQ(events->starts, 2);
  // Of this solve, not of both.
  EXPECT_LE(events->last.factorizations, result.stats.factorizations);
}

TEST(ProgressPrinterTest, EveryWayOutIsReported) {
  const Eigen::VectorXd guess = Eigen::Vector4d(1.0, 5.0, 5.0, 1.0);
  Solver solver = Hs71(presets::InteriorPoint());
  const auto events = std::make_shared<Events>();
  solver.AddObserver(events);
  const auto solve = [&](const Eigen::VectorXd& x) {
    const SolveStatus status = solver.Solve(x).status;
    EXPECT_EQ(events->starts, events->finishes);
    EXPECT_EQ(events->status, status);
    return status;
  };
  EXPECT_EQ(solve(Eigen::Vector2d(1.0, 1.0)), SolveStatus::kNumericalFailure);
  events->stop_at = 2;
  EXPECT_EQ(solve(guess), SolveStatus::kStopped);
  events->stop_at = -1;
  ASSERT_TRUE(solver.SetLimits(1).ok());
  EXPECT_EQ(solve(guess), SolveStatus::kMaxIterations);
  ASSERT_TRUE(solver.SetLimits(100, 0.0).ok());
  EXPECT_EQ(solve(guess), SolveStatus::kTimeLimit);
  EXPECT_EQ(events->finishes, 4);
}

TEST(ProgressPrinterTest, EveryNthIteration) {
  Lines lines;
  Solver solver = RosenbrockResiduals();
  solver.AddObserver(PrintTo(&lines, {.every = 3}));
  const SolveResult result = solver.Solve(Eigen::Vector2d(-1.2, 1.0));
  ASSERT_GE(result.stats.iterations, 3);
  EXPECT_EQ(lines.size(), 5 + result.stats.iterations / 3 + 1);
  EXPECT_THAT(lines[4], StartsWith("   3 "));
}

// Feeds the printer by hand, for values that solves rarely have.
TEST(ProgressPrinterTest, StaysAlignedAndMarksLines) {
  Lines lines;
  const auto printer = PrintTo(&lines, {.trials = true});
  const SolverConfig config = presets::InteriorPoint();
  const Hs071 problem;
  printer->OnStart({.nlp = &problem, .num_variables = 4, .config = &config});
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  IterationView view;
  const auto print = [&] {
    printer->OnIteration(view);
    ++view.iteration;
    return lines.back();
  };
  const size_t width = print().size();
  EXPECT_LE(width, 80);
  view.trials = 2;
  for (const double value : {kNan, kInfinity, -kInfinity, -1.5e-300, 1.5e300}) {
    view.objective = value;
    view.residuals = {std::abs(value), std::abs(value), std::abs(value)};
    view.mu = view.regularization = view.step_length = std::abs(value);
    EXPECT_EQ(print().size(), width) << lines.back();
    EXPECT_EQ(Words(lines.back()).size(), 9) << lines.back();
  }

  view.in_restoration = true;
  view.step_length = 0.5;
  printer->OnTrial({.reason = RejectReason::kFilter});
  EXPECT_THAT(lines.back(), EndsWith("rejected by the filter"));
  printer->OnTrial({.is_correction = true, .accepted = true});
  EXPECT_THAT(lines.back(), HasSubstr("correction"));
  EXPECT_THAT(print(), StartsWith("   6r "));
  EXPECT_THAT(lines.back(), HasSubstr("5.0e-01c"));
  view.in_restoration = false;
  EXPECT_THAT(print(), StartsWith("   7  "));
  EXPECT_THAT(lines.back(), Not(HasSubstr("01c")));

  const auto headers = [&] {
    return std::count_if(lines.begin(), lines.end(), [](const auto& line) {
      return absl::StrContains(line, "tries");
    });
  };
  while (view.iteration < 20) print();
  EXPECT_EQ(headers(), 1);
  print();
  EXPECT_EQ(headers(), 2);
}

}  // namespace
}  // namespace talweg
