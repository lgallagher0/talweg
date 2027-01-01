#include "bench/common/kkt_checker.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace bench {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// minimize (x0 - 2)^2 + x1^2
// subject to x0 + x1 <= 1, x0 - x1 = c1, 0 <= x1.
// With c1 = 1 the solution is (1, 0). The gradient there is (-2, 0).
// Multipliers lambda = (1 + t, 1 - t), z1 = -2 t for t >= 0.
KktPoint Solved() {
  KktPoint p;
  p.x = {1.0, 0.0};
  p.x_lower = {-kInf, 0.0};
  p.x_upper = {kInf, kInf};
  p.objective = 1.0;
  p.gradient = {-2.0, 0.0};
  p.c = {1.0, 1.0};
  p.c_lower = {-kInf, 1.0};
  p.c_upper = {1.0, 1.0};
  p.jacobian_rows = {0, 0, 1, 1};
  p.jacobian_cols = {0, 1, 0, 1};
  p.jacobian_values = {1.0, 1.0, 1.0, -1.0};
  p.lambda = {1.5, 0.5};
  p.z = {0.0, -1.0};
  return p;
}

// x^2 + 1 = 0 is least violated at x = 0.
KktPoint Infeasible(double x) {
  KktPoint p;
  p.x = {x};
  p.x_lower = {-kInf};
  p.x_upper = {kInf};
  p.gradient = {0.0};
  p.c = {x * x + 1.0};
  p.c_lower = p.c_upper = {0.0};
  p.jacobian_rows = {0};
  p.jacobian_cols = {0};
  p.jacobian_values = {2.0 * x};
  p.lambda = {0.0};
  p.z = {0.0};
  return p;
}

bool Accepts(const KktPoint& p) {
  return IsKktPoint(ComputeKktResiduals(p), 1e-6);
}

TEST(KktCheckerTest, AcceptsSolution) {
  const KktResiduals r = ComputeKktResiduals(Solved());
  EXPECT_EQ(r.violation, 0.0);
  EXPECT_EQ(r.stationarity, 0.0);
  EXPECT_EQ(r.complementarity, 0.0);
  EXPECT_EQ(r.scale, 1.0);
  EXPECT_TRUE(IsKktPoint(r, 1e-8));
}

TEST(KktCheckerTest, RejectsViolatedInequality) {
  KktPoint p = Solved();
  p.c[0] = 1.0 + 1e-5;
  EXPECT_NEAR(ComputeKktResiduals(p).violation, 1e-5, 1e-12);
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, RejectsViolatedEqualityFromEitherSide) {
  for (const double error : {-1e-5, 1e-5}) {
    KktPoint p = Solved();
    p.c[1] += error;
    EXPECT_FALSE(Accepts(p));
  }
}

TEST(KktCheckerTest, RejectsViolatedBound) {
  KktPoint p = Solved();
  p.x[1] = -1e-5;
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, RejectsFlippedSigns) {
  KktPoint p = Solved();
  for (double& v : p.lambda) v = -v;
  for (double& v : p.z) v = -v;
  EXPECT_FALSE(Accepts(p));
}

// Stationary, but the inequality pushes the wrong way: lambda0 < 0 would need
// a lower bound on row 0.
TEST(KktCheckerTest, RejectsWrongSignThatStillBalancesTheGradient) {
  KktPoint p = Solved();
  p.lambda = {-1.0, 3.0};
  p.z = {0.0, 4.0};
  EXPECT_GE(ComputeKktResiduals(p).stationarity, 4.0);
  EXPECT_FALSE(Accepts(p));
}

// z must not be able to absorb the gradient of an unbounded variable.
TEST(KktCheckerTest, RejectsMultiplierOnFreeVariable) {
  KktPoint p = Solved();
  p.lambda = {0.0, 0.0};
  p.z = {2.0, 0.0};
  EXPECT_EQ(ComputeKktResiduals(p).stationarity, 2.0);
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, RejectsMultiplierOnInactiveConstraint) {
  KktPoint p = Solved();
  p.c[0] = 0.5;  // Pretend row 0 has slack 0.5; its multiplier is 1.5.
  EXPECT_NEAR(ComputeKktResiduals(p).complementarity, 0.75, 1e-12);
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, SignPicksTheBoundOfATwoSidedRow) {
  KktPoint p = Solved();
  p.c_lower[0] = -3.0;  // Now -3 <= c0 <= 1, with c0 = 1 and lambda0 = 1.5.
  EXPECT_TRUE(Accepts(p));
  p.lambda[0] = -1.5;  // Selects the lower bound, 4 away.
  EXPECT_NEAR(ComputeKktResiduals(p).complementarity, 6.0, 1e-12);
}

TEST(KktCheckerTest, RejectsNonFiniteInput) {
  for (const double bad : {std::nan(""), kInf, -kInf}) {
    KktPoint p = Solved();
    p.x[0] = bad;
    EXPECT_FALSE(Accepts(p));
    p = Solved();
    p.lambda[1] = bad;
    EXPECT_FALSE(Accepts(p));
    p = Solved();
    p.objective = bad;
    EXPECT_FALSE(Accepts(p));
    p = Solved();
    p.jacobian_values[2] = bad;
    EXPECT_FALSE(Accepts(p));
  }
}

TEST(KktCheckerTest, RejectsNanBounds) {
  for (auto bounds : {&KktPoint::x_lower, &KktPoint::x_upper,
                      &KktPoint::c_lower, &KktPoint::c_upper}) {
    KktPoint p = Solved();
    (p.*bounds)[0] = std::nan("");
    EXPECT_FALSE(Accepts(p));
    p = Infeasible(0.0);
    (p.*bounds)[0] = std::nan("");
    EXPECT_EQ(InfeasibilityStationarity(p, 1e-6), kInf);
  }
}

// A free row has no active side, so any multiplier on it is wrong.
TEST(KktCheckerTest, RejectsMultiplierOnFreeRow) {
  KktPoint p = Solved();
  p.c_upper[0] = kInf;
  EXPECT_EQ(ComputeKktResiduals(p).stationarity, 1.5);
  EXPECT_FALSE(Accepts(p));
}

// Within tolerance of feasible, but the large multiplier makes the product of
// multiplier and distance fail. This is what relaxed bounds do to IPOPT.
TEST(KktCheckerTest, DistanceCountsOutsideTheBoundToo) {
  KktPoint p = Solved();
  p.jacobian_values = {0.01, 0.01, 1.0, -1.0};
  p.lambda = {150.0, 0.5};
  EXPECT_TRUE(Accepts(p));
  p.c[0] += 1e-7;
  const KktResiduals r = ComputeKktResiduals(p);
  EXPECT_LE(r.violation, 1e-6);
  EXPECT_NEAR(r.complementarity, 1.5e-5, 1e-10);
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, RejectsOverflowFromFiniteInput) {
  KktPoint p = Solved();
  p.lambda = {1e308, 1e308};
  p.jacobian_values = {1e10, -1e10, -1e10, 1e10};
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, FixedVariableNeedsNoMultiplier) {
  KktPoint p = Solved();
  p.x_lower[1] = p.x_upper[1] = 0.0;
  p.z[1] = 0.0;
  EXPECT_TRUE(Accepts(p));
  p.x[1] = 1e-3;  // It must still sit at its value.
  EXPECT_FALSE(Accepts(p));
}

TEST(KktCheckerTest, LargeMultipliersRelaxTheTestOnlyUpToTheCaps) {
  KktResiduals r;
  r.scale = 1e4;
  r.stationarity = 5e-3;
  EXPECT_TRUE(IsKktPoint(r, 1e-6));
  r.stationarity = 2e-2;
  EXPECT_FALSE(IsKktPoint(r, 1e-6));
  r.scale = 1e9;
  EXPECT_TRUE(IsKktPoint(r, 1e-6));
  r.stationarity = 1.5;
  EXPECT_FALSE(IsKktPoint(r, 1e-6));
  r.stationarity = 0.0;
  r.complementarity = 2e-4;
  EXPECT_FALSE(IsKktPoint(r, 1e-6));
}

// minimize x0^2 / 2 subject to x1 = 0, twice. Multipliers that cancel can be as
// large as one likes, but say nothing about x0.
TEST(KktCheckerTest, LargeMultipliersExcuseOnlyWhatTheyActOn) {
  KktPoint p;
  p.x = {0.9, 0.0};
  p.x_lower = {-kInf, -kInf};
  p.x_upper = {kInf, kInf};
  p.gradient = {0.9, 0.0};
  p.c = p.c_lower = p.c_upper = {0.0, 0.0};
  p.jacobian_rows = {0, 1};
  p.jacobian_cols = {1, 1};
  p.jacobian_values = {1.0, 1.0};
  p.lambda = {1e9, -1e9};
  p.z = {0.0, 0.0};
  EXPECT_FALSE(Accepts(p));
  p.z[0] = -0.9;  // Of a bound that does not exist.
  EXPECT_FALSE(Accepts(p));
  p.z[0] = 0.0;
  p.x[0] = p.gradient[0] = 2e-3;
  EXPECT_FALSE(Accepts(p));
  p.x[0] = p.gradient[0] = 9e-4;  // Costs 4e-7 in the objective.
  EXPECT_TRUE(Accepts(p));
  p.x[0] = p.gradient[0] = 0.0;
  p.lambda[0] += 1e-2;  // An error of 1e-11, relative to what cancels.
  EXPECT_TRUE(Accepts(p));
}

// minimize -x subject to x^2 <= 0. At an error of 1e-7 in x, the multiplier is
// 5e6, and its last digits are as hard to get as those of x.
TEST(KktCheckerTest, AcceptsDegenerateSolutions) {
  KktPoint p;
  p.x = {1e-7};
  p.x_lower = {-kInf};
  p.x_upper = {kInf};
  p.gradient = {-1.0};
  p.c = {1e-14};
  p.c_lower = {-kInf};
  p.c_upper = {0.0};
  p.jacobian_rows = p.jacobian_cols = {0};
  p.jacobian_values = {2e-7};
  p.lambda = {5e6 * (1.0 + 1e-3)};
  p.z = {0.0};
  EXPECT_NEAR(ComputeKktResiduals(p).stationarity, 1e-3, 1e-6);
  EXPECT_TRUE(Accepts(p));
}

TEST(KktCheckerTest, ScaleIsTheMeanMultiplier) {
  KktPoint p = Solved();
  p.lambda = {3000.0, 2997.0};
  p.z = {5.0, -3.0};
  // Mean of 3000, 2997 and 3. x0 has no bound, so its multiplier is left out.
  EXPECT_DOUBLE_EQ(ComputeKktResiduals(p).scale, 20.0);
}

TEST(InfeasibilityTest, AcceptsMinimizerOfViolation) {
  EXPECT_LE(InfeasibilityStationarity(Infeasible(0.0), 1e-6), 1e-12);
}

TEST(InfeasibilityTest, RejectsPointThatCanImprove) {
  EXPECT_NEAR(InfeasibilityStationarity(Infeasible(0.5), 1e-6), 1.0, 1e-3);
}

// (x^3 - x) / 1e4 = 0 has the solutions -1, 0 and 1. Multiplying a row by a
// small number, as in CUTEst's LEWISPOL, must not make a point on the way there
// look stationary.
TEST(InfeasibilityTest, SmallRowsDoNotLookStationary) {
  const double x = 0.25;
  KktPoint p = Infeasible(x);
  p.c = {(x * x * x - x) / 1e4};
  p.jacobian_values = {(3 * x * x - 1) / 1e4};
  EXPECT_GE(InfeasibilityStationarity(p, 1e-6), 1.0);
}

// The same row at its true local minimizer of |c - 1e-4| must still pass.
TEST(InfeasibilityTest, SmallRowsPassAtAMinimizer) {
  const double x = -1.0 / std::sqrt(3.0);
  KktPoint p = Infeasible(x);
  p.c = {(x * x * x - x) / 1e4};
  p.c_lower = p.c_upper = {1e-4};
  p.jacobian_values = {(3 * x * x - 1) / 1e4};
  EXPECT_LE(InfeasibilityStationarity(p, 1e-6), 1e-8);
}

TEST(InfeasibilityTest, RejectsPointOutsideItsBounds) {
  KktPoint p = Infeasible(0.0);
  p.x_lower = {1e-3};
  EXPECT_EQ(InfeasibilityStationarity(p, 1e-6), kInf);
}

TEST(InfeasibilityTest, RejectsFeasiblePoint) {
  EXPECT_EQ(InfeasibilityStationarity(Solved(), 1e-6), kInf);
}

// x = 0 and x = 1 conflict. Every x in [0, 1] minimizes the sum of violations,
// but only x = 0.5 minimizes the sum of squares.
TEST(InfeasibilityTest, AcceptsMinimizerOfAbsoluteViolation) {
  KktPoint p = Infeasible(0.0);
  p.c = {0.0, 0.0};
  p.c_lower = p.c_upper = {0.0, 1.0};
  p.jacobian_rows = {0, 1};
  p.jacobian_cols = {0, 0};
  p.jacobian_values = {1.0, 1.0};
  p.lambda = {0.0, 0.0};
  EXPECT_LE(InfeasibilityStationarity(p, 1e-6), 1e-8);
}

// x >= 2 as a constraint, but the bound x <= 1 stops progress.
TEST(InfeasibilityTest, BoundsBlockDescent) {
  KktPoint p = Infeasible(1.0);
  p.x_upper = {1.0};
  p.c = {1.0};
  p.c_lower = {2.0};
  p.c_upper = {kInf};
  p.jacobian_values = {1.0};
  EXPECT_LE(InfeasibilityStationarity(p, 1e-6), 1e-12);
}

}  // namespace
}  // namespace bench
