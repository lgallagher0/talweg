#include "bench/nlp/opf/opf_problem.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace bench {
namespace {

using Complex = std::complex<double>;

// A made-up network with everything the parser and the model treat specially:
// buses not numbered in order, one isolated (7), shunts, a transformer with a
// shift, parallel lines in both directions, and parts that are switched off.
constexpr char kCase[] = R"(%% A comment with mpc.bus = [
function mpc = test
mpc.version = '2';
mpc.baseMVA = 50.0;
mpc.areas = [
	1	 4;
];
mpc.bus = [
	4	 3	 10.0	 5.0	 1.5	 -20.0	 1	 1.0	 0.0	 230.0	 1	 1.1	 0.9;
	2	 1	 30.0	 -8.0	 0.0	 12.0	 1	 1.0	 0.0	 230.0	 1	 1.06	 0.94; % x
	7	 4	 99.0	 99.0	 0.0	 0.0	 1	 1.0	 0.0	 230.0	 1	 1.1	 0.9;
	9	 2	 0.0	 0.0	 0.0	 0.0	 1	 1.0	 0.0	 230.0	 1	 1.1	 1.02;
];
mpc.gen = [
	4	 0	 0	 30.0	 -30.0	 1.0	 100.0	 1	 40.0	 5.0;
	9	 0	 0	 25.0	 -10.0	 1.0	 100.0	 1	 60.0	 0.0;
	9	 0	 0	 25.0	 -10.0	 1.0	 100.0	 0	 60.0	 0.0;
	7	 0	 0	 25.0	 -10.0	 1.0	 100.0	 1	 60.0	 0.0;
];
mpc.gencost = [
	2	 0.0	 0.0	 3	 0.02	 14.0	 3.0;
	2	 0.0	 0.0	 3	 0.0	 15.0	 4.0;
	2	 0.0	 0.0	 3	 0.5	 16.0	 100.0;
	2	 0.0	 0.0	 3	 0.5	 16.0	 100.0;
];
mpc.branch = [
	4	 2	 0.01	 0.1	 0.02	 40.0	 0	 0	 0.0	 0.0	 1	 -30.0	 30.0;
	2	 4	 0.02	 0.2	 0.04	 45.0	 0	 0	 0.0	 0.0	 1	 -20.0	 25.0;
	9	 2	 0.03	 -0.3	 0.0	 50.0	 0	 0	 0.95	 -12.0	 1	 -30.0	 30.0;
	9	 4	 0.03	 0.3	 0.0	 50.0	 0	 0	 0.95	 -12.0	 0	 -30.0	 30.0;
	7	 4	 0.03	 0.3	 0.0	 50.0	 0	 0	 0.95	 -12.0	 1	 -30.0	 30.0;
];
)";
constexpr int kBuses = 3, kGenerators = 2, kBranches = 3;

std::unique_ptr<OpfProblem> MakeProblem() {
  MatpowerCase data;
  std::string error;
  EXPECT_TRUE(ParseMatpowerCase(kCase, &data, &error)) << error;
  auto problem = OpfProblem::Create("test", data, &error);
  EXPECT_NE(problem, nullptr) << error;
  return problem;
}

std::vector<double> RandomVector(int size, double low, double high,
                                 std::mt19937* random) {
  std::vector<double> v(size);
  for (double& e : v) e = low + (high - low) * ((*random)() / 4294967295.0);
  return v;
}

TEST(OpfProblemTest, LeavesOutWhatIsSwitchedOff) {
  const auto p = MakeProblem();
  EXPECT_EQ(p->num_variables(), 2 * kBuses + 2 * kGenerators + 4 * kBranches);
  EXPECT_EQ(p->num_constraints(), 2 * kBuses + 7 * kBranches);
}

TEST(OpfProblemTest, BoundsAndStartArePerUnit) {
  const auto p = MakeProblem();
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_THAT(
      std::vector<double>(p->x_lower().begin(), p->x_lower().begin() + 11),
      testing::ElementsAre(0.0, -inf, -inf, 0.9, 0.94, 1.02, 0.1, 0.0, -0.6,
                           -0.2, -0.8));
  EXPECT_THAT(
      std::vector<double>(p->x_start().begin(), p->x_start().begin() + 11),
      testing::ElementsAre(0.0, 0.0, 0.0, 1.0, 1.0, 1.02, 0.1, 0.0, 0.0, 0.0,
                           0.0));
  EXPECT_DOUBLE_EQ(p->c_upper()[1], -0.6);
  EXPECT_DOUBLE_EQ(p->c_upper()[2 * kBuses + 4], 0.64);
  EXPECT_DOUBLE_EQ(p->c_upper()[2 * kBuses + 7 + 6],
                   25.0 * std::numbers::pi / 180.0);
}

// The formulas of MODEL.tex in PGLib-OPF, in complex numbers.
TEST(OpfProblemTest, MatchesTheModelInComplexNumbers) {
  const auto p = MakeProblem();
  std::mt19937 random(1);
  const std::vector<double> x =
      RandomVector(p->num_variables(), 0.3, 1.2, &random);
  std::vector<double> c(p->num_constraints());
  p->Constraints(x.data(), c.data());

  std::vector<Complex> v;
  for (int i = 0; i < kBuses; ++i) v.push_back(std::polar(x[3 + i], x[i]));
  struct Line {
    int from, to;
    Complex z;
    double b;
    Complex tap;
  };
  const Line lines[] = {{0, 1, {0.01, 0.1}, 0.02, 1.0},
                        {1, 0, {0.02, 0.2}, 0.04, 1.0},
                        {2,
                         1,
                         {0.03, -0.3},
                         0.0,
                         std::polar(0.95, -12.0 * std::numbers::pi / 180.0)}};
  const double* flows = x.data() + 2 * kBuses + 2 * kGenerators;
  std::vector<Complex> balance = {
      Complex(0.03, 0.4) * std::norm(v[0]) - Complex(x[6], x[8]),
      Complex(0.0, -0.24) * std::norm(v[1]), -Complex(x[7], x[9])};
  for (int l = 0; l < kBranches; ++l) {
    const Line& line = lines[l];
    const Complex y = std::conj(1.0 / line.z);
    const Complex own = y - Complex(0.0, line.b / 2.0);
    const Complex v_f = v[line.from], v_t = v[line.to];
    const Complex from = own * std::norm(v_f) / std::norm(line.tap) -
                         y * v_f * std::conj(v_t) / line.tap;
    const Complex to =
        own * std::norm(v_t) - y * std::conj(v_f) * v_t / std::conj(line.tap);
    const Complex s_f(flows[4 * l], flows[4 * l + 1]);
    const Complex s_t(flows[4 * l + 2], flows[4 * l + 3]);
    const double* row = c.data() + 2 * kBuses + 7 * l;
    EXPECT_NEAR(row[0], (s_f - from).real(), 1e-12);
    EXPECT_NEAR(row[1], (s_f - from).imag(), 1e-12);
    EXPECT_NEAR(row[2], (s_t - to).real(), 1e-12);
    EXPECT_NEAR(row[3], (s_t - to).imag(), 1e-12);
    EXPECT_NEAR(row[4], std::norm(s_f), 1e-12);
    EXPECT_NEAR(row[5], std::norm(s_t), 1e-12);
    EXPECT_NEAR(row[6], x[line.from] - x[line.to], 1e-12);
    balance[line.from] += s_f;
    balance[line.to] += s_t;
  }
  for (int i = 0; i < kBuses; ++i) {
    EXPECT_NEAR(c[i], balance[i].real(), 1e-12);
    EXPECT_NEAR(c[kBuses + i], balance[i].imag(), 1e-12);
  }
  const double p1 = 50.0 * x[6], p2 = 50.0 * x[7];
  EXPECT_NEAR(p->Objective(x.data()),
              0.02 * p1 * p1 + 14.0 * p1 + 3.0 + 15.0 * p2 + 4.0, 1e-10);
}

// Each (row, col) must appear once, so that assignment is enough.
void ExpectUnique(const std::vector<int>& rows, const std::vector<int>& cols) {
  std::vector<std::pair<int, int>> entries;
  for (size_t k = 0; k < rows.size(); ++k) {
    entries.push_back({rows[k], cols[k]});
  }
  std::sort(entries.begin(), entries.end());
  EXPECT_EQ(std::adjacent_find(entries.begin(), entries.end()), entries.end());
}

TEST(OpfProblemTest, DerivativesMatchDifferences) {
  const auto p = MakeProblem();
  const int n = p->num_variables(), m = p->num_constraints();
  ExpectUnique(p->jacobian_rows(), p->jacobian_cols());
  ExpectUnique(p->hessian_rows(), p->hessian_cols());
  std::mt19937 random(2);
  const std::vector<double> x = RandomVector(n, 0.3, 1.2, &random);
  const std::vector<double> lambda = RandomVector(m, -2.0, 2.0, &random);
  const double scale = 0.7;

  // Gradient of the Lagrangian, dense.
  const auto gradient = [&](const std::vector<double>& at) {
    std::vector<double> g(n), jacobian(p->jacobian_rows().size());
    p->Gradient(at.data(), g.data());
    for (double& v : g) v *= scale;
    p->Jacobian(at.data(), jacobian.data());
    for (size_t k = 0; k < jacobian.size(); ++k) {
      g[p->jacobian_cols()[k]] += lambda[p->jacobian_rows()[k]] * jacobian[k];
    }
    return g;
  };
  const auto value = [&](const std::vector<double>& at) {
    std::vector<double> c(m);
    p->Constraints(at.data(), c.data());
    double total = scale * p->Objective(at.data());
    for (int i = 0; i < m; ++i) total += lambda[i] * c[i];
    return total;
  };
  std::vector<double> values(p->hessian_rows().size());
  p->LagrangianHessian(x.data(), scale, lambda.data(), values.data());
  std::vector<std::vector<double>> hessian(n, std::vector<double>(n, 0.0));
  for (size_t k = 0; k < values.size(); ++k) {
    const int i = p->hessian_rows()[k], j = p->hessian_cols()[k];
    EXPECT_GE(i, j);
    hessian[i][j] = hessian[j][i] = values[k];
  }
  const std::vector<double> exact = gradient(x);
  const double h = 1e-5;
  for (int j = 0; j < n; ++j) {
    std::vector<double> above = x, below = x;
    above[j] += h;
    below[j] -= h;
    EXPECT_NEAR(exact[j], (value(above) - value(below)) / (2.0 * h), 1e-6);
    const std::vector<double> g_above = gradient(above);
    const std::vector<double> g_below = gradient(below);
    for (int i = 0; i < n; ++i) {
      EXPECT_NEAR(hessian[i][j], (g_above[i] - g_below[i]) / (2.0 * h), 1e-6)
          << i << ", " << j;
    }
  }
}

TEST(OpfProblemTest, RefusesWhatItCannotRepresent) {
  MatpowerCase data;
  std::string error;
  std::string text = kCase;
  text.replace(text.find("3	 0.02"), 1, "2");
  EXPECT_FALSE(ParseMatpowerCase(text, &data, &error));
  EXPECT_THAT(error, testing::HasSubstr("quadratic"));
  text = kCase;
  text.replace(text.find("0.02"), 4, "abcd");
  EXPECT_FALSE(ParseMatpowerCase(text, &data, &error));
  EXPECT_THAT(error, testing::HasSubstr("not a number"));
}

}  // namespace
}  // namespace bench
