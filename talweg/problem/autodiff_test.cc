#include "talweg/problem/autodiff.h"

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "Eigen/Geometry"
#include "gtest/gtest.h"

namespace talweg {
namespace {

using Term = std::shared_ptr<const BlockTerm>;

// Compares with central differences of values and of the Jacobian.
void Check(const Term& term, const std::vector<Eigen::VectorXd>& blocks,
           double tolerance = 1e-7) {
  std::vector<Eigen::VectorXd> at = blocks;
  Index n = 0;
  for (const Eigen::VectorXd& b : at) n += b.size();
  const Index m = term->size();
  const auto evaluate = [&](Eigen::VectorXd* values,
                            Eigen::MatrixXd* jacobian) {
    std::vector<ConstVectorRef> refs(at.begin(), at.end());
    if (jacobian == nullptr) {
      term->Evaluate(refs, *values, nullptr);
    } else {
      MatrixRef ref(*jacobian);
      term->Evaluate(refs, *values, &ref);
    }
  };
  Eigen::VectorXd values(m), plus(m), minus(m);
  // Outputs that the function leaves alone are zero, whatever was there.
  Eigen::VectorXd same = Eigen::VectorXd::Constant(m, 99.0);
  // Every entry is written.
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Constant(m, n, 99.0);
  Eigen::MatrixXd j_plus = jacobian, j_minus = jacobian;
  evaluate(&values, &jacobian);
  evaluate(&same, nullptr);
  EXPECT_LT((values - same).norm(), 1e-15);
  const Eigen::VectorXd w = Eigen::VectorXd::LinSpaced(m, 1.0, -2.0);
  Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(n, n);
  {
    std::vector<ConstVectorRef> refs(at.begin(), at.end());
    term->AddHessian(refs, w, hessian);
  }
  Index col = 0;
  const double h = 1e-6;
  for (size_t b = 0; b < at.size(); ++b) {
    for (Index i = 0; i < at[b].size(); ++i, ++col) {
      at[b][i] = blocks[b][i] + h;
      evaluate(&plus, &j_plus);
      at[b][i] = blocks[b][i] - h;
      evaluate(&minus, &j_minus);
      at[b][i] = blocks[b][i];
      EXPECT_LT((jacobian.col(col) - (plus - minus) / (2 * h)).norm(),
                tolerance)
          << "column " << col;
      const Eigen::VectorXd second =
          (j_plus - j_minus).transpose() * w / (2 * h);
      EXPECT_LT((hessian.col(col) - second).tail(n - col).norm(), tolerance)
          << "Hessian column " << col;
    }
  }
  EXPECT_EQ(
      Eigen::MatrixXd(hessian.triangularView<Eigen::StrictlyUpper>()).norm(),
      0.0);
}

TEST(AutodiffTest, ElementaryFunctions) {
  auto f = [](auto&& x, auto&& out) {
    using std::abs, std::sqrt, std::exp, std::log, std::sin, std::cos, std::tan,
        std::asin, std::acos, std::atan, std::sinh, std::cosh, std::tanh,
        std::cbrt, std::expm1, std::log1p, std::exp2, std::log2, std::log10,
        std::erf, std::erfc, std::atan2, std::hypot, std::pow, std::fmax,
        std::fmin;
    const auto a = x[0] * x[1];
    const auto b = x[0] - 0.3 * x[1] * x[1];
    Index i = 0;
    out[i++] = abs(-a) + abs(b);
    out[i++] = sqrt(a) * cbrt(b);
    out[i++] = exp(a) - expm1(b) + exp2(a);
    out[i++] = log(a) + log1p(b) + log2(a) - log10(a);
    out[i++] = sin(a) * cos(b);
    out[i++] = tan(a) / cos(b);
    out[i++] = asin(a) + acos(0.5 * b);
    out[i++] = atan(a) * tanh(b);
    out[i++] = sinh(a) - cosh(b) * 2.0;
    out[i++] = erf(a) + erfc(b);
    out[i++] = atan2(a, b) + atan2(-b, a);
    out[i++] = hypot(a, b);
    out[i++] = pow(a, 2.5) + pow(a, b) + pow(3.0, b);
    out[i++] = fmax(a, b) - fmin(a, b) + fmax(a, x[1] * 100.0);
    out[i++] = 1.0 / a + a / b + a / 3.0 + (2.0 - b) + (b - 2.0) - (-a);
    auto c = a;
    c += b;
    c *= a;
    c -= 0.5;
    c /= b;
    c *= 2.0;
    out[i++] = a < b ? a : c;
    // out[16] is left at zero.
  };
  Check(Autodiff(17, f), {Eigen::Vector2d(0.8, 0.6)}, 3e-7);
}

TEST(AutodiffTest, PowersAtZero) {
  auto f = [](auto&& x, auto&& out) {
    using std::pow;
    out[0] = pow(x[0], 2.0);
    // Not pow(x, 0.0), whose derivative at 0 is NaN in ceres::Jet.
    out[1] = pow(x[0], 3.0) + pow(x[0], 1.0);
    out[2] = pow(x[1], 2.0) + pow(x[1], 3.0);
  };
  Check(Autodiff(3, f), {Eigen::Vector2d(0.0, -1.5)});
}

TEST(AutodiffTest, ConstantsAreAdded) {
  auto f = [](auto&& x, auto&& out) {
    out[0] += 1.0;
    out[1] = x[0] * x[1];
    out[1] += 2.0;
  };
  Check(Autodiff(2, f), {Eigen::Vector2d(0.5, -1.5)});
}

TEST(AutodiffTest, ManyBlocksAndEigen) {
  // Rotates a point, with more variables than fit in one pass.
  auto rotate = [](auto&& q, auto&& p, auto&& t, auto&& out) {
    using T = std::decay_t<decltype(out[0])>;
    const Eigen::Quaternion<T> rotation(q[3], q[0], q[1], q[2]);
    const Eigen::Matrix<T, 3, 1> point = p;
    out.head(3) = rotation.normalized() * point + 2.0 * t;
    out[3] = point.dot(t) + t.squaredNorm() / 3.0;
    out[4] = (point - t).norm();
  };
  Check(Autodiff(5, rotate),
        {Eigen::Vector4d(0.1, -0.5, 0.3, 0.8), Eigen::Vector3d(1.0, 2.0, -1.0),
         Eigen::Vector3d(0.4, -0.2, 0.7)});
  const Term term = Autodiff(5, rotate);
  EXPECT_TRUE(term->Accepts(3));
  EXPECT_FALSE(term->Accepts(2));
  EXPECT_FALSE(term->Accepts(9));
}

TEST(AutodiffTest, StageFunctionsWithAndWithoutParameters) {
  auto without = [](auto&& x, auto&& u, auto&& out) {
    out[0] = x[0] * u[0] * x[1];
  };
  auto with = [](auto&& x, auto&& u, auto&& p, auto&& out) {
    out[0] = x[0] * u[0] * x[1] * p[0] * p[0];
  };
  const Eigen::VectorXd x = Eigen::Vector2d(2.0, 3.0);
  const Eigen::VectorXd u = Eigen::VectorXd::Constant(1, 5.0);
  const Eigen::VectorXd p = Eigen::VectorXd::Constant(1, 7.0);
  const StagePoint at{0, x, u, p};
  const Eigen::VectorXd one = Eigen::VectorXd::Ones(1);
  for (bool parameters : {false, true}) {
    const std::shared_ptr<const StageTerm> term =
        parameters ? std::shared_ptr<const StageTerm>(Autodiff(1, with))
                   : std::shared_ptr<const StageTerm>(Autodiff(1, without));
    const double c = parameters ? 49.0 : 1.0;
    Eigen::VectorXd value(1);
    Eigen::MatrixXd jacobian = Eigen::MatrixXd::Constant(1, 4, 9.0);
    MatrixRef ref = jacobian;
    term->Evaluate(at, {}, value, &ref);
    EXPECT_EQ(value[0], 30.0 * c);
    EXPECT_EQ(jacobian.row(0).transpose(),
              Eigen::Vector4d(15.0 * c, 10.0 * c, 6.0 * c,
                              parameters ? 30.0 * 14.0 : 0.0));
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(4, 4);
    term->AddHessian(at, {}, one, hessian);
    EXPECT_EQ(hessian(1, 0), 5.0 * c);
    EXPECT_EQ(hessian(2, 0), 3.0 * c);
    EXPECT_EQ(hessian(3, 3), parameters ? 60.0 : 0.0);
    EXPECT_EQ(hessian(3, 2), parameters ? 6.0 * 14.0 : 0.0);
    EXPECT_EQ(hessian(0, 1), 0.0);
  }
}

}  // namespace
}  // namespace talweg
