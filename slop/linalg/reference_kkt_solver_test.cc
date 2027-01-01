#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>

#include "Eigen/LU"
#include "absl/status/status.h"
#include "gtest/gtest.h"
#include "slop/linalg/kkt.h"

namespace slop {
namespace {

class ReferenceKktSolverTest : public ::testing::Test {
 protected:
  void SetUp() override { std::srand(7); }

  void MakeSystem(Index n, Index m) {
    hessian_ = StoredMatrix::Dense(n, n, /*symmetric=*/true);
    const Eigen::MatrixXd a = Eigen::MatrixXd::Random(n, n);
    hessian_.dense() = a * a.transpose() + Eigen::MatrixXd::Identity(n, n);
    jacobian_ = StoredMatrix::Dense(m, n);
    jacobian_.values().setRandom();
    system_.hessian = &hessian_;
    system_.jacobian = &jacobian_;
    system_.Reset();
  }

  Eigen::VectorXd Solve(const Eigen::VectorXd& rhs) {
    EXPECT_TRUE(solver_->Analyze(system_).ok());
    result_ = solver_->Factor(system_);
    Eigen::MatrixXd solution(rhs.size(), 1);
    quality_ = solver_->Solve(rhs, solution);
    return solution;
  }

  StoredMatrix hessian_;
  StoredMatrix jacobian_;
  KktSystem system_;
  std::unique_ptr<KktSolver> solver_ = MakeReferenceKktSolver();
  FactorResult result_;
  SolveQuality quality_;
};

TEST_F(ReferenceKktSolverTest, SolvesTheDocumentedEquations) {
  MakeSystem(5, 3);
  system_.diagonal = Eigen::VectorXd::LinSpaced(5, 0.0, 2.0);
  system_.kinds = {RowKind::kExact, RowKind::kRegularized,
                   RowKind::kRegularized};
  system_.d << 0.0, 0.1, 1e-14;
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(8);
  const Eigen::VectorXd v = Solve(rhs);
  EXPECT_EQ(result_.status, FactorStatus::kOk);
  EXPECT_TRUE(quality_.accurate);

  Eigen::MatrixXd k = Eigen::MatrixXd::Zero(8, 8);
  k.topLeftCorner(5, 5) = hessian_.ToDense();
  k.topLeftCorner(5, 5).diagonal() += system_.diagonal;
  k.bottomLeftCorner(3, 5) = jacobian_.ToDense();
  k.topRightCorner(5, 3) = jacobian_.ToDense().transpose();
  k(6, 6) = -0.1;
  k(7, 7) = -1e-14;
  EXPECT_LT((v - k.fullPivLu().solve(rhs)).norm(), 1e-9);
  EXPECT_EQ(result_.inertia->positive, 5);
  EXPECT_EQ(result_.inertia->negative, 3);
}

TEST_F(ReferenceKktSolverTest, PinnedVariablesTakeTheirRightHandSide) {
  MakeSystem(5, 2);
  system_.pinned = {0, 1, 0, 0, 1};
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(7);
  const Eigen::VectorXd v = Solve(rhs);
  EXPECT_EQ(result_.status, FactorStatus::kOk);
  EXPECT_DOUBLE_EQ(v[1], rhs[1]);
  EXPECT_DOUBLE_EQ(v[4], rhs[4]);

  // The same as removing the variables and moving them to the right.
  const std::vector<Index> free = {0, 2, 3};
  const Eigen::MatrixXd h = hessian_.ToDense();
  const Eigen::MatrixXd j = jacobian_.ToDense();
  Eigen::MatrixXd k = Eigen::MatrixXd::Zero(5, 5);
  k.topLeftCorner(3, 3) = h(free, free);
  k.bottomLeftCorner(2, 3) = j(Eigen::seqN(0, 2), free);
  k.topRightCorner(3, 2) = k.bottomLeftCorner(2, 3).transpose();
  Eigen::VectorXd b(5);
  b.head(3) = rhs(free) - h(free, 1) * rhs[1] - h(free, 4) * rhs[4];
  b.tail(2) = rhs.tail(2) - j.col(1) * rhs[1] - j.col(4) * rhs[4];
  const Eigen::VectorXd expected = k.fullPivLu().solve(b);
  EXPECT_LT((v(free) - expected.head(3)).norm(), 1e-10);
  EXPECT_LT((v.tail(2) - expected.tail(2)).norm(), 1e-10);
}

TEST_F(ReferenceKktSolverTest, InactiveRowsTakeTheirMultiplier) {
  MakeSystem(4, 2);
  system_.kinds[0] = RowKind::kInactive;
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(6);
  const Eigen::VectorXd v = Solve(rhs);
  EXPECT_EQ(result_.status, FactorStatus::kOk);
  EXPECT_DOUBLE_EQ(v[4], rhs[4]);
  // The multiplier still acts on the first block.
  const Eigen::MatrixXd j = jacobian_.ToDense();
  const Eigen::VectorXd first =
      hessian_.ToDense() * v.head(4) + j.transpose() * v.tail(2) - rhs.head(4);
  EXPECT_LT(first.norm(), 1e-10);
  EXPECT_NEAR(j.row(1).dot(v.head(4)), rhs[5], 1e-10);
}

TEST_F(ReferenceKktSolverTest, ReportsWrongInertia) {
  MakeSystem(4, 1);
  hessian_.dense().diagonal().array() -= 100.0;
  EXPECT_EQ(solver_->Factor(system_).status, FactorStatus::kWrongInertia);
  system_.diagonal.setConstant(200.0);
  EXPECT_EQ(solver_->Factor(system_).status, FactorStatus::kOk);
}

TEST_F(ReferenceKktSolverTest, NegativeCurvatureAcrossExactRowsIsFine) {
  MakeSystem(2, 1);
  hessian_.dense() << 1.0, 0.0, 0.0, -5.0;
  jacobian_.dense() << 0.0, 1.0;
  EXPECT_EQ(solver_->Factor(system_).status, FactorStatus::kOk);
}

TEST_F(ReferenceKktSolverTest, DependentRows) {
  MakeSystem(4, 3);
  jacobian_.dense().row(2) = jacobian_.dense().row(0);
  Eigen::VectorXd rhs = Eigen::VectorXd::Random(7);
  rhs[6] = rhs[4];
  EXPECT_EQ(solver_->Factor(system_).status, FactorStatus::kSingular);

  // Consistent rows: refinement removes the regularization.
  system_.dual_regularization = 1e-8;
  const Eigen::VectorXd v = Solve(rhs);
  EXPECT_EQ(result_.status, FactorStatus::kOk);
  EXPECT_TRUE(quality_.accurate);
  EXPECT_LT((jacobian_.ToDense() * v.head(4) - rhs.tail(3)).norm(), 1e-9);

  // Contradicting rows: it cannot.
  rhs[6] += 1.0;
  Solve(rhs);
  EXPECT_FALSE(quality_.accurate);
}

TEST_F(ReferenceKktSolverTest, BadlyScaledBarrierSystem) {
  MakeSystem(4, 2);
  system_.diagonal << 1e12, 0.0, 1e-12, 1e8;
  system_.kinds.assign(2, RowKind::kRegularized);
  system_.d << 1e-13, 1e10;
  Solve(Eigen::VectorXd::Random(6));
  EXPECT_EQ(result_.status, FactorStatus::kOk);
  EXPECT_TRUE(quality_.accurate);
}

// Solves exactly, then adds the same error to one entry every time. Its better
// factors can be worse.
class PerturbedSolver final : public KktSolver {
 public:
  PerturbedSolver(Eigen::MatrixXd k, Index entry, double error,
                  double improved_error = 0.0)
      : lu_(k), entry_(entry), first_(error), improved_(improved_error) {}
  absl::Status Analyze(const KktSystem&) override { return absl::OkStatus(); }

 protected:
  FactorResult DoFactor(const KktSystem&) override {
    error_ = first_;
    return {FactorStatus::kOk, std::nullopt};
  }
  bool ImproveFactors(const KktSystem&) override {
    if (improved_ == 0.0) return false;
    error_ = improved_;
    return true;
  }
  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    rhs = lu_.solve(rhs).eval();
    rhs.row(entry_).array() += error_;
  }

 private:
  Eigen::FullPivLU<Eigen::MatrixXd> lu_;
  Index entry_;
  double first_;
  double improved_;
  double error_ = 0.0;
};

// A slack far from its bound has a huge D and right-hand side. It must not hide
// an error of ordinary size in the other rows.
TEST_F(ReferenceKktSolverTest, HugeRowsDoNotHideErrors) {
  MakeSystem(3, 2);
  hessian_.dense().setIdentity();
  jacobian_.dense() << 1.0, 0.0, 0.0,  //
      0.0, 1.0, 1.0;
  system_.kinds = {RowKind::kExact, RowKind::kRegularized};
  system_.d << 0.0, 1e12;
  Eigen::VectorXd rhs(5);
  rhs << 1.0, -1.0, 0.5, 2.0, 1e12;
  Eigen::MatrixXd k = Eigen::MatrixXd::Zero(5, 5);
  k.topLeftCorner(3, 3).setIdentity();
  k.bottomLeftCorner(2, 3) = jacobian_.ToDense();
  k.topRightCorner(3, 2) = jacobian_.ToDense().transpose();
  k(4, 4) = -1e12;

  Eigen::MatrixXd v(5, 1);
  PerturbedSolver exact(k, 0, 0.0);
  exact.Factor(system_);
  EXPECT_TRUE(exact.Solve(rhs, v).accurate);
  for (Index entry : {0, 1, 3}) {  // Breaks the exact row, or the first block.
    PerturbedSolver perturbed(k, entry, 1.0);
    perturbed.Factor(system_);
    const SolveQuality quality = perturbed.Solve(rhs, v);
    EXPECT_FALSE(quality.accurate) << entry;
    EXPECT_GT(quality.error, 0.05) << entry;
    // Dividing by the largest right-hand side would have accepted it.
    Eigen::VectorXd residual(5);
    system_.Residual(rhs, v.col(0), residual);
    EXPECT_LT(residual.lpNorm<Eigen::Infinity>(),
              1e-10 * rhs.lpNorm<Eigen::Infinity>());
  }
}

// Also if refinement ends with a solution that is worse and dropped.
TEST_F(ReferenceKktSolverTest, ProductsBelongToTheSolution) {
  MakeSystem(4, 2);
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(6);
  Eigen::MatrixXd k = Eigen::MatrixXd::Zero(6, 6);
  k.topLeftCorner(4, 4) = hessian_.ToDense();
  k.topLeftCorner(4, 4).diagonal() += system_.diagonal;
  k.bottomLeftCorner(2, 4) = jacobian_.ToDense();
  k.topRightCorner(4, 2) = jacobian_.ToDense().transpose();
  for (const double error : {0.0, 1e-3, 1.0}) {
    SCOPED_TRACE(error);
    PerturbedSolver solver(k, 1, error);
    solver.Factor(system_);
    Eigen::MatrixXd v(6, 1);
    KktProducts products;
    EXPECT_EQ(solver.Solve(rhs, v, &products).accurate, error == 0.0);
    const Eigen::VectorXd dx = v.col(0).head(4);
    EXPECT_LT((products.hessian_dx - hessian_.ToDense() * dx).norm(), 1e-13);
    EXPECT_LT((products.jacobian_dx - jacobian_.ToDense() * dx).norm(), 1e-13);
  }
  system_.hessian = nullptr;
  system_.diagonal.setOnes();
  solver_->Factor(system_);
  Eigen::MatrixXd v(6, 1);
  KktProducts products;
  solver_->Solve(rhs, v, &products);
  EXPECT_EQ(products.hessian_dx, Eigen::VectorXd::Zero(4));
}

// If better factors turn out worse, neither the solution nor later ones use
// them.
TEST_F(ReferenceKktSolverTest, WorseFactorsAreNotKept) {
  MakeSystem(4, 0);
  const Eigen::MatrixXd k =
      hessian_.ToDense() + Eigen::MatrixXd(system_.diagonal.asDiagonal());
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(4);
  Eigen::MatrixXd first(4, 1), second(4, 1);
  PerturbedSolver solver(k, 1, 1e-3, 1.0);
  solver.Factor(system_);
  const SolveQuality quality = solver.Solve(rhs, first);
  EXPECT_EQ(solver.Solve(rhs, second).error, quality.error);
  EXPECT_EQ(first, second);
  EXPECT_LT((k * first - rhs).norm(), 0.1);
}

TEST_F(ReferenceKktSolverTest, LowRankUpdate) {
  MakeSystem(5, 2);
  const LowRankUpdate update{.u = Eigen::MatrixXd::Random(5, 2),
                             .sigma = Eigen::Vector2d(3.0, -0.05)};
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(7);
  system_.low_rank = &update;
  const Eigen::VectorXd v = Solve(rhs);
  const Eigen::MatrixXd sum =
      hessian_.ToDense() +
      update.u * update.sigma.asDiagonal() * update.u.transpose();
  hessian_.dense() = sum;
  system_.low_rank = nullptr;
  EXPECT_LT((v - Solve(rhs)).norm(), 1e-9);
}

TEST_F(ReferenceKktSolverTest, SeveralRightHandSidesWithoutHessian) {
  MakeSystem(4, 2);
  system_.hessian = nullptr;
  system_.diagonal.setOnes();
  EXPECT_EQ(solver_->Factor(system_).status, FactorStatus::kOk);
  const Eigen::MatrixXd rhs = Eigen::MatrixXd::Random(6, 3);
  Eigen::MatrixXd v(6, 3);
  EXPECT_TRUE(solver_->Solve(rhs, v).accurate);
  for (Index c = 0; c < 3; ++c) {
    Eigen::VectorXd residual(6);
    system_.Residual(rhs.col(c), v.col(c), residual);
    EXPECT_LT(residual.norm(), 1e-12);
  }
}

// The same system in every layout.
TEST_F(ReferenceKktSolverTest, LayoutsAgree) {
  const OcpLayout layout{.num_initial_rows = 2,
                         .num_parameters = 1,
                         .stages = {{2, 1, 1, 0}, {2, 1, 0, 0}, {2, 0, 1, 0}}};
  const auto ocp = std::make_shared<OcpOffsets>(layout);
  StoredMatrix hessian = StoredMatrix::OcpHessian(ocp);
  StoredMatrix jacobian = StoredMatrix::OcpJacobian(ocp);
  jacobian.values().setRandom();
  jacobian.initial().setIdentity();
  for (Index k = 0; k < 3; ++k) {
    const Index n = hessian.stage(k).rows();
    const Eigen::MatrixXd a = Eigen::MatrixXd::Random(n, n);
    hessian.stage(k) = a * a.transpose() + Eigen::MatrixXd::Identity(n, n);
    jacobian.next_state(k).setIdentity();
    jacobian.next_state(k) *= -1.0;
  }
  const Index n = ocp->num_steps;
  const Index m = ocp->num_rows;
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(n + m);
  system_.hessian = &hessian;
  system_.jacobian = &jacobian;
  system_.Reset();
  const Eigen::VectorXd from_ocp = Solve(rhs);
  EXPECT_TRUE(quality_.accurate);

  hessian_ = StoredMatrix::Dense(n, n, /*symmetric=*/true);
  hessian_.dense() = hessian.ToDense();
  jacobian_ = StoredMatrix::Dense(m, n);
  jacobian_.dense() = jacobian.ToDense();
  system_.hessian = &hessian_;
  system_.jacobian = &jacobian_;
  EXPECT_LT((from_ocp - Solve(rhs)).norm(), 1e-9);

  SparsityPattern lower;
  for (Index j = 0; j < n; ++j) {
    for (Index i = j; i < n; ++i) lower.nonzeros.emplace_back(i, j);
  }
  StoredMatrix sparse = StoredMatrix::Sparse(n, n, lower, /*symmetric=*/true);
  for (const auto& [i, j] : lower.nonzeros) {
    sparse.ref()(i, j) = hessian_.ToDense()(i, j);
  }
  system_.hessian = &sparse;
  EXPECT_LT((from_ocp - Solve(rhs)).norm(), 1e-9);
}

}  // namespace
}  // namespace slop
