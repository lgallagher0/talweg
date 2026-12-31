#include "talweg/solver/subproblem_io.h"

#include <fstream>
#include <memory>
#include <string>

#include "gtest/gtest.h"
#include "talweg/solver/observer.h"

namespace talweg {
namespace {

std::string TempPath(const std::string& name) {
  return ::testing::TempDir() + "/subproblem_io_" + name;
}

void FillRandom(StoredMatrix* m) {
  m->values() = Eigen::VectorXd::Random(m->values().size());
}

void ExpectSameKkt(const KktSystem& a, const KktSystem& b) {
  EXPECT_EQ(a.jacobian->ToDense(), b.jacobian->ToDense());
  EXPECT_EQ(a.jacobian->is_ocp(), b.jacobian->is_ocp());
  EXPECT_EQ(a.jacobian->is_dense(), b.jacobian->is_dense());
  ASSERT_EQ(a.hessian == nullptr, b.hessian == nullptr);
  if (a.hessian != nullptr) {
    EXPECT_EQ(a.hessian->ToDense(), b.hessian->ToDense());
  }
  ASSERT_EQ(a.low_rank == nullptr, b.low_rank == nullptr);
  if (a.low_rank != nullptr) {
    EXPECT_EQ(a.low_rank->u, b.low_rank->u);
    EXPECT_EQ(a.low_rank->sigma, b.low_rank->sigma);
  }
  EXPECT_EQ(a.diagonal, b.diagonal);
  EXPECT_EQ(a.pinned, b.pinned);
  EXPECT_EQ(a.kinds, b.kinds);
  EXPECT_EQ(a.d, b.d);
  EXPECT_EQ(a.dual_regularization, b.dual_regularization);
}

void ExpectKktRoundTrip(StoredMatrix hessian, StoredMatrix jacobian,
                        bool with_low_rank) {
  FillRandom(&hessian);
  FillRandom(&jacobian);
  const Index n = jacobian.cols();
  const Index m = jacobian.rows();
  LowRankUpdate low_rank{Eigen::MatrixXd::Random(n, 2),
                         Eigen::Vector2d(1.0, -0.1)};
  KktSystem kkt;
  kkt.hessian = with_low_rank ? nullptr : &hessian;
  kkt.jacobian = &jacobian;
  if (with_low_rank) kkt.low_rank = &low_rank;
  kkt.Reset();
  kkt.diagonal.setRandom();
  kkt.pinned.assign(n, 0);
  kkt.pinned[0] = 1;
  kkt.kinds[0] = RowKind::kInactive;
  kkt.kinds[1] = RowKind::kRegularized;
  kkt.d[1] = 1.0 / 3.0;
  kkt.dual_regularization = 1e-8;
  const Eigen::VectorXd rhs = Eigen::VectorXd::Random(n + m);
  const std::string path = TempPath("kkt.txt");
  ASSERT_TRUE(SubproblemView({.kkt = &kkt, .rhs = &rhs}).Write(path).ok());
  const auto saved = ReadSubproblem(path);
  ASSERT_TRUE(saved.ok()) << saved.status();
  ASSERT_TRUE((*saved)->kkt.has_value());
  EXPECT_FALSE((*saved)->qp.has_value());
  ExpectSameKkt(kkt, *(*saved)->kkt);
  EXPECT_EQ((*saved)->rhs, rhs);
}

TEST(SubproblemIoTest, KktSystemsRoundTripInEveryLayout) {
  ExpectKktRoundTrip(StoredMatrix::Dense(3, 3, true), StoredMatrix::Dense(2, 3),
                     false);
  ExpectKktRoundTrip(StoredMatrix::Dense(3, 3, true), StoredMatrix::Dense(2, 3),
                     true);
  // The order of the entries is not that of the columns, and one is repeated.
  ExpectKktRoundTrip(
      StoredMatrix::Sparse(3, 3, {{{2, 2}, {0, 0}, {2, 0}, {0, 0}}}, true),
      StoredMatrix::Sparse(2, 3, {{{1, 2}, {0, 1}}}), false);
  const auto ocp = std::make_shared<OcpOffsets>(
      OcpLayout{.num_initial_rows = 2,
                .num_parameters = 1,
                .stages = {{2, 1, 1, 0}, {2, 1, 0, 0}, {2, 0, 2, 0}}});
  ExpectKktRoundTrip(StoredMatrix::OcpHessian(ocp),
                     StoredMatrix::OcpJacobian(ocp), false);
}

TEST(SubproblemIoTest, QpsRoundTripWithInfiniteBounds) {
  StoredMatrix a = StoredMatrix::Dense(1, 2);
  FillRandom(&a);
  QpProblem qp;
  qp.a = &a;
  qp.diagonal = qp.gradient = Eigen::Vector2d(0.1, 1e-17);
  qp.row_lower = Eigen::VectorXd::Constant(1, -kInfinity);
  qp.row_upper = Eigen::VectorXd::Constant(1, 2.0);
  qp.row_weight = Eigen::VectorXd::Constant(1, 3.0);
  qp.lower = Eigen::Vector2d(-kInfinity, 0.0);
  qp.upper = Eigen::Vector2d(1.0, kInfinity);
  const std::string path = TempPath("qp.txt");
  ASSERT_TRUE(SubproblemView({.qp = &qp}).Write(path).ok());
  const auto saved = ReadSubproblem(path);
  ASSERT_TRUE(saved.ok()) << saved.status();
  const QpProblem& back = *(*saved)->qp;
  EXPECT_EQ(back.hessian, nullptr);
  EXPECT_EQ(back.a->ToDense(), a.ToDense());
  EXPECT_EQ(back.gradient, qp.gradient);
  EXPECT_EQ(back.row_lower, qp.row_lower);
  EXPECT_EQ(back.row_weight, qp.row_weight);
  EXPECT_EQ(back.lower, qp.lower);
  EXPECT_EQ(back.upper, qp.upper);
}

TEST(SubproblemIoTest, DamagedFilesAreErrors) {
  EXPECT_FALSE(ReadSubproblem(TempPath("missing.txt")).ok());
  const std::string path = TempPath("damaged.txt");
  for (const char* text :
       {"", "talweg-subproblem 2 kkt\nhessian none\njacobian dense 0 9 9",
        "talweg-subproblem 2 kkt\nhessian dense 1 1e8 1e8 values 0"}) {
    std::ofstream(path) << text;
    EXPECT_FALSE(ReadSubproblem(path).ok()) << text;
  }
}

TEST(SubproblemIoTest, AnUnwritablePathIsAnError) {
  StoredMatrix a = StoredMatrix::Dense(0, 1);
  KktSystem kkt;
  kkt.jacobian = &a;
  kkt.Reset();
  const Eigen::VectorXd rhs = Eigen::VectorXd::Zero(1);
  EXPECT_FALSE(
      SubproblemView({.kkt = &kkt, .rhs = &rhs}).Write("/nowhere/x").ok());
}

}  // namespace
}  // namespace talweg
