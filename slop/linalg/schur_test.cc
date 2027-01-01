#include <algorithm>
#include <cmath>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_format.h"
#include "gtest/gtest.h"
#include "slop/core/random_test_util.h"
#include "slop/core/thread_pool.h"
#include "slop/linalg/backends.h"
#include "slop/linalg/elimination_plan.h"
#include "slop/linalg/kkt.h"
#include "slop/linalg/kkt_test_util.h"

namespace slop {
namespace {

struct BundleOptions {
  int num_cameras = 4;
  int camera_size = 6;
  int num_points = 12;
  int point_size = 3;
  int window = 4;     // Cameras that may see a point, next to each other.
  int num_rows = 12;  // Of each of the four kinds.
  bool exact_rows = true;
  double penalty = 1.0;  // D is around 1 / penalty.
  double damping = 1e-3;
  double pinned_share = 0.0;
  double inactive_share = 0.0;
  bool indefinite = false;
  bool is_free = false;  // Moving everything changes nothing but by damping.
};

// The system of a bundle adjustment, with rows on a camera, on a point, on a
// camera and a point, and on two points.
std::unique_ptr<TestSystem> MakeBundle(const BundleOptions& o,
                                       std::mt19937& random) {
  Normal normal;
  UniformReal uniform(0.0, 1.0);
  const auto pick = [&](int count) {
    return static_cast<int>(uniform(random) * count) % count;
  };
  auto test = std::make_unique<TestSystem>();
  // Points come first and last, so that both orders occur.
  std::vector<Index> camera(o.num_cameras), point(o.num_points);
  Index n = 0;
  for (int p = 0; p < o.num_points; ++p) {
    if (p == o.num_points / 2) {
      for (Index& c : camera) {
        c = n;
        n += o.camera_size;
      }
    }
    point[p] = n;
    n += o.point_size;
  }

  SparsityPattern hessian, jacobian;
  std::vector<double> h, j;
  // Adds J' J for a random J on two blocks.
  const auto add = [&](Index a, int size_a, Index b, int size_b) {
    std::vector<Index> on;
    for (int i = 0; i < size_a; ++i) on.push_back(a + i);
    for (int i = 0; i < size_b; ++i) on.push_back(b + i);
    Eigen::MatrixXd jac(2, on.size());
    for (double& v : jac.reshaped()) v = normal(random);
    if (o.is_free) jac.middleCols(size_a, size_a) = -jac.leftCols(size_a);
    const Eigen::MatrixXd product = jac.transpose() * jac;
    for (size_t c = 0; c < on.size(); ++c) {
      for (size_t r = 0; r < on.size(); ++r) {
        if (on[r] < on[c]) continue;
        hessian.nonzeros.emplace_back(on[r], on[c]);
        h.push_back(product(r, c));
      }
    }
  };
  for (int p = 0; p < o.num_points; ++p) {
    const int first = pick(std::max(1, o.num_cameras - o.window + 1));
    for (int c = first; c < std::min(o.num_cameras, first + o.window); ++c) {
      if (c < first + 2 || uniform(random) < 0.7) {
        add(point[p], o.point_size, camera[c], o.camera_size);
      }
    }
  }
  Index m = 0;
  const auto add_row = [&](std::vector<std::pair<Index, int>> blocks) {
    if (o.is_free && blocks.size() == 1) return;
    std::vector<double> first;
    for (const auto& [start, size] : blocks) {
      for (int k = 0; k < size; ++k) {
        jacobian.nonzeros.emplace_back(m, start + k);
        const bool balances = o.is_free && start != blocks[0].first &&
                              k < static_cast<int>(first.size());
        j.push_back(balances ? -first[k] : normal(random));
        if (start == blocks[0].first) first.push_back(j.back());
      }
    }
    ++m;
  };
  for (int k = 0; k < o.num_rows; ++k) {
    const Index c = camera[pick(o.num_cameras)];
    const int p = pick(o.num_points);
    // Two points in a row, so that the constraints form chains.
    const int q = (p + 1) % o.num_points;
    if (k % 3 == 0) add_row({{c, o.camera_size}});
    if (k % 3 == 1) add_row({{point[p], o.point_size}});
    add_row({{point[p], o.point_size}, {c, o.camera_size}});
    if (k % 2 == 0 && q != p) {
      add_row({{point[p], o.point_size}, {point[q], o.point_size}});
    }
  }
  test->hessian = StoredMatrix::Sparse(n, n, hessian, /*symmetric=*/true);
  std::copy(h.begin(), h.end(), test->hessian.values().begin());
  test->jacobian = StoredMatrix::Sparse(m, n, jacobian);
  std::copy(j.begin(), j.end(), test->jacobian.values().begin());

  KktSystem& system = test->system;
  system.hessian = &test->hessian;
  system.jacobian = &test->jacobian;
  system.Reset();
  system.diagonal.setConstant(o.damping);
  if (o.indefinite) {
    for (double& d : system.diagonal) d -= uniform(random) < 0.1 ? 3.0 : 0.0;
  }
  if (o.pinned_share > 0.0) {
    system.pinned.assign(n, 0);
    for (auto& pinned : system.pinned) {
      pinned = uniform(random) < o.pinned_share;
    }
  }
  int num_exact = 0;
  for (Index i = 0; i < m; ++i) {
    if (o.exact_rows && uniform(random) < 0.4 && num_exact < 8) {
      ++num_exact;
    } else {
      system.kinds[i] = RowKind::kRegularized;
      system.d[i] = std::pow(10.0, normal(random)) / o.penalty;
    }
    if (uniform(random) < o.inactive_share) {
      system.kinds[i] = RowKind::kInactive;
      system.d[i] = std::nan("");  // Ignored.
    }
  }
  test->rhs.resize(n + m);
  for (double& v : test->rhs) v = normal(random);
  return test;
}

BundleOptions RandomOptions(int i) {
  BundleOptions o;
  o.num_cameras = 1 + i % 5;
  o.camera_size = i % 3 == 0 ? 9 : i % 3 == 1 ? 6 : 7;
  o.num_points = 1 + i % 13;
  o.point_size = i % 7 == 0 ? 2 : i % 7 == 1 ? 1 : 3;
  o.num_rows = i % 4 == 0 ? 0 : i % 11;
  o.exact_rows = i % 2 == 0;
  o.penalty = std::pow(10.0, i % 5 * 2);
  o.damping = std::pow(10.0, -(i % 4));
  o.pinned_share = i % 5 == 0 ? 0.15 : 0.0;
  o.inactive_share = i % 3 == 0 ? 0.3 : 0.0;
  return o;
}

// Compares with the true inertia and the reference solution. Returns the
// status, or nothing if the system is too close to singular to tell.
std::optional<FactorStatus> ExpectRight(KktSolver& solver,
                                        const TestSystem& test,
                                        bool analyze = true) {
  const KktSystem& system = test.system;
  if (analyze) {
    EXPECT_TRUE(solver.Analyze(system).ok());
  }
  const FactorResult result = solver.Factor(system);
  if (InertiaMargin(system) < 1e-10) return std::nullopt;
  const Inertia want = TrueInertia(system);
  const FactorStatus status =
      ClassifyInertia(want, system.num_steps(), system.num_rows());
  if (!result.inertia.has_value() && status != FactorStatus::kOk) {
    EXPECT_NE(result.status, FactorStatus::kOk);
    return status;
  }
  EXPECT_EQ(result.status, status);
  if (result.inertia.has_value()) {
    EXPECT_EQ(result.inertia->positive, want.positive);
    EXPECT_EQ(result.inertia->negative, want.negative);
  }
  if (result.status != FactorStatus::kOk) return result.status;
  const auto reference = MakeReferenceKktSolver();
  reference->Factor(system);
  Eigen::MatrixXd v(test.rhs.size(), 1), expected = v;
  EXPECT_TRUE(reference->Solve(test.rhs, expected).accurate);
  const SolveQuality quality = solver.Solve(test.rhs, v);
  EXPECT_TRUE(quality.accurate) << quality.error;
  EXPECT_LE(quality.refinements, 3);
  // Solvers accept residuals of 1e-10, which say less about the solution the
  // smaller the margin is.
  const double tolerance = std::max(1e-6, 1e-10 / InertiaMargin(system));
  EXPECT_LT((v - expected).norm(), tolerance * expected.norm());
  return result.status;
}

TEST(SchurTest, MatchesTheReferenceOnBundles) {
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  std::mt19937 random = SeededRandom(1);
  int ok = 0;
  for (int i = 0; i < 300; ++i) {
    SCOPED_TRACE(i);
    const auto test = MakeBundle(RandomOptions(i), random);
    ok += ExpectRight(*solver, *test) == FactorStatus::kOk;
  }
  EXPECT_GT(ok, 200);
}

TEST(SchurTest, ReportsNegativeCurvature) {
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  std::mt19937 random = SeededRandom(2);
  int wrong = 0;
  for (int i = 0; i < 100; ++i) {
    SCOPED_TRACE(i);
    BundleOptions options = RandomOptions(i);
    options.indefinite = true;
    const auto test = MakeBundle(options, random);
    wrong += ExpectRight(*solver, *test) == FactorStatus::kWrongInertia;
  }
  EXPECT_GT(wrong, 40);
}

// Small random systems without any structure to exploit.
TEST(SchurTest, MatchesTheTrueInertiaOnTheCollection) {
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  int tests = 0;
  for (bool exact_rows : {true, false}) {
    for (const auto& test : MakeTestCollection(5, false, exact_rows)) {
      SCOPED_TRACE(test->name);
      const KktSystem& system = test->system;
      if (InertiaMargin(system) < 1e-10) continue;
      ++tests;
      ASSERT_TRUE(solver->Analyze(system).ok());
      const FactorResult result = solver->Factor(system);
      const FactorStatus want = ClassifyInertia(
          TrueInertia(system), system.num_steps(), system.num_rows());
      // Without an inertia, all it says is that the matrix is not right.
      if (!result.inertia.has_value() && want != FactorStatus::kOk) {
        EXPECT_NE(result.status, FactorStatus::kOk);
      } else {
        EXPECT_EQ(result.status, want);
      }
    }
  }
  EXPECT_GT(tests, 200);
}

TEST(SchurTest, DoesNotDependOnUnits) {
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  const auto reference = MakeReferenceKktSolver();
  std::mt19937 random = SeededRandom(3);
  int tests = 0, very_sensitive = 0;
  for (int i = 0; i < 300; ++i) {
    SCOPED_TRACE(i);
    BundleOptions options = RandomOptions(i);
    options.indefinite = i % 6 == 0;
    const auto test = MakeBundle(options, random);
    if (InertiaMargin(test->system) < 1e-8) continue;
    const RescaledSystem other = Rescale(*test, 1 + i % 5, random);
    Eigen::MatrixXd v(test->rhs.size(), 1), w = v;
    ASSERT_TRUE(solver->Analyze(test->system).ok());
    const FactorStatus status = solver->Factor(test->system).status;
    if (status == FactorStatus::kOk) solver->Solve(test->rhs, v);
    ASSERT_TRUE(solver->Analyze(other.test->system).ok());
    EXPECT_EQ(solver->Factor(other.test->system).status, status);
    if (status != FactorStatus::kOk) continue;
    solver->Solve(other.test->rhs, w);
    w = other.factors.asDiagonal() * w;
    // Solvers accept residuals of 1e-10, about 1e5 times those of the
    // reference. What the reference loses between the units shows how much they
    // matter.
    Eigen::MatrixXd x = v, y = v;
    ASSERT_EQ(reference->Factor(test->system).status, FactorStatus::kOk);
    reference->Solve(test->rhs, x);
    ASSERT_EQ(reference->Factor(other.test->system).status, FactorStatus::kOk);
    reference->Solve(other.test->rhs, y);
    const double loss = (x - other.factors.asDiagonal() * y).norm() / x.norm();
    EXPECT_LT((v - w).norm(), (1e-5 + 1e4 * loss) * v.norm());
    very_sensitive += loss > 1e-9;
    ++tests;
  }
  EXPECT_GT(tests, 150);
  EXPECT_LT(very_sensitive, tests / 20);
}

// Large enough for a sparse reduced system.
TEST(SchurTest, MatchesMumpsOnALongStreet) {
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  const auto mumps = *MakeLdl(LdlBackend::kMumps);
  std::mt19937 random = SeededRandom(4);
  for (int num_rows : {0, 60}) {
    const auto test = MakeBundle({.num_cameras = 120,
                                  .num_points = 1000,
                                  .window = 5,
                                  .num_rows = num_rows,
                                  .penalty = 1e4,
                                  .pinned_share = 0.01,
                                  .inactive_share = 0.1},
                                 random);
    Eigen::MatrixXd v(test->rhs.size(), 1), expected = v;
    for (KktSolver* s : {solver.get(), mumps.get()}) {
      ASSERT_TRUE(s->Analyze(test->system).ok());
      ASSERT_EQ(s->Factor(test->system).status, FactorStatus::kOk);
      EXPECT_TRUE(
          s->Solve(test->rhs, s == mumps.get() ? expected : v).accurate);
    }
    EXPECT_LT((v - expected).norm(), 1e-7 * expected.norm());
  }
}

// To the last bit, with rows of every kind: a sparse reduced system, and a
// dense one with batches so large that threads share them.
TEST(SchurTest, ThreadsDoNotChangeResults) {
  std::mt19937 random = SeededRandom(9);
  const BundleOptions street{.num_cameras = 120,
                             .camera_size = 9,
                             .num_points = 2000,
                             .window = 6,
                             .num_rows = 60,
                             .penalty = 1e3,
                             .pinned_share = 0.01,
                             .inactive_share = 0.1};
  BundleOptions ring = street;
  ring.num_cameras = ring.window = 60;
  ring.num_points = 400;
  for (const BundleOptions& options : {street, ring}) {
    for (const int num_rows : {0, 60}) {
      BundleOptions o = options;
      o.num_rows = num_rows;
      const auto test = MakeBundle(o, random);
      Eigen::MatrixXd first;
      for (const int threads : {1, 2, 3, 8}) {
        SCOPED_TRACE(absl::StrFormat("%d cameras, %d rows, %d threads",
                                     o.num_cameras, num_rows, threads));
        ThreadPool pool(threads);
        const auto solver = *MakeCholesky(CholeskyBackend::kSchur,
                                          threads == 1 ? nullptr : &pool);
        ASSERT_TRUE(solver->Analyze(test->system).ok());
        for (int repeat = 0; repeat < 2; ++repeat) {
          ASSERT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
          Eigen::MatrixXd v(test->rhs.size(), 1);
          EXPECT_TRUE(solver->Solve(test->rhs, v).accurate);
          if (first.size() == 0) first = v;
          EXPECT_TRUE(v == first);
        }
      }
    }
  }
}

TEST(SchurTest, RedundantRowsNeedRegularization) {
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  // The same exact row twice, on a point that three cameras see.
  std::mt19937 random = SeededRandom(5);
  const auto test = MakeBundle({.num_rows = 0}, random);
  SparsityPattern pattern;
  for (Index i : {0, 1}) {
    for (Index j : {0, 1, 2}) pattern.nonzeros.emplace_back(i, j);
  }
  const Index n = test->hessian.cols();
  test->jacobian = StoredMatrix::Sparse(2, n, pattern);
  test->jacobian.values() << 1.0, 2.0, -1.0, 1.0, 2.0, -1.0;
  const Eigen::VectorXd diagonal = test->system.diagonal;
  test->system.Reset();
  test->system.diagonal = diagonal;
  test->rhs.conservativeResize(n + 2);
  test->rhs.tail(2).setConstant(0.5);
  ASSERT_TRUE(solver->Analyze(test->system).ok());
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kSingular);
  test->system.dual_regularization = 1e-8;
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
  Eigen::MatrixXd v(test->rhs.size(), 1);
  EXPECT_TRUE(solver->Solve(test->rhs, v).accurate);
  EXPECT_NEAR(v(0) + 2.0 * v(1) - v(2), 0.5, 1e-7);
}

// Blocks of any size in any order, linked at random: some by several
// residuals, some by one, some by none.
class RandomBlocks {
 public:
  explicit RandomBlocks(std::mt19937& random) : random_(random) {
    const int num_large = 1 + Pick(6), num_small = 1 + Pick(25);
    for (int b = 0; b < num_large + num_small; ++b) {
      sizes_.push_back(b < num_large ? 1 + Pick(14) : 1 + Pick(4));
    }
    // Any order: a random one of the blocks above.
    std::vector<int> order(sizes_.size());
    std::iota(order.begin(), order.end(), 0);
    for (size_t k = order.size() - 1; k > 0; --k) {
      std::swap(order[k], order[Pick(static_cast<int>(k) + 1)]);
    }
    starts_.resize(sizes_.size());
    Index n = 0;
    for (int b : order) {
      starts_[b] = n;
      n += sizes_[b];
    }
    for (int p = num_large; p < num_large + num_small; ++p) {
      const int seen = Pick(5);  // By none in one of five cases.
      for (int k = 0; k < seen; ++k) residuals_.push_back({p, Pick(num_large)});
      if (seen > 0 && Pick(3) == 0) residuals_.push_back(residuals_.back());
      if (Pick(6) == 0) residuals_.push_back({p});
      if (Pick(15) == 0) residuals_.push_back({p, num_large + Pick(num_small)});
    }
    const int num_rows = Pick(3) == 0 ? 0 : Pick(15);
    for (int i = 0; i < num_rows; ++i) {
      std::vector<int>& row = rows_.emplace_back();
      const int count = 1 + Pick(3);
      for (int k = 0; k < count; ++k) {
        row.push_back(Pick(static_cast<int>(sizes_.size())));
      }
    }
    SparsityPattern hessian, jacobian;
    for (const std::vector<int>& residual : residuals_) {
      const std::vector<Index> on = Variables(residual);
      for (Index c : on) {
        for (Index r : on) {
          if (r >= c) hessian.nonzeros.emplace_back(r, c);
        }
      }
    }
    for (size_t i = 0; i < rows_.size(); ++i) {
      for (Index j : Variables(rows_[i])) jacobian.nonzeros.emplace_back(i, j);
    }
    const Index m = static_cast<Index>(rows_.size());
    test_.hessian = StoredMatrix::Sparse(n, n, hessian, /*symmetric=*/true);
    test_.jacobian = StoredMatrix::Sparse(m, n, jacobian);
    test_.system.hessian = &test_.hessian;
    test_.system.jacobian = &test_.jacobian;
  }

  // Draws all values and kinds of rows again. The patterns stay.
  void NewValues() {
    Normal normal;
    double* h = test_.hessian.values().data();
    for (const std::vector<int>& residual : residuals_) {
      const std::vector<Index> on = Variables(residual);
      Eigen::MatrixXd j(1 + Pick(3), on.size());
      for (double& v : j.reshaped()) v = normal(random_);
      const Eigen::MatrixXd product = j.transpose() * j;
      for (size_t c = 0; c < on.size(); ++c) {
        for (size_t r = 0; r < on.size(); ++r) {
          if (on[r] >= on[c]) *h++ = product(r, c);
        }
      }
    }
    for (double& v : test_.jacobian.values()) v = normal(random_);
    KktSystem& system = test_.system;
    system.Reset();
    const double damping = std::pow(10.0, -2.0 * Pick(5));
    system.diagonal.setConstant(damping);
    // Some blocks have no damping, or a wrong sign.
    if (Pick(3) == 0) {
      const int b = Pick(static_cast<int>(sizes_.size()));
      system.diagonal.segment(starts_[b], sizes_[b])
          .setConstant(Pick(2) == 0 ? 0.0 : -0.5);
    }
    if (Pick(3) == 0) {
      system.pinned.assign(system.num_steps(), 0);
      const int b = Pick(static_cast<int>(sizes_.size()));  // Constant.
      for (int k = 0; k < sizes_[b]; ++k) system.pinned[starts_[b] + k] = 1;
      system.pinned[Pick(static_cast<int>(system.num_steps()))] = 1;
    }
    const double penalty = std::pow(10.0, 2.0 * Pick(5));
    for (size_t i = 0; i < rows_.size(); ++i) {
      const int kind = Pick(8);
      if (kind == 0) continue;  // Exact.
      system.kinds[i] = kind == 1 ? RowKind::kInactive : RowKind::kRegularized;
      system.d[i] = std::pow(10.0, normal(random_)) / penalty;
    }
    test_.rhs.resize(system.num_steps() + system.num_rows());
    for (double& v : test_.rhs) v = normal(random_);
  }

  TestSystem& test() { return test_; }

 private:
  int Pick(int count) {
    return std::min(count - 1, static_cast<int>(uniform_(random_) * count));
  }
  std::vector<Index> Variables(std::vector<int> blocks) const {
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    std::vector<Index> result;
    for (int b : blocks) {
      for (int k = 0; k < sizes_[b]; ++k) result.push_back(starts_[b] + k);
    }
    return result;
  }

  std::mt19937& random_;
  UniformReal uniform_{0.0, 1.0};
  std::vector<int> sizes_;
  std::vector<Index> starts_;
  std::vector<std::vector<int>> residuals_;
  std::vector<std::vector<int>> rows_;
  TestSystem test_;
};

// Also that nothing is left from the values before.
TEST(SchurTest, MatchesTheReferenceOnRandomBlocks) {
  std::mt19937 random = SeededRandom(7);
  int ok = 0, wrong = 0;
  for (int i = 0; i < 300; ++i) {
    RandomBlocks blocks(random);
    blocks.NewValues();
    const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
    ASSERT_TRUE(solver->Analyze(blocks.test().system).ok());
    for (int k = 0; k < 4; ++k) {
      SCOPED_TRACE(absl::StrFormat("problem %d, values %d", i, k));
      if (k > 0) blocks.NewValues();
      const auto status = ExpectRight(*solver, blocks.test(), false);
      ok += status == FactorStatus::kOk;
      wrong += status == FactorStatus::kWrongInertia;
    }
  }
  EXPECT_GT(ok, 500);
  EXPECT_GT(wrong, 50);
}

// Two points and a camera of two variables, which a stiff row ties to the first
// point. Along the row the camera curves by `along`, across it by `across`. If
// `fix`, another stiff row holds the point.
std::optional<FactorStatus> FactorStiffRows(double row_on_point, double along,
                                            double across, double d, bool fix) {
  SparsityPattern hessian, jacobian;
  hessian.nonzeros = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {3, 2},
                      {2, 0}, {3, 0}, {2, 1}, {3, 1}};
  jacobian.nonzeros = {{0, 0}, {0, 2}, {0, 3}};
  if (fix) jacobian.nonzeros.emplace_back(1, 0);
  const Eigen::Vector2d row(0.7, 0.3), other(-0.3, 0.7);
  const Eigen::Matrix2d h =
      along * row * row.transpose() + across * other * other.transpose();
  TestSystem test;
  test.hessian = StoredMatrix::Sparse(4, 4, hessian, /*symmetric=*/true);
  test.hessian.values() << 1.0, 1.0, h(0, 0), h(1, 1), h(1, 0), 0.0, 0.0, 0.0,
      0.0;
  test.jacobian = StoredMatrix::Sparse(fix ? 2 : 1, 4, jacobian);
  test.jacobian.values().head(3) << row_on_point, row;
  if (fix) test.jacobian.values()[3] = 1.1;
  test.system.hessian = &test.hessian;
  test.system.jacobian = &test.jacobian;
  test.system.Reset();
  test.system.kinds.assign(fix ? 2 : 1, RowKind::kRegularized);
  test.system.d.setConstant(d);
  test.rhs = Eigen::VectorXd::Ones(4 + test.system.num_rows());
  return ExpectRight(**MakeCholesky(CholeskyBackend::kSchur), test);
}

// Stiff rows must not drown the curvature that is left: neither one that is
// folded onto a camera which curves down, nor two that together hold it.
TEST(SchurTest, StiffRowsDoNotHideCurvature) {
  int ok = 0, wrong = 0;
  for (const double d : {1e-6, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12}) {
    for (double size = 1e-9; size < 1.0; size *= 2.0) {
      for (const double across : {size, -size}) {
        SCOPED_TRACE(absl::StrFormat("d %g across %g", d, across));
        for (const auto status :
             {FactorStiffRows(std::sqrt(d), -1.0, across, d, false),
              FactorStiffRows(0.9, 4.0, across, d, true)}) {
          ok += status == FactorStatus::kOk;
          wrong += status == FactorStatus::kWrongInertia;
        }
      }
    }
  }
  EXPECT_GT(ok, 200);
  EXPECT_GT(wrong, 200);
}

// Scenes that rows leave free to move are nearly singular. Whatever is tried to
// make a solve accurate must not spoil the next one with the same factors.
TEST(SchurTest, NearlySingularSystemsCanBeSolvedAgain) {
  std::mt19937 random = SeededRandom(21);
  int inaccurate = 0;
  for (int i = 0; i < 200; ++i) {
    SCOPED_TRACE(i);
    BundleOptions options{.num_cameras = 12,
                          .num_points = 40,
                          .window = 2,
                          .num_rows = 4,
                          .penalty = 1e3,
                          .damping = std::pow(10.0, -15.0 + 0.5 * (i % 10)),
                          .is_free = true};
    const auto test = MakeBundle(options, random);
    const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
    // Out of reach, so that the solver always tries.
    solver->set_refinement({.tolerance = 1e-20});
    ASSERT_TRUE(solver->Analyze(test->system).ok());
    if (solver->Factor(test->system).status != FactorStatus::kOk) continue;
    Eigen::MatrixXd v(test->rhs.size(), 1);
    const SolveQuality first = solver->Solve(test->rhs, v);
    const SolveQuality second = solver->Solve(test->rhs, v);
    inaccurate += !first.accurate;
    EXPECT_LE(second.error, std::max(1e-12, 100.0 * first.error));
  }
  EXPECT_GT(inaccurate, 50);
}

TEST(SchurTest, ValuesThatAreNotFiniteFail) {
  std::mt19937 random = SeededRandom(8);
  const auto test = MakeBundle({.num_rows = 6, .exact_rows = false}, random);
  const auto solver = *MakeCholesky(CholeskyBackend::kSchur);
  ASSERT_TRUE(solver->Analyze(test->system).ok());
  for (const double bad : {std::nan(""), kInfinity}) {
    for (StoredMatrix* matrix : {&test->hessian, &test->jacobian}) {
      for (double& value : matrix->values()) {
        const double before = std::exchange(value, bad);
        EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kFailed);
        value = before;
      }
    }
  }
  EXPECT_EQ(solver->Factor(test->system).status, FactorStatus::kOk);
}

// ---- The plan ----

TEST(EliminationPlanTest, FindsPointsAndMovesCoupledOnes) {
  std::mt19937 random = SeededRandom(6);
  const BundleOptions options{
      .num_cameras = 5, .num_points = 30, .num_rows = 0};
  const auto test = MakeBundle(options, random);
  const Index n = test->hessian.cols();
  const EliminationPlan plan =
      PlanElimination(n, 0, &test->hessian.index(), nullptr);
  EXPECT_EQ(plan.blocks.size(), 35);
  EXPECT_EQ(plan.clusters.size(), 30);
  EXPECT_EQ(plan.num_reduced, 5 * 6);

  // Links the first four points in a chain, and one point to a camera.
  SparsityPattern pattern;
  for (Index i = 0; i < 3; ++i) {
    pattern.nonzeros.emplace_back(i, 3 * i);
    pattern.nonzeros.emplace_back(i, 3 * i + 4);
  }
  pattern.nonzeros.emplace_back(3, 18);
  pattern.nonzeros.emplace_back(3, 45);
  pattern.nonzeros.emplace_back(4, 46);  // Only a camera.
  const StoredMatrix rows = StoredMatrix::Sparse(5, n, pattern);
  const EliminationPlan linked =
      PlanElimination(n, 5, &test->hessian.index(), &rows.index());
  EXPECT_EQ(linked.clusters.size(), 28);
  EXPECT_EQ(linked.num_reduced, 5 * 6 + 2 * 3);
  // The camera's row, and that between two kept points if there is one.
  EXPECT_LE(linked.num_reduced_rows, 2);
  for (int i = 0; i < 3; ++i) {
    const bool first = linked.cluster_of[linked.block_of[3 * i]] >= 0;
    const bool second = linked.cluster_of[linked.block_of[3 * i + 3]] >= 0;
    EXPECT_FALSE(first && second);
  }
}

}  // namespace
}  // namespace slop
