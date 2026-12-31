#include "talweg/linalg/kkt_test_util.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "Eigen/Eigenvalues"
#include "absl/strings/str_format.h"
#include "talweg/core/random_test_util.h"

namespace talweg {
namespace {

using Options = TestSystemOptions;

class Generator {
 public:
  Generator(const Options& options, std::mt19937& random)
      : options_(options), random_(random) {}

  std::unique_ptr<TestSystem> Make() {
    auto test = std::make_unique<TestSystem>();
    MakeMatrices(test.get());
    KktSystem& system = test->system;
    const Index n = test->jacobian.cols();
    const Index m = test->jacobian.rows();
    system.jacobian = &test->jacobian;
    system.hessian = options_.curvature == Options::Hessian::kZero
                         ? nullptr
                         : &test->hessian;
    system.Reset();
    for (Index j = 0; j < n; ++j) {
      if (Uniform() < 0.67) system.diagonal[j] = Magnitude(options_.spread);
    }
    if (options_.pinned_share > 0.0) {
      system.pinned.assign(n, 0);
      for (auto& pinned : system.pinned) {
        pinned = Uniform() < options_.pinned_share;
      }
    }
    for (Index i = 0; i < m; ++i) {
      const bool soft =
          !options_.exact_rows || (options_.soft_rows && Uniform() < 0.6);
      if (soft) {
        system.kinds[i] = RowKind::kRegularized;
        system.d[i] = Magnitude(options_.spread);
      }
      if (Uniform() < options_.inactive_share) {
        system.kinds[i] = RowKind::kInactive;
      }
    }
    test->rhs.resize(n + m);
    for (double& value : test->rhs) value = Normal();
    MakeDependentRows(test.get());
    if (options_.rank > 0) {
      test->low_rank.u.resize(n, options_.rank);
      test->low_rank.sigma.resize(options_.rank);
      for (double& value : test->low_rank.u.reshaped()) value = Normal();
      for (double& value : test->low_rank.sigma) {
        value = (Uniform() < 0.5 ? 1.0 : -0.1) * Magnitude(1.0);
      }
      system.low_rank = &test->low_rank;
    }
    return test;
  }

 private:
  double Uniform() { return UniformReal(0.0, 1.0)(random_); }
  double Normal() { return talweg::Normal()(random_); }
  double Magnitude(double spread) {
    return std::pow(10.0, spread * (2.0 * Uniform() - 1.0));
  }

  // A square symmetric block of the chosen curvature.
  Eigen::MatrixXd Curvature(Index n) {
    Eigen::MatrixXd a(n, n);
    for (double& value : a.reshaped()) value = Normal();
    if (options_.curvature == Options::Hessian::kPositive) {
      return a * a.transpose() / std::max<double>(1.0, static_cast<double>(n)) +
             0.1 * Eigen::MatrixXd::Identity(n, n);
    }
    return 0.5 * (a + a.transpose());
  }

  void MakeMatrices(TestSystem* test) {
    switch (options_.layout) {
      case TestLayout::kDense: {
        const Index n = options_.num_steps;
        test->hessian = StoredMatrix::Dense(n, n, /*symmetric=*/true);
        test->hessian.dense() = Curvature(n);
        test->jacobian = StoredMatrix::Dense(options_.num_rows, n);
        for (double& value : test->jacobian.values()) value = Normal();
        break;
      }
      case TestLayout::kSparse:
        MakeSparse(test);
        break;
      case TestLayout::kOcp:
        MakeOcp(test);
        break;
    }
    if (options_.matrix_spread > 0.0) Unbalance(test);
  }

  // Small dense blocks on random variables, so that curvature is controlled,
  // with entries listed twice where they overlap.
  void MakeSparse(TestSystem* test) {
    const Index n = options_.num_steps;
    const Index m = options_.num_rows;
    SparsityPattern hessian, jacobian;
    std::vector<double> values;
    for (Index b = 0; b < n; ++b) {
      const Index size = std::min<Index>(n, 3);
      std::vector<Index> on = Distinct(size, n);
      on[0] = b;
      std::sort(on.begin(), on.end());
      on.erase(std::unique(on.begin(), on.end()), on.end());
      const Eigen::MatrixXd block = Curvature(static_cast<Index>(on.size()));
      for (size_t j = 0; j < on.size(); ++j) {
        for (size_t i = j; i < on.size(); ++i) {
          hessian.nonzeros.emplace_back(on[i], on[j]);
          values.push_back(block(i, j));
        }
      }
    }
    test->hessian = StoredMatrix::Sparse(n, n, hessian, /*symmetric=*/true);
    std::copy(values.begin(), values.end(), test->hessian.values().begin());
    for (Index i = 0; i < m; ++i) {
      for (Index j : Distinct(std::min<Index>(n, 3), n)) {
        jacobian.nonzeros.emplace_back(i, j);
      }
      // Room for the sum of two rows.
      if (i >= m - options_.num_dependent_rows) {
        for (Index j = 0; j < n; ++j) jacobian.nonzeros.emplace_back(i, j);
      }
    }
    test->jacobian = StoredMatrix::Sparse(m, n, jacobian);
    for (double& value : test->jacobian.values()) value = Normal();
  }

  void MakeOcp(TestSystem* test) {
    OcpLayout layout{.num_initial_rows = options_.num_states,
                     .num_parameters = options_.num_parameters,
                     .stages = {}};
    for (Index k = 0; k < options_.num_stages; ++k) {
      layout.stages.push_back({.num_states = options_.num_states,
                               .num_controls = k + 1 < options_.num_stages
                                                   ? options_.num_controls
                                                   : 0,
                               .num_constraints = k % 3 == 1 ? 1 : 0});
    }
    const auto offsets = std::make_shared<OcpOffsets>(layout);
    test->hessian = StoredMatrix::OcpHessian(offsets);
    test->jacobian = StoredMatrix::OcpJacobian(offsets);
    for (double& value : test->jacobian.values()) value = 0.5 * Normal();
    test->jacobian.initial().setIdentity();
    for (Index k = 0; k < options_.num_stages; ++k) {
      test->hessian.stage(k) = Curvature(test->hessian.stage(k).rows());
      test->jacobian.next_state(k).setIdentity();
      test->jacobian.next_state(k) *= -1.0;
    }
  }

  // Changes the units of variables and rows.
  void Unbalance(TestSystem* test) {
    Eigen::VectorXd steps(test->jacobian.cols());
    Eigen::VectorXd rows(test->jacobian.rows());
    for (double& s : steps) s = Magnitude(options_.matrix_spread);
    for (double& s : rows) s = Magnitude(options_.matrix_spread);
    const auto scale = [](const Eigen::VectorXd& left,
                          const Eigen::VectorXd& right, StoredMatrix* matrix) {
      if (matrix->is_dense()) {
        matrix->dense() =
            (left.asDiagonal() * matrix->dense() * right.asDiagonal()).eval();
        return;
      }
      const SparseIndex& index = matrix->index();
      for (Index j = 0; j < matrix->cols(); ++j) {
        for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
          matrix->values()[index.position[p]] *= left[index.row[p]] * right[j];
        }
      }
    };
    scale(steps, steps, &test->hessian);
    scale(rows, steps, &test->jacobian);
  }

  void MakeDependentRows(TestSystem* test) {
    const Index m = test->jacobian.rows();
    const Index n = test->jacobian.cols();
    KktSystem& system = test->system;
    if (options_.num_dependent_rows == 0) return;
    // With few digits, the sum of two rows is exact.
    test->jacobian.values() =
        test->jacobian.values().cast<float>().cast<double>();
    eigen_assert(options_.num_dependent_rows + 2 <= m);
    const Eigen::MatrixXd dense = test->jacobian.ToDense();
    const auto make_exact = [&](Index i) {
      system.kinds[i] = RowKind::kExact;
      system.d[i] = 0.0;
    };
    make_exact(0);
    make_exact(1);
    MatrixRef ref = test->jacobian.ref();
    for (int r = 0; r < options_.num_dependent_rows; ++r) {
      const Index i = m - 1 - r;
      make_exact(i);
      const double a = r + 1.0;
      if (!test->jacobian.is_dense()) {  // Clears repeated entries.
        const SparseIndex& index = test->jacobian.index();
        for (Index p = 0; p < index.num_entries(); ++p) {
          if (index.row[p] == i) {
            test->jacobian.values()[index.position[p]] = 0.0;
          }
        }
      }
      for (Index j = 0; j < n; ++j) {
        const double value = dense(0, j) + a * dense(1, j);
        if (value != 0.0) ref(i, j) = value;
      }
      test->rhs[n + i] = test->rhs[n] + a * test->rhs[n + 1] +
                         (options_.contradictory ? 1.0 : 0.0);
    }
  }

  std::vector<Index> Distinct(Index count, Index n) {
    std::vector<Index> result;
    while (static_cast<Index>(result.size()) < count) {
      const Index j = UniformInt<Index>(0, n - 1)(random_);
      if (std::ranges::find(result, j) == result.end()) result.push_back(j);
    }
    return result;
  }

  const Options& options_;
  std::mt19937& random_;
};

}  // namespace

std::unique_ptr<TestSystem> MakeTestSystem(const TestSystemOptions& options,
                                           std::mt19937& random) {
  return Generator(options, random).Make();
}

std::vector<std::unique_ptr<TestSystem>> MakeTestCollection(unsigned seed,
                                                            bool dense,
                                                            bool exact_rows) {
  std::mt19937 random = SeededRandom(seed);
  std::vector<std::pair<std::string, Options>> bases;
  if (dense) {
    for (const auto& [n, m] : std::vector<std::pair<Index, Index>>{
             {1, 0}, {1, 1}, {4, 2}, {10, 5}, {5, 40}, {30, 12}, {40, 0}}) {
      Options options;
      options.num_steps = n;
      options.num_rows = m;
      bases.emplace_back(absl::StrFormat("dense %dx%d", n, m), options);
    }
  } else {
    for (const auto& [n, m] : std::vector<std::pair<Index, Index>>{
             {1, 0}, {1, 1}, {6, 3}, {20, 8}, {10, 30}, {40, 15}, {40, 0}}) {
      Options options;
      options.layout = TestLayout::kSparse;
      options.num_steps = n;
      options.num_rows = m;
      bases.emplace_back(absl::StrFormat("sparse %dx%d", n, m), options);
    }
    for (Index stages : {1, 2, 8}) {
      for (Index parameters : {0, 2}) {
        Options options;
        options.layout = TestLayout::kOcp;
        options.num_stages = stages;
        options.num_parameters = parameters;
        bases.emplace_back(
            absl::StrFormat("ocp %d stages %d parameters", stages, parameters),
            options);
      }
    }
  }

  std::vector<std::unique_ptr<TestSystem>> result;
  const auto add = [&](std::string name, Options options) {
    options.exact_rows = exact_rows;
    result.push_back(MakeTestSystem(options, random));
    result.back()->name = absl::StrFormat("%s #%d", name, result.size() - 1);
  };
  using Curvature = Options::Hessian;
  for (const auto& [name, base] : bases) {
    for (int repeat = 0; repeat < 3; ++repeat) {
      for (double spread : {1.0, 6.0, 12.0}) {
        Options options = base;
        options.spread = spread;
        const std::string wide =
            name + absl::StrFormat(", D from 1e%+.0f", -spread);
        add(wide, options);
        options.pinned_share = 0.2;
        options.inactive_share = 0.3;
        add(wide + ", pinned and inactive", options);
        options.curvature = Curvature::kIndefinite;
        add(wide + ", pinned, inactive, indefinite", options);
        options.matrix_spread = 3.0;
        add(wide + ", all that and unbalanced", options);
        options = base;
        options.spread = spread;
        options.curvature = Curvature::kZero;
        add(wide + ", no Hessian", options);
        options.curvature = Curvature::kIndefinite;
        options.soft_rows = false;
        add(wide + ", indefinite, exact rows", options);
      }
      const Index rows = base.layout == TestLayout::kOcp ? 0 : base.num_rows;
      if (exact_rows && rows >= 3) {
        Options options = base;
        options.num_dependent_rows = 1;
        add(name + ", dependent row", options);
        options.contradictory = true;
        add(name + ", contradictory row", options);
        options.contradictory = false;
        options.spread = 12.0;
        add(name + ", dependent row, D from 1e-12", options);
        if (rows >= 5) {
          options.num_dependent_rows = 3;
          options.matrix_spread = 2.0;
          options.spread = 4.0;
          add(name + ", three dependent rows, unbalanced", options);
        }
      }
    }
  }
  return result;
}

namespace {

// matrix <- diag(left) * matrix * diag(right)
void ScaleMatrix(const Eigen::VectorXd& left, const Eigen::VectorXd& right,
                 StoredMatrix* matrix) {
  if (matrix->is_dense()) {
    if (matrix->rows() == 0) return;
    matrix->dense() =
        (left.asDiagonal() * matrix->dense() * right.asDiagonal()).eval();
    return;
  }
  const SparseIndex& index = matrix->index();
  for (Index j = 0; j < matrix->cols(); ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      matrix->values()[index.position[p]] *= left[index.row[p]] * right[j];
    }
  }
}

}  // namespace

RescaledSystem Rescale(const TestSystem& test, int spread,
                       std::mt19937& random) {
  const Index n = test.system.num_steps();
  const Index m = test.system.num_rows();
  RescaledSystem result{std::make_unique<TestSystem>(), Eigen::VectorXd(n + m)};
  UniformInt<int> exponent(-spread, spread);
  for (double& f : result.factors) f = std::pow(10.0, exponent(random));
  const Eigen::VectorXd steps = result.factors.head(n);
  const Eigen::VectorXd rows = result.factors.tail(m);
  TestSystem& scaled = *result.test;
  scaled.name = test.name + ", rescaled";
  scaled.hessian = test.hessian;
  scaled.jacobian = test.jacobian;
  scaled.low_rank = test.low_rank;
  scaled.system = test.system;
  scaled.rhs = test.rhs.cwiseProduct(result.factors);
  KktSystem& system = scaled.system;
  if (system.hessian != nullptr) {
    ScaleMatrix(steps, steps, &scaled.hessian);
    system.hessian = &scaled.hessian;
  }
  ScaleMatrix(rows, steps, &scaled.jacobian);
  system.jacobian = &scaled.jacobian;
  if (system.low_rank != nullptr) {
    scaled.low_rank.u = steps.asDiagonal() * test.low_rank.u;
    system.low_rank = &scaled.low_rank;
  }
  system.diagonal.array() *= steps.array().square();
  system.d.array() *= rows.array().square();
  // Given entries are values, not equations.
  for (Index j = 0; j < n; ++j) {
    if (system.is_pinned(j)) scaled.rhs[j] = test.rhs[j] / steps[j];
  }
  for (Index i = 0; i < m; ++i) {
    if (system.kinds[i] == RowKind::kInactive) {
      scaled.rhs[n + i] = test.rhs[n + i] / rows[i];
    }
  }
  return result;
}

namespace {

Eigen::MatrixXd FactoredMatrix(const KktSystem& system) {
  const Index n = system.num_steps();
  const Index m = system.num_rows();
  Eigen::MatrixXd k = Eigen::MatrixXd::Zero(n + m, n + m);
  if (system.hessian != nullptr) {
    k.topLeftCorner(n, n) = system.hessian->ToDense();
  }
  if (system.low_rank != nullptr) {
    k.topLeftCorner(n, n) += system.low_rank->u *
                             system.low_rank->sigma.asDiagonal() *
                             system.low_rank->u.transpose();
  }
  k.topLeftCorner(n, n).diagonal() += system.diagonal;
  k.bottomLeftCorner(m, n) = system.jacobian->ToDense();
  k.bottomRightCorner(m, m).diagonal() = -system.d;
  for (Index i = 0; i < n + m; ++i) {
    const bool given =
        i < n ? system.is_pinned(i) : system.kinds[i - n] == RowKind::kInactive;
    if (i >= n && system.kinds[i - n] == RowKind::kExact) {
      k(i, i) = -system.dual_regularization;
    }
    if (given) {
      k.row(i).setZero();
      k.col(i).setZero();
      k(i, i) = i < n ? 1.0 : -1.0;
    }
  }
  return k.selfadjointView<Eigen::Lower>();
}

void ScaleRows(Eigen::MatrixXd& k) {
  for (int pass = 0; pass < 20; ++pass) {
    for (Index i = 0; i < k.rows(); ++i) {
      const double size = k.row(i).cwiseAbs().maxCoeff();
      if (size == 0.0) continue;
      const double scale = std::exp2(-std::round(0.5 * std::log2(size)));
      k.row(i) *= scale;
      k.col(i) *= scale;
    }
  }
}

// A sum of two doubles, with about 32 digits.
struct Double2 {
  double high = 0.0;
  double low = 0.0;

  static Double2 Normalize(double a, double b) {
    const double sum = a + b;
    return {sum, b - (sum - a)};
  }
  friend Double2 operator-(Double2 a) { return {-a.high, -a.low}; }
  friend Double2 operator+(Double2 a, Double2 b) {
    const double sum = a.high + b.high;
    const double part = sum - a.high;
    const double error = (a.high - (sum - part)) + (b.high - part);
    return Double2::Normalize(sum, error + a.low + b.low);
  }
  friend Double2 operator-(Double2 a, Double2 b) { return a + -b; }
  friend Double2 operator*(Double2 a, Double2 b) {
    const double product = a.high * b.high;
    const double error = std::fma(a.high, b.high, -product);
    return Double2::Normalize(product, error + a.high * b.low + a.low * b.high);
  }
  friend Double2 operator/(Double2 a, Double2 b) {
    const double first = a.high / b.high;
    const Double2 rest = a - b * Double2{first};
    const double second = rest.high / b.high;
    const Double2 last = rest - b * Double2{second};
    return Double2::Normalize(first, second) + Double2{last.high / b.high};
  }
};

}  // namespace

// Bunch and Parlett's method: LDL with complete pivoting.
Inertia TrueInertia(const KktSystem& system) {
  Eigen::MatrixXd scaled = FactoredMatrix(system);
  ScaleRows(scaled);
  const Index size = scaled.rows();
  std::vector<std::vector<Double2>> k(size, std::vector<Double2>(size));
  for (Index i = 0; i < size; ++i) {
    for (Index j = 0; j < size; ++j) k[i][j].high = scaled(i, j);
  }
  const auto swap = [&](Index a, Index b) {
    std::swap(k[a], k[b]);
    for (auto& row : k) std::swap(row[a], row[b]);
  };
  Inertia inertia;
  for (Index s = 0; s < size;) {
    Index diagonal = s, row = s, col = s;
    double largest_diagonal = 0.0, largest = 0.0;
    for (Index i = s; i < size; ++i) {
      if (std::abs(k[i][i].high) > largest_diagonal) {
        largest_diagonal = std::abs(k[i][i].high);
        diagonal = i;
      }
      for (Index j = s; j < i; ++j) {
        if (std::abs(k[i][j].high) > largest) {
          largest = std::abs(k[i][j].high);
          row = i;
          col = j;
        }
      }
    }
    if (std::max(largest, largest_diagonal) < 1e-27) {
      inertia.zero += size - s;
      break;
    }
    if (largest_diagonal >= 0.64 * largest) {
      swap(s, diagonal);
      const Double2 pivot = k[s][s];
      ++(pivot.high > 0.0 ? inertia.positive : inertia.negative);
      for (Index i = s + 1; i < size; ++i) {
        const Double2 factor = k[i][s] / pivot;
        for (Index j = s + 1; j < size; ++j) {
          k[i][j] = k[i][j] - factor * k[s][j];
        }
      }
      ++s;
      continue;
    }
    swap(s, col);
    swap(s + 1, row);
    ++inertia.positive;
    ++inertia.negative;
    const Double2 a = k[s][s], b = k[s + 1][s], c = k[s + 1][s + 1];
    const Double2 determinant = a * c - b * b;
    for (Index i = s + 2; i < size; ++i) {
      const Double2 first = (k[i][s] * c - k[i][s + 1] * b) / determinant;
      const Double2 second = (k[i][s + 1] * a - k[i][s] * b) / determinant;
      for (Index j = s + 2; j < size; ++j) {
        k[i][j] = k[i][j] - first * k[s][j] - second * k[s + 1][j];
      }
    }
    s += 2;
  }
  return inertia;
}

double InertiaMargin(const KktSystem& system) {
  Eigen::MatrixXd k = FactoredMatrix(system);
  if (k.rows() == 0) return 1.0;
  ScaleRows(k);
  const Eigen::VectorXd values =
      k.selfadjointView<Eigen::Lower>().eigenvalues().cwiseAbs();
  return values.minCoeff() / values.maxCoeff();
}

}  // namespace talweg
