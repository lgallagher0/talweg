// Random KKT systems of every kind, to compare linear solvers with the
// reference solver.

#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "slop/linalg/kkt.h"

namespace slop {

// Owns what a KktSystem points to. Not copyable, since `system` points inside.
struct TestSystem {
  TestSystem() = default;
  TestSystem(const TestSystem&) = delete;

  std::string name;
  StoredMatrix hessian;
  StoredMatrix jacobian;
  LowRankUpdate low_rank;
  KktSystem system;
  Eigen::VectorXd rhs;
};

enum class TestLayout { kDense, kSparse, kOcp };

struct TestSystemOptions {
  TestLayout layout = TestLayout::kDense;
  // For an OCP these are the numbers of stages, states and controls, and the
  // other sizes follow.
  Index num_steps = 10;
  Index num_rows = 5;
  Index num_stages = 5;
  Index num_states = 3;
  Index num_controls = 2;
  Index num_parameters = 0;

  enum class Hessian {
    kPositive,
    kIndefinite,
    kZero
  } curvature = Hessian::kPositive;
  bool exact_rows = true;
  bool soft_rows = true;  // kRegularized.
  // D and `diagonal` are 10^e, with e uniform in [-spread, spread]. A third of
  // the diagonal stays zero.
  double spread = 1.0;
  // Rows and columns are multiplied by such factors.
  double matrix_spread = 0.0;
  double pinned_share = 0.0;
  double inactive_share = 0.0;
  int num_dependent_rows = 0;  // Exact rows that are sums of two others.
  bool contradictory = false;  // The dependent rows' right-hand sides disagree.
  int rank = 0;                // Of low_rank.
};

std::unique_ptr<TestSystem> MakeTestSystem(const TestSystemOptions& options,
                                           std::mt19937& random);

// The collection: every layout and feature, for sizes up to about 60.
// `exact_rows` = false leaves out exact rows, for Cholesky.
std::vector<std::unique_ptr<TestSystem>> MakeTestCollection(unsigned seed,
                                                            bool dense,
                                                            bool exact_rows);

// The same system in other units: every variable and row is measured with its
// own power of ten, up to 10^spread either way. An OCP's next-state blocks then
// are no longer -I. Needs dual_regularization = 0, which has no per-row value.
struct RescaledSystem {
  std::unique_ptr<TestSystem> test;
  // A solution v of the original system is factors .* w for a solution w of
  // this one.
  Eigen::VectorXd factors;
};
RescaledSystem Rescale(const TestSystem& test, int spread,
                       std::mt19937& random);

// The true inertia of the matrix a solver factors, found with twice the usual
// precision. The reference solver calls some matrices singular that are not:
// with many small D, for example.
Inertia TrueInertia(const KktSystem& system);

// Smallest over largest eigenvalue of that matrix, in absolute value, after
// scaling its rows and columns to size 1. Below about 1e-13 no solver can be
// expected to find the inertia, unless its small eigenvalues are exactly zero.
double InertiaMargin(const KktSystem& system);

// Calls every matrix singular, and has the time run out with the first one.
class LateKktSolver final : public KktSolver {
 public:
  explicit LateKktSolver(std::chrono::steady_clock::time_point* deadline)
      : deadline_(deadline) {}
  absl::Status Analyze(const KktSystem&) override { return absl::OkStatus(); }

 protected:
  FactorResult DoFactor(const KktSystem&) override {
    *deadline_ = std::chrono::steady_clock::now();
    return {FactorStatus::kSingular, std::nullopt};
  }
  void SolveFactored(Eigen::Ref<Eigen::MatrixXd>) override {}

 private:
  std::chrono::steady_clock::time_point* deadline_;
};

}  // namespace slop
