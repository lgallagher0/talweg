// Hostile systems, compared with sparse LDL: what real control problems do to
// the recursion that random blocks of size 1 do not.

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "slop/linalg/backends.h"
#include "slop/linalg/kkt.h"
#include "slop/riccati/random_ocp_test_util.h"
#include "slop/riccati/riccati.h"

namespace slop {
namespace {

// A double integrator from a fixed first state, with nx = 2 and nu = 1. The
// last state must equal a given one. One unit of the control is `unit` units of
// acceleration.
struct DoubleIntegrator {
  DoubleIntegrator(int num_stages, double dt, double unit, bool free_time) {
    OcpLayout layout;
    layout.num_parameters = free_time ? 1 : 0;
    layout.num_initial_rows = 2;
    for (int k = 0; k < num_stages; ++k) {
      const bool last = k + 1 == num_stages;
      layout.stages.push_back({.num_states = 2,
                               .num_controls = last ? 0 : 1,
                               .num_constraints = last ? 2 : 0});
    }
    offsets = std::make_shared<const OcpOffsets>(layout);
    hessian = StoredMatrix::OcpHessian(offsets);
    jacobian = StoredMatrix::OcpJacobian(offsets);
    jacobian.initial().setIdentity();
    for (int k = 0; k < num_stages; ++k) {
      auto j = jacobian.stage(k);
      auto h = hessian.stage(k);
      if (k + 1 == num_stages) {
        j.topLeftCorner(2, 2).setIdentity();
        continue;
      }
      j.topLeftCorner(2, 2) << 1.0, dt, 0.0, 1.0;
      j.col(2) << 0.5 * dt * dt * unit, dt * unit;
      if (free_time) j.col(3) << 0.3, 0.1 + 0.01 * k;
      jacobian.next_state(k) = -Eigen::Matrix2d::Identity();
      h(2, 2) = dt * unit * unit;
    }
    system.hessian = &hessian;
    system.jacobian = &jacobian;
    system.Reset();
    if (free_time) system.diagonal[offsets->parameters] = 1.0;
    rhs = Eigen::MatrixXd::Zero(system.num_steps() + system.num_rows(), 1);
    rhs.bottomRows(2) << 1.0, 0.0;
  }

  std::shared_ptr<const OcpOffsets> offsets;
  StoredMatrix hessian, jacobian;
  KktSystem system;
  Eigen::MatrixXd rhs;
};

// Forces in newtons on a heavy vehicle are millions, and change its velocity by
// 1e-9 per unit. The rows of the last state have full rank in any unit.
TEST(HostileSystemsTest, UnitsOfControlsDoNotChangeRanks) {
  for (const bool free_time : {false, true}) {
    for (const double unit : {1.0, 1e-3, 1e-5, 1e-7, 1e-9, 1e4, 1e7, 1e9}) {
      SCOPED_TRACE(unit);
      DoubleIntegrator ocp(40, 0.05, unit, free_time);
      auto solver = MakeRiccati();
      ASSERT_TRUE(solver->Analyze(ocp.system).ok());
      EXPECT_EQ(solver->Factor(ocp.system).status, FactorStatus::kOk);
      Eigen::MatrixXd actual(ocp.rhs.rows(), 1);
      const SolveQuality quality = solver->Solve(ocp.rhs, actual);
      // The error adds up numbers in all units, so it is looser in huge ones.
      EXPECT_LT(quality.error, 1e-7);

      DoubleIntegrator reference(40, 0.05, 1.0, free_time);
      auto ldl = MakeLdl(LdlBackend::kMumps);
      ASSERT_TRUE(ldl.ok());
      ASSERT_TRUE((*ldl)->Analyze(reference.system).ok());
      EXPECT_EQ((*ldl)->Factor(reference.system).status, FactorStatus::kOk);
      Eigen::MatrixXd expected(ocp.rhs.rows(), 1);
      EXPECT_TRUE((*ldl)->Solve(reference.rhs, expected).accurate);
      for (const StageOffsets& s : ocp.offsets->stages) {
        for (Index j = 0; j < s.nu; ++j) actual(s.u + j) *= unit;
      }
      EXPECT_LT((actual - expected).norm(), 1e-6 * expected.norm());
    }
  }
}

// Many short steps: one control moves the last state by dt^2 / 2 only.
TEST(HostileSystemsTest, FineGridsKeepTheirRank) {
  for (const double dt : {1e-2, 1e-3, 1e-4}) {
    SCOPED_TRACE(dt);
    DoubleIntegrator ocp(1001, dt, 1.0, false);
    auto solver = MakeRiccati();
    ASSERT_TRUE(solver->Analyze(ocp.system).ok());
    EXPECT_EQ(solver->Factor(ocp.system).status, FactorStatus::kOk);
    Eigen::MatrixXd solution(ocp.rhs.rows(), 1);
    const SolveQuality quality = solver->Solve(ocp.rhs, solution);
    EXPECT_TRUE(quality.accurate) << quality.error;
    EXPECT_NEAR(solution(ocp.offsets->stages.back().x), 1.0, 1e-8);
  }
}

struct Chain {
  int nx = 2;
  double dt = 0.1;
  bool pinned = false;
  double row_unit = 1.0;
  double state_unit = 1.0;  // The states are this times the variables.
  double cost = 1.0;
  double state_weight = 0.1;
  double barrier = 0.0;         // On the first state of a few stages.
  double pinned_control = 0.0;  // Coefficient of one in the rows at the end.
  double idle_control = 0.0;    // Cost of a second one, without any effect.
  bool mixed_dynamics = false;  // Their rows are combined.
};

// The last state of a chain of integrators is given, by rows or because it is
// pinned. Met exactly by the last controls that can, it takes enormous ones,
// and the cost of the states before grows until nothing else is left of it in
// floating point. With dt = 0.1 a pivot shows that, with dt = 0.01 only the
// solution. No unit should matter.
void TestFarTerminalStates(const Chain& chain) {
  const int nx = chain.nx;
  const double dt = chain.dt, unit = chain.state_unit;
  const bool with_control = chain.pinned_control != 0.0;
  const bool with_idle = chain.idle_control != 0.0;
  const int num_stages = 201;
  OcpLayout layout;
  layout.num_initial_rows = nx;
  for (int k = 0; k < num_stages; ++k) {
    const bool last = k + 1 == num_stages;
    layout.stages.push_back(
        {.num_states = nx,
         .num_controls = last        ? with_control
                         : with_idle ? 2
                                     : 1,
         .num_constraints = last && !chain.pinned ? nx : 0});
  }
  const auto offsets = std::make_shared<const OcpOffsets>(layout);
  StoredMatrix hessian = StoredMatrix::OcpHessian(offsets);
  StoredMatrix jacobian = StoredMatrix::OcpJacobian(offsets);
  jacobian.initial().setIdentity();
  // Mixes the states, since those of a chain are graded, which hides it.
  const Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(nx, 1.0, 2.0);
  const Eigen::MatrixXd mix = Eigen::MatrixXd::Identity(nx, nx) -
                              2.0 / v.squaredNorm() * v * v.transpose();
  for (int k = 0; k < num_stages; ++k) {
    const bool last = k + 1 == num_stages;
    auto j = jacobian.stage(k);
    auto h = hessian.stage(k);
    for (int i = 0; i < nx; ++i) {
      if (!last || !chain.pinned) j(i, i) = chain.row_unit * unit;
      h(i, i) = chain.state_weight * dt * chain.cost * unit * unit;
    }
    if (k % 50 == 10) h(0, 0) += chain.barrier;
    if (last && with_control) {
      j.col(nx).setConstant(chain.pinned_control);
      h(nx, nx) = 1.0;
    }
    if (last) continue;
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(nx, nx);
    for (int i = 0; i + 1 < nx; ++i) a(i, i + 1) = dt;
    j.topLeftCorner(nx, nx) = mix * a * mix.transpose();
    j.col(nx).head(nx) = dt / unit * mix.col(nx - 1);
    h(nx, nx) = dt * chain.cost;
    if (with_idle) h(nx + 1, nx + 1) = chain.idle_control;
    jacobian.next_state(k) = -Eigen::MatrixXd::Identity(nx, nx);
    if (chain.mixed_dynamics) {
      j.topRows(nx) = (3.0 * mix * j.topRows(nx)).eval();
      jacobian.next_state(k) = -3.0 * mix;
    }
  }
  KktSystem system;
  system.hessian = &hessian;
  system.jacobian = &jacobian;
  system.Reset();
  system.pinned.assign(system.num_steps(), 0);
  const StageOffsets& end = offsets->stages.back();
  if (chain.pinned) std::fill_n(system.pinned.begin() + end.x, nx, 1);
  if (with_control) system.pinned[end.u] = 1;
  Eigen::MatrixXd rhs =
      Eigen::MatrixXd::Zero(system.num_steps() + system.num_rows(), 1);
  rhs(system.num_steps()) = 1.0 / unit;

  auto solver = MakeRiccati();
  ASSERT_TRUE(solver->Analyze(system).ok());
  ASSERT_EQ(solver->Factor(system).status, FactorStatus::kOk);
  Eigen::MatrixXd actual(rhs.rows(), 1);
  const SolveQuality quality = solver->Solve(rhs, actual);
  EXPECT_TRUE(quality.accurate) << quality.error;

  auto ldl = MakeLdl(LdlBackend::kMumps);
  ASSERT_TRUE(ldl.ok());
  ASSERT_TRUE((*ldl)->Analyze(system).ok());
  ASSERT_EQ((*ldl)->Factor(system).status, FactorStatus::kOk);
  Eigen::MatrixXd expected(rhs.rows(), 1);
  ASSERT_TRUE((*ldl)->Solve(rhs, expected).accurate);
  for (const StageOffsets& s : offsets->stages) {
    actual.middleRows(s.x, nx) *= unit;
    expected.middleRows(s.x, nx) *= unit;
  }
  const Index n = system.num_steps();
  // The error that refinement stops at counts rows in their own unit.
  EXPECT_LT((actual - expected).topRows(n).norm(),
            1e-6 / chain.row_unit * expected.topRows(n).norm());

  // More curvature needs no second try, which treats the rows differently.
  // So nothing may be kept from that.
  system.diagonal.setConstant(10.0 * chain.cost * std::max(1.0, unit * unit));
  system.same_rows = true;
  ASSERT_EQ(solver->Factor(system).status, FactorStatus::kOk);
  solver->Solve(rhs, actual);
  system.same_rows = false;
  auto fresh = MakeRiccati();
  ASSERT_TRUE(fresh->Analyze(system).ok());
  ASSERT_EQ(fresh->Factor(system).status, FactorStatus::kOk);
  fresh->Solve(rhs, expected);
  EXPECT_EQ(actual, expected);
}

TEST(HostileSystemsTest, TerminalStatesFarFromTheirControls) {
  for (const int nx : {2, 4, 6, 8}) {
    for (const double dt : {0.1, 0.03, 0.01}) {
      // Too hard for any solver.
      if (nx == 8 && dt == 0.01) continue;
      SCOPED_TRACE(testing::Message() << nx << " states, dt " << dt);
      TestFarTerminalStates({.nx = nx, .dt = dt});
      TestFarTerminalStates({.nx = nx, .dt = dt, .row_unit = 1e-3});
      TestFarTerminalStates({.nx = nx, .dt = dt, .pinned = true});
    }
  }
}

TEST(HostileSystemsTest, UnitsOfFarTerminalStates) {
  for (const bool pinned : {false, true}) {
    for (const double unit : {1e-6, 1e-3, 1e3, 1e6}) {
      SCOPED_TRACE(testing::Message() << "pinned " << pinned << ", " << unit);
      TestFarTerminalStates({.nx = 8, .pinned = pinned, .cost = unit});
      if (unit < 1e-3) continue;  // Only 1e-12 of the cost is on states then.
      TestFarTerminalStates({.nx = 8, .pinned = pinned, .state_unit = unit});
    }
    TestFarTerminalStates({.nx = 8, .pinned = pinned, .barrier = 1e10});
    TestFarTerminalStates({.nx = 8, .pinned = pinned, .idle_control = 1e8});
    TestFarTerminalStates({.nx = 8, .pinned = pinned, .mixed_dynamics = true});
    for (const double weight : {0.0, 1e-12}) {
      TestFarTerminalStates(
          {.nx = 6, .dt = 0.03, .pinned = pinned, .state_weight = weight});
    }
  }
  TestFarTerminalStates({.nx = 8, .pinned_control = 1e6});
}

// A row on the last state, ten stages from the control that has to meet it,
// while the dynamics shrink by ten each. In between, it is tiny compared with
// others.
TEST(HostileSystemsTest, ContractingRowsKeepTheirRank) {
  DoubleIntegrator ocp(12, 0.5, 1.0, false);
  for (Index k = 0; k + 1 < 12; ++k) {
    auto j = ocp.jacobian.stage(k);
    j.topLeftCorner(2, 2) << 0.1, 0.02, 0.0, 0.05;
    if (k > 1) j.col(2).setZero();
  }
  for (Index j = 0; j < ocp.system.num_steps(); ++j) {
    ocp.system.diagonal[j] = 1.0;
  }
  ocp.rhs.bottomRows(2) << 1e-9, 2e-9;
  auto solver = MakeRiccati();
  ASSERT_TRUE(solver->Analyze(ocp.system).ok());
  EXPECT_EQ(solver->Factor(ocp.system).status, FactorStatus::kOk);
  Eigen::MatrixXd solution(ocp.rhs.rows(), 1);
  EXPECT_TRUE(solver->Solve(ocp.rhs, solution).accurate);
  const Index x = ocp.offsets->stages.back().x;
  EXPECT_NEAR(solution(x), 1e-9, 1e-15);
  EXPECT_NEAR(solution(x + 1), 2e-9, 1e-15);
}

// A terminal constraint that holds a state at its bound, as in many control
// problems: the barrier term of that state grows without limit, although the
// state cannot move. It must not drown the rest of the cost to go.
TEST(HostileSystemsTest, HugeBarrierTermsOnDeterminedStates) {
  for (const double sigma : {1e8, 1e14, 1e20}) {
    SCOPED_TRACE(sigma);
    DoubleIntegrator ocp(30, 0.1, 1.0, false);
    ocp.system.diagonal[ocp.offsets->stages.back().x] = sigma;
    ocp.rhs.bottomRows(2) << 0.0, 1.0;
    auto solver = MakeRiccati();
    ASSERT_TRUE(solver->Analyze(ocp.system).ok());
    EXPECT_EQ(solver->Factor(ocp.system).status, FactorStatus::kOk);
    solver->set_refinement({.max_refinements = 0});
    Eigen::MatrixXd actual(ocp.rhs.rows(), 1);
    EXPECT_LT(solver->Solve(ocp.rhs, actual).error, 1e-10);
    // The term does not matter, so neither may its size.
    DoubleIntegrator plain(30, 0.1, 1.0, false);
    plain.rhs = ocp.rhs;
    Eigen::MatrixXd expected(ocp.rhs.rows(), 1);
    ASSERT_TRUE(solver->Analyze(plain.system).ok());
    EXPECT_EQ(solver->Factor(plain.system).status, FactorStatus::kOk);
    solver->Solve(plain.rhs, expected);
    const Index n = plain.system.num_steps();
    EXPECT_LT((actual - expected).topRows(n).norm(),
              1e-10 * expected.topRows(n).norm());
  }
}

struct Units {
  Eigen::VectorXd steps;  // The old variable is this times the new one.
  Eigen::VectorXd rows;   // The new row is this times the old one.
};

// Rewrites a system in other units.
void Rescale(const Units& units, riccati::RandomOcp& ocp) {
  const OcpOffsets& o = *ocp.offsets;
  const Index np = o.num_parameters;
  ocp.jacobian.initial() =
      units.rows.head(o.num_initial_rows).asDiagonal() *
      ocp.jacobian.initial() *
      units.steps.segment(o.stages[0].x, o.stages[0].nx).asDiagonal();
  for (size_t k = 0; k < o.stages.size(); ++k) {
    const StageOffsets& s = o.stages[k];
    Eigen::VectorXd c(s.nx + s.nu + np);
    c << units.steps.segment(s.x, s.nx + s.nu),
        units.steps.segment(o.parameters, np);
    const auto r =
        units.rows.segment(s.dynamics, s.num_dynamics + s.num_constraints);
    ocp.jacobian.stage(k) =
        r.asDiagonal() * ocp.jacobian.stage(k) * c.asDiagonal();
    ocp.hessian.stage(k) =
        c.asDiagonal() * ocp.hessian.stage(k) * c.asDiagonal();
    if (s.num_dynamics == 0) continue;
    const StageOffsets& next = o.stages[k + 1];
    ocp.jacobian.next_state(k) =
        r.head(s.num_dynamics).asDiagonal() * ocp.jacobian.next_state(k) *
        units.steps.segment(next.x, next.nx).asDiagonal();
  }
  ocp.system.diagonal.array() *= units.steps.array().square();
  ocp.system.d.array() *= units.rows.array().square();
}

// Statuses and solutions must not depend on units. Rows of each stage may be
// repeated in another combination, which has to be noticed in any units.
struct Outcomes {
  int ok = 0;
  int singular = 0;
  int wrong_inertia = 0;
};
Outcomes CheckUnits(const riccati::RandomOcpOptions& options, int count,
                    bool dependent, int first_seed = 0) {
  Outcomes outcomes;
  for (int seed = first_seed; seed < first_seed + count; ++seed) {
    SCOPED_TRACE(seed);
    riccati::RandomOcp plain(options, seed);
    riccati::RandomOcp scaled(options, seed);
    if (dependent) {
      for (riccati::RandomOcp* ocp : {&plain, &scaled}) {
        for (size_t k = 0; k < ocp->offsets->stages.size(); ++k) {
          const StageOffsets& s = ocp->offsets->stages[k];
          if (s.num_constraints < 2) continue;
          auto j = ocp->jacobian.stage(k);
          const Index last = j.rows() - 1;
          j.row(last) = -0.7 * j.row(last - 1);
          if (s.num_constraints > 2) j.row(last) += 0.4 * j.row(last - 2);
        }
      }
    }
    const Index n = plain.system.num_steps();
    const Index m = plain.system.num_rows();
    const auto draw = [&](Index size) {
      return Eigen::VectorXd::NullaryExpr(
                 size, [&] { return std::pow(10.0, plain.Uniform(-6.0, 6.0)); })
          .eval();
    };
    const Units units{draw(n), draw(m)};
    Rescale(units, scaled);
    const Eigen::MatrixXd rhs = plain.RandomMatrix(n + m, 1);
    Eigen::MatrixXd scaled_rhs = rhs;
    for (Index j = 0; j < n; ++j) {
      scaled_rhs(j) *=
          plain.system.is_pinned(j) ? 1.0 / units.steps[j] : units.steps[j];
    }
    for (Index i = 0; i < m; ++i) {
      const bool inactive = plain.system.kinds[i] == RowKind::kInactive;
      scaled_rhs(n + i) *= inactive ? 1.0 / units.rows[i] : units.rows[i];
    }
    auto a = MakeRiccati();
    auto b = MakeRiccati();
    EXPECT_TRUE(a->Analyze(plain.system).ok());
    EXPECT_TRUE(b->Analyze(scaled.system).ok());
    const FactorStatus status = a->Factor(plain.system).status;
    // A system can be singular and have the wrong inertia. Which one is found
    // first is up to roundoff.
    EXPECT_EQ(b->Factor(scaled.system).status == FactorStatus::kOk,
              status == FactorStatus::kOk);
    outcomes.ok += status == FactorStatus::kOk;
    outcomes.singular += status == FactorStatus::kSingular;
    outcomes.wrong_inertia += status == FactorStatus::kWrongInertia;
    if (status != FactorStatus::kOk) continue;
    Eigen::MatrixXd expected(n + m, 1), actual(n + m, 1);
    a->Solve(rhs, expected);
    b->Solve(scaled_rhs, actual);
    actual.col(0).head(n).array() *= units.steps.array();
    actual.col(0).tail(m).array() *= units.rows.array();
    EXPECT_LT((actual - expected).lpNorm<Eigen::Infinity>(),
              1e-6 * (1.0 + expected.lpNorm<Eigen::Infinity>()));
  }
  return outcomes;
}

TEST(HostileSystemsTest, UnitsDoNotMatter) {
  riccati::RandomOcpOptions options;
  options.max_constraints = 2;
  options.max_controls = 4;
  options.state_only = 0.3;
  options.max_parameters = 2;
  options.fixed_initial = 0.6;
  options.next_state = riccati::RandomOcpOptions::NextState::kDiagonal;
  options.row_kinds = {RowKind::kExact};
  Outcomes outcomes = CheckUnits(options, 1000, false);
  EXPECT_GT(outcomes.ok, 200);
  EXPECT_GT(outcomes.singular, 100);

  // kRegularized twice: the seeds below draw the intended systems only from
  // this list.
  options.row_kinds = {RowKind::kExact, RowKind::kRegularized,
                       RowKind::kRegularized, RowKind::kInactive};
  options.regularized_dynamics = 0.2;
  options.pinned = 0.05;
  options.next_state = riccati::RandomOcpOptions::NextState::kGeneral;
  options.min_curvature = -0.2;
  options.d_spread = 4.0;
  outcomes = CheckUnits(options, 1000, false);
  EXPECT_GT(outcomes.ok, 200);
  EXPECT_GT(outcomes.wrong_inertia, 50);

  // Regularizing the exact rows would hide the wrong inertia of these in some
  // units.
  for (const int seed :
       {4200536, 4600292, 4700495, 5100228, 5400854, 5600078}) {
    EXPECT_EQ(CheckUnits(options, 1, false, seed).wrong_inertia, 1);
  }
}

TEST(HostileSystemsTest, DependentRowsAreFoundInAnyUnits) {
  riccati::RandomOcpOptions options;
  options.uniform = true;
  options.max_states = 6;
  options.max_controls = 4;
  options.max_constraints = 3;
  options.max_parameters = 1;
  options.row_kinds = {RowKind::kExact};
  for (const double state_only : {0.0, 1.0}) {
    options.state_only = state_only;
    const Outcomes outcomes = CheckUnits(options, 300, true);
    EXPECT_EQ(outcomes.ok, 0);
    EXPECT_EQ(outcomes.singular, 300);
  }
}

}  // namespace
}  // namespace slop
