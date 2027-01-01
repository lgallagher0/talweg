// Backward and forward recursion over the stages of a control problem.
//
// Notation, for stage k with state x, controls u, parameters p and next state
// x+:
//
//   dynamics     A x + B u + E p + N x+ - D y = r
//   cost to go   V(x, p) = 1/2 [x; p]' P [x; p] - q' [x; p],
//                subject to the leftover rows G [x; p] = g
//
// N is usually -I. In general the recursion replaces x+ by t = -N x+, so that
// t = A x + B u + E p - r when D = 0, and rewrites P, q and G for t. The
// multiplier of the dynamics is then the gradient of the cost to go,
//   y = P_t t + G_t' mu - q_t,
// where mu are the multipliers of the leftover rows.
//
// Regularized dynamics are one more minimization between two stages:
//   minimize over v   1/2 v' v + V(a - D^1/2 v),   a = A x + B u + E p - r,
// whose solution v = D^1/2 y satisfies the row above. Unlike P (I + D P)^-1,
// this also covers leftover rows, and dynamics that are only partly
// regularized.
//
// Parameters are carried along as states that never change, which is the
// bordered system: P_xp holds the extra right-hand sides, and P_pp ends up as
// the Schur complement.
//
// Rows that many stages have to meet together, such as a given last state, are
// met here by the last controls that can. Those may be enormous, and then P is
// too, and drowns the Hessian of the stages before. If a pivot is then not
// positive, or the solution inaccurate, everything is factored again with a
// small D on the stages' exact rows, which spreads them over all controls.
// Refinement removes its effect. A pinned state counts as the exact row dx = 0.
//
// Every step is an Elimination: stages eliminate u, regularized dynamics v, the
// first state x_0, and the end p.

#include "slop/riccati/riccati.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "slop/riccati/elimination.h"
#include "slop/riccati/kernels.h"
#include "slop/riccati/plain_stage.h"

namespace slop {
namespace {

using riccati::Arenas;
using riccati::Block;
using riccati::ConstMatrixMap;
using riccati::ConstVectorMap;
using riccati::Elimination;
using riccati::Mat;
using riccati::MatrixMap;
using riccati::PivotStatus;
using riccati::SizedRows;
using riccati::VectorMap;

// Rows or variables of one kind, as indices within their stage.
struct IndexList {
  int* data = nullptr;
  Index size = 0;
  int operator[](Index i) const { return data[i]; }
  void Add(Index i) { data[size++] = static_cast<int>(i); }
};

// The cost to go at the start of a stage, as the stage before sees it: a
// function of t and p. Has n = nx rows and nz = nx + np columns.
struct CostToGo {
  Index ng = 0;
  double* p = nullptr;       // n x nz: [P_tt, P_tp].
  double* g = nullptr;       // ng x nz.
  double* g_size = nullptr;  // As in SizedRows.
  // Vectors.
  double* q = nullptr;      // n.
  double* g_rhs = nullptr;  // ng.
};

struct Stage {
  // A stage without complications uses this instead of `controls`.
  bool is_plain = false;
  riccati::PlainStage plain;
  riccati::PlainStageMethods plain_methods;

  // -- The stage itself.
  IndexList exact, relaxed, condensed;
  IndexList pinned_x, pinned_u;
  double* d_relaxed = nullptr;
  Elimination controls;
  // The rows left over after choosing the controls, followed by dx = 0 for each
  // pinned state. transform * rows = [G; 0], where G has num_kept rows and the
  // identity in the columns `basis`: each row determines one state.
  Index num_leftover = 0;
  Index num_kept = 0;
  int* basis = nullptr;
  double* transform = nullptr;  // num_leftover x num_leftover.
  // Those states are then substituted in the cost to go, which leaves nothing
  // in their rows and columns of P. A state that a terminal constraint holds at
  // its bound has an enormous barrier term, and would otherwise drown the rest.
  double* g = nullptr;          // num_kept x nz.
  double* p_basis = nullptr;    // nz x num_kept: columns of P before that.
  double* p_reduced = nullptr;  // p_basis - G' P_bb.
  double* q_basis = nullptr;    // A vector of num_kept.

  // -- The link from the stage before to this one. Unused at stage 0.
  double* t_to_x = nullptr;  // -N^-1, n x n. Null if N = -I.
  CostToGo cost;
  // -I and exact, so that the stage before can be plain.
  bool link_is_plain = false;
  // Regularized dynamics. Without them, `smoothed` points to the same memory as
  // `cost`.
  bool is_smoothed = false;
  IndexList smoothed_rows;
  double* sqrt_d = nullptr;
  Elimination smoothing;
  CostToGo smoothed;
};

#ifndef NDEBUG
// Of everything that KktSystem::same_rows promises not to have changed.
uint64_t RowsDigest(const KktSystem& system) {
  uint64_t digest = 14695981039346656037u;  // FNV-1a.
  const auto add = [&](uint64_t bits) {
    digest = (digest ^ bits) * 1099511628211u;
  };
  for (const double v : system.jacobian->values()) {
    add(std::bit_cast<uint64_t>(v));
  }
  for (const RowKind kind : system.kinds) add(static_cast<uint64_t>(kind));
  for (const unsigned char pinned : system.pinned) add(pinned);
  add(std::bit_cast<uint64_t>(system.dual_regularization));
  return digest;
}
#endif

// D of an exact row in the second factorization, relative to the row's entry in
// the Schur complement (see MeasureRelaxation). Refinement needs it to be well
// below 1. But J' D^-1 J leaves roundoff of 1e-16 / kRelaxation in the Hessian,
// relative to what it costs to meet the row.
constexpr double kRelaxation = 1e-11;
// Growth of the cost to go from which trouble may be roundoff. Without
// a second try, InteriorPoint fails on linear chains of 6 to 8 integrators with
// given ends (see TerminalStatesFarFromTheirControls).
constexpr double kSuspiciousGrowth = 1e10;

class Riccati final : public KktSolver {
 public:
  absl::Status Analyze(const KktSystem& system) override;
  const FeedbackGains* gains() const override;

 protected:
  FactorResult DoFactor(const KktSystem& system) override;
  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override;
  bool ImproveFactors(const KktSystem& system) override;

 private:
  // Whether roundoff may be why a pivot is not positive, or a solution poor.
  bool is_suspicious() const {
    return met_exact_rows_ && growth_ > kSuspiciousGrowth;
  }
  // Exact rows and pinned states of stages get a small D if `relax`. See
  // KktSystem::same_rows.
  PivotStatus FactorStages(bool relax, bool same_rows);
  PivotStatus FactorAll(bool relax, bool same_rows);
  // Sets relaxed_d_ and relaxed_pin_d_.
  void MeasureRelaxation();
  bool IsPlain(Index k) const;
  PivotStatus FactorPlainStage(Index k);
  PivotStatus FactorStage(Index k);
  void LoadHessian(Index k, MatrixMap m);
  void AddNextCost(Index k, const CostToGo& cost,
                   const riccati::SparseColumns* sparse_f, MatrixMap m);
  static Index UserColumn(const StageOffsets& s, Index j);
  void CopyRows(Index k, const IndexList& list, MatrixMap to) const;
  void AddCondensedRows(Index k, MatrixMap m);
  void BuildExactRows(Index k, const CostToGo& cost,
                      riccati::SparseColumns* sparse_f, const SizedRows& to);
  // Fills row_size_, which MeasureControls and MeasureStates need.
  void MeasureRows(Index k);
  void MeasureControls(Index k);
  void MeasureStates(Index k, const ConstMatrixMap& rows);
  // Solves the leftover rows for some of the states, and substitutes them in
  // P. Leaves G in leftover_.
  void ReduceByLeftover(const SizedRows& rows, MatrixMap p, Stage* stage);
  // Whether x_k+1 enters the dynamics of stage k as -I.
  bool IsMinusIdentity(Index k) const;
  // Whether x_k enters the dynamics before it as -I, and those are exact.
  bool HasPlainLink(Index k) const;
  // Sets `inverse` to that of -N, where x_k+1 enters as N. False if it cannot.
  bool InvertNext(Index k, MatrixMap inverse);
  // Rewrites the cost to go of stage k for the stage before.
  PivotStatus Link(Index k);
  PivotStatus Smooth(Index k);
  PivotStatus FactorFirstState();
  PivotStatus FactorParameters();

  void SolveColumn(double* v);
  void BackwardStage(Index k, const double* v);
  void ForwardStage(Index k, double* v);

  IndexList ListRows(Index first, Index count, RowKind kind);
  IndexList ListPinned(Index first, Index count);
  // The dynamics rows of stage k, over [x, u, p].
  ConstMatrixMap Dynamics(Index k) const {
    const auto block = system_->jacobian->stage(k);
    return ConstMatrixMap(block.data(), ocp_.stages[k].num_dynamics,
                          block.cols(),
                          Eigen::OuterStride<>(block.outerStride()));
  }

  // The first rows of stage k's block: the dynamics, then the constraints.
  ConstMatrixMap StageRows(Index k, Index num_rows) const {
    const auto block = system_->jacobian->stage(k);
    return ConstMatrixMap(block.data(), num_rows, block.cols(),
                          Eigen::OuterStride<>(block.outerStride()));
  }

  OcpOffsets ocp_{OcpLayout()};
  Index np_ = 0;
  Index num_stages_ = 0;

  const KktSystem* system_ = nullptr;
  bool factored_ = false;
  bool dependent_rows_ = false;
  bool relax_ = false;
  // D of the stages' exact rows and of their pinned states, if relax_.
  Eigen::VectorXd relaxed_d_, relaxed_pin_d_;
  bool met_exact_rows_ = false;  // Whether a stage had any, so far.
  // The largest diagonal entries of the stages' own Hessians so far, and of the
  // costs to go relative to them.
  double largest_hessian_ = 0.0;
  double growth_ = 0.0;

  Arenas arenas_;
  riccati::RowTape tape_;
  bool tape_relax_ = false;  // `relax` when the tape was started.
  // Regularized dynamics scale the rows that are left over by D^1/2, and all
  // stages before inherit them. Nothing else on the tape depends on D: other
  // regularized rows never join the exact ones.
  bool tape_has_d_ = false;
  Eigen::VectorXd tape_d_;  // D of the last factorization.
#ifndef NDEBUG
  uint64_t rows_digest_ = 0;  // Of the last complete factorization.
#endif
  std::vector<Stage> stages_;
  Elimination first_state_;
  IndexList initial_exact_, initial_regularized_;
  double* initial_d_ = nullptr;
  Elimination parameters_;
  IndexList pinned_p_;
  // Rows left over from the first state, which involve only parameters.
  Index num_p_leftover_ = 0;
  Index num_p_kept_ = 0;
  int* p_kept_ = nullptr;

  // Workspace of a factorization. The stage being factored lives here, and only
  // what a solve needs goes to the arenas.
  Eigen::VectorXd m_, m2_, e_, e_size_, c_, w_, column_size_, row_size_,
      pivot_work_, leftover_, leftover_size_, leftover_copy_,
      leftover_size_copy_, sparse_value_;
  std::vector<int> sparse_start_, sparse_row_;
  Index measured_stage_ = -1;     // The one that row_size_ is of.
  const double* cost_ = nullptr;  // P of the last factored stage.
  Index cost_stride_ = 0;
  Eigen::MatrixXd p_pp_;  // The last block of P, for the stage before.

  // Workspace of a solve. In the backward pass q_, gamma_ and raw_ are the
  // state's and the parameters' part of q and the right-hand sides of the
  // leftover rows; in the forward pass raw_ has the leftover rows' multipliers.
  Eigen::VectorXd r_z_, x_, e_rhs_, c_rhs_, y_e_, y_c_, a_, t_, gamma_, q_,
      raw_, work_;
  Eigen::VectorXd h_;  // By row of a stage's block.

  mutable FeedbackGains gains_;
  mutable Eigen::VectorXd gain_, gain_work_;
  mutable bool gains_valid_ = false;
};

IndexList Riccati::ListRows(Index first, Index count, RowKind kind) {
  IndexList list{arenas_.indices.Take(count), 0};
  for (Index i = 0; i < count; ++i) {
    if (system_->kinds[first + i] == kind) list.Add(i);
  }
  return list;
}

IndexList Riccati::ListPinned(Index first, Index count) {
  IndexList list;
  if (system_->pinned.empty()) return list;
  list.data = arenas_.indices.Take(count);
  for (Index i = 0; i < count; ++i) {
    if (system_->pinned[first + i]) list.Add(i);
  }
  return list;
}

absl::Status Riccati::Analyze(const KktSystem& system) {
  if (system.jacobian == nullptr || !system.jacobian->is_ocp()) {
    return absl::InvalidArgumentError(
        "The Riccati solver needs the layout of a control problem");
  }
  if (system.hessian != nullptr && !system.hessian->is_ocp()) {
    return absl::InvalidArgumentError(
        "The Riccati solver needs a Hessian with the layout of a control "
        "problem");
  }
  if (system.low_rank != nullptr) {
    return absl::InvalidArgumentError(
        "The Riccati solver does not support low_rank. Wrap it in WithLowRank");
  }
  ocp_ = system.jacobian->ocp();
  np_ = ocp_.num_parameters;
  num_stages_ = static_cast<Index>(ocp_.stages.size());
  if (num_stages_ == 0) {
    return absl::InvalidArgumentError("A control problem needs a stage");
  }
  stages_.assign(num_stages_, Stage());
  for (Index k = 0; k < num_stages_; ++k) {
    const StageOffsets& s = ocp_.stages[k];
    stages_[k].plain_methods = riccati::GetPlainStageMethods(s.nx, s.nu);
  }

  // Upper limits, for every combination of row kinds and ranks.
  const Index nx0 = ocp_.stages[0].nx;
  const Index ni = ocp_.num_initial_rows;
  const Index first_exact = ni + nx0 + np_;
  Index doubles = Elimination::MaxFactors(nx0, np_, first_exact, ni) + ni + 1 +
                  Elimination::MaxFactors(np_, 0, np_, 0);
  Index vectors = Elimination::MaxVectors(nx0, first_exact, ni) +
                  Elimination::MaxVectors(np_, np_, 0);
  Index indices = Elimination::MaxIndices(nx0, ni) + 2 * (ni + 1) +
                  (first_exact + 1) + Elimination::MaxIndices(np_, 0) + np_ + 1;
  Index taped_numbers = riccati::RowTape::MaxNumbers(first_exact, nx0 + np_) +
                        riccati::RowTape::MaxNumbers(np_, np_);
  Index taped_indices =
      riccati::RowTape::MaxIndices(nx0) + riccati::RowTape::MaxIndices(np_);
  Index max_n = nx0 + np_;        // Variables of one elimination.
  Index max_nz = nx0 + np_;       // State and parameters.
  Index max_exact = first_exact;  // Exact rows of one elimination.
  Index max_c = ni;               // Its regularized rows.
  Index max_leftover = first_exact;
  Index max_plain = 0;
  Index max_rows = 0;  // Of a stage's block.
  for (Index k = 0; k < num_stages_; ++k) {
    const StageOffsets& s = ocp_.stages[k];
    const Index nx = s.nx;
    const Index nz = nx + np_;
    const Index nc = s.num_constraints;
    const Index incoming = k + 1 < num_stages_ ? s.num_dynamics + np_ : 0;
    const Index exact = nc + incoming;
    const Index leftover = exact + nx;
    doubles += Elimination::MaxFactors(s.nu, nz, exact, nc) + nc + 1;
    vectors += Elimination::MaxVectors(s.nu, exact, nc);
    indices += Elimination::MaxIndices(s.nu, nc) + 3 * (nc + 1) + (nx + 1) +
               (s.nu + 1) + 2 * (nz + 1);
    doubles += leftover * leftover + 3 * (nz * nz + 1) + 1;
    vectors += nz + 1;
    // The controls, the leftover rows and the link.
    taped_numbers += riccati::RowTape::MaxNumbers(exact, s.nu + nz) +
                     riccati::RowTape::MaxNumbers(leftover, nz) +
                     riccati::RowTape::MaxNumbers(nz, nx + nz);
    taped_indices += riccati::RowTape::MaxIndices(s.nu) +
                     riccati::RowTape::MaxIndices(nz) +
                     riccati::RowTape::MaxIndices(nx);
    // The link, with two costs.
    doubles += 2 * (nx * nx + 1) + 2 * (nx * nz + 2 * nz * nz + 3) + (nx + 1) +
               Elimination::MaxFactors(nx, nz, nz, 0);
    vectors += 2 * (2 * nx + nz + 2) + Elimination::MaxVectors(nx, nz, 0);
    indices += Elimination::MaxIndices(nx, 0) + nx + 1;
    max_n = std::max({max_n, s.nu + nz, nx + nz});
    max_nz = std::max(max_nz, nz);
    max_exact = std::max({max_exact, exact, nz});
    max_c = std::max(max_c, nc);
    max_rows = std::max(max_rows, s.num_dynamics + nc);
    max_leftover = std::max(max_leftover, leftover);
    max_plain = std::max(max_plain, riccati::PlainStageWorkSize(nx, s.nu, nc));
  }
  arenas_.factors.Reserve(doubles);
  arenas_.vectors.Reserve(vectors);
  arenas_.indices.Reserve(indices);
  tape_.Reserve(taped_numbers, taped_indices);
  tape_d_.resize(system.num_rows());
  relaxed_d_.resize(system.num_rows());
  relaxed_pin_d_.resize(system.num_steps());

  m_.resize(std::max(max_n * max_n, max_plain));
  m2_.resize(max_n * max_n);
  e_.resize(max_exact * max_n);
  e_size_.resize(max_exact * max_n);
  c_.resize(max_c * max_n);
  w_.resize(max_n * max_n);
  sparse_value_.resize(max_n * max_n);
  sparse_row_.resize(max_n * max_n);
  sparse_start_.resize(max_n + 1);
  column_size_.resize(max_n);
  row_size_.resize(max_rows);
  h_.resize(max_rows);
  const Index max_pivot_rows = std::max(max_leftover, max_exact);
  pivot_work_.resize(riccati::PivotWork(max_pivot_rows, 0, 0));
  leftover_.resize(max_leftover * max_nz);
  leftover_size_.resize(max_leftover * max_nz);
  leftover_copy_.resize(max_leftover * max_nz);
  leftover_size_copy_.resize(max_leftover * max_nz);
  p_pp_.resize(np_, np_);

  r_z_.resize(max_n);
  a_.resize(max_n);
  x_.resize(max_nz);
  t_.resize(max_nz);
  q_.resize(max_nz);
  gamma_.resize(np_);
  e_rhs_.resize(max_exact);
  y_e_.resize(max_exact);
  c_rhs_.resize(max_c);
  y_c_.resize(max_c);
  raw_.resize(max_leftover);
  work_.resize(max_n + max_exact);

  gains_.state.resize(num_stages_);
  gains_.parameters.resize(num_stages_);
  for (Index k = 0; k < num_stages_; ++k) {
    gains_.state[k].resize(ocp_.stages[k].nu, ocp_.stages[k].nx);
    gains_.parameters[k].resize(ocp_.stages[k].nu, np_);
  }
  gain_.resize(max_n * max_nz);
  gain_work_.resize((2 * max_n + max_c) * max_nz);
  return absl::OkStatus();
}

FactorResult Riccati::DoFactor(const KktSystem& system) {
  system_ = &system;
  dependent_rows_ = false;
#ifndef NDEBUG
  const uint64_t digest = RowsDigest(system);
  eigen_assert(!system.same_rows || digest == rows_digest_);
  rows_digest_ = digest;
#endif
  PivotStatus status = FactorAll(
      false, system.same_rows && (!tape_has_d_ || tape_d_ == system.d));
  if (status == PivotStatus::kNotPositive && is_suspicious()) {
    // It may be roundoff. With J' D^-1 J added, the Hessian is positive
    // definite only if it is on the null space of the rows. But that term may
    // also hide a small negative direction in roundoff, so this is not for
    // every system.
    status = FactorAll(true, false);
  }
  if (status == PivotStatus::kNotFinite) {
    return {FactorStatus::kFailed, std::nullopt};
  }
  if (status == PivotStatus::kNotPositive) {
    return {FactorStatus::kWrongInertia, std::nullopt};
  }
  // Dependent rows are left out and get zero multipliers. That is exact if they
  // are consistent. If not, the residual of the target system shows it.
  if (dependent_rows_ && system.dual_regularization == 0.0) {
    return {FactorStatus::kSingular, std::nullopt};
  }
  return {FactorStatus::kOk, std::nullopt};
}

// The same roundoff can leave all pivots positive, and only the solution shows
// that they were useless.
bool Riccati::ImproveFactors(const KktSystem&) {
  if (relax_ || !is_suspicious()) return false;
  if (FactorAll(true, false) == PivotStatus::kOk) return true;
  FactorAll(false, false);  // Those of the solution that is kept.
  return false;
}

PivotStatus Riccati::FactorStages(bool relax, bool same_rows) {
  const bool keep = same_rows && relax == tape_relax_;
  tape_.Rewind(keep);
  tape_has_d_ = keep && tape_has_d_;
  tape_d_ = system_->d;
  tape_relax_ = relax_ = relax;
  if (relax) MeasureRelaxation();
  measured_stage_ = -1;
  met_exact_rows_ = false;
  largest_hessian_ = growth_ = 0.0;
  factored_ = false;
  gains_valid_ = false;
  arenas_.factors.Clear();
  arenas_.vectors.Clear();
  arenas_.indices.Clear();
  for (Index k = num_stages_ - 1; k >= 0; --k) {
    PivotStatus status = IsPlain(k) ? FactorPlainStage(k) : FactorStage(k);
    if (status == PivotStatus::kOk && k > 0 && !stages_[k].link_is_plain) {
      status = Link(k);
    }
    if (status != PivotStatus::kOk) return status;
  }
  return PivotStatus::kOk;
}

// The Schur complement J H^-1 J' has the units of D. Its entry for a row is the
// variance of J z if z has covariance H^-1. That is a Kalman filter over the
// stages: the controls are noise of covariance R^-1, and the costs of the
// states before are measurements. An estimate will do, so only the diagonal of
// H counts, parameters do not vary, and the other rows and the cost of the
// row's own state are left out.
void Riccati::MeasureRelaxation() {
  const auto curvature = [&](Index k, Index j) {
    const double diagonal = system_->diagonal[ocp_.stages[k].x + j];
    if (system_->hessian == nullptr) return diagonal;
    return diagonal + system_->hessian->stage(k)(j, j);
  };
  const auto inverse = [](double h) { return h != 0.0 ? 1.0 / h : 0.0; };
  // `other` is for what the controls cannot move.
  const auto relaxation = [](double variance, double other) {
    return kRelaxation * (variance > 0.0 ? variance : other);
  };
  for (Index k = 0; k < num_stages_; ++k) {
    const StageOffsets& s = ocp_.stages[k];
    const Index nx = s.nx;
    const Index n = nx + s.nu;
    // Of [x, u].
    MatrixMap covariance = Mat(m_.data(), n, n);
    covariance.setZero();
    if (k > 0) {
      covariance.topLeftCorner(nx, nx) = Mat(m2_.data(), nx, nx);
    }
    const bool is_free = k == 0 && ocp_.num_initial_rows < nx;
    for (Index j = is_free ? 0 : nx; j < n; ++j) {
      if (system_->is_pinned(s.x + j)) continue;
      covariance(j, j) = inverse(std::abs(curvature(k, j)));
    }

    const auto rows = system_->jacobian->stage(k).middleRows(s.num_dynamics,
                                                             s.num_constraints);
    VectorMap moved(column_size_.data(), n);
    for (Index j = 0; j < nx; ++j) {
      relaxed_pin_d_[s.x + j] = relaxation(covariance(j, j), 1.0);
    }
    for (Index i = 0; i < s.num_constraints; ++i) {
      const auto row = rows.row(i);
      moved.noalias() = covariance * row.head(n).transpose();
      const double size = row.squaredNorm();
      relaxed_d_[s.constraints + i] =
          relaxation(row.head(n).dot(moved), size > 0.0 ? size : 1.0);
    }
    if (k + 1 == num_stages_) return;

    for (Index j = 0; j < nx; ++j) {
      const double h = curvature(k, j);
      if (h <= 0.0) continue;
      moved = covariance.col(j);
      riccati::SymmetricUpdate(-1.0 / (1.0 / h + moved[j]),
                               Mat(moved.data(), n, 1), covariance);
      riccati::Mirror(covariance);
    }

    const Index next_nx = s.num_dynamics;
    MatrixMap f = Mat(sparse_value_.data(), next_nx, n);
    if (IsMinusIdentity(k)) {
      f = Block(Dynamics(k), 0, 0, next_nx, n);
    } else {
      MatrixMap t_to_x = Mat(m2_.data(), next_nx, next_nx);
      if (!InvertNext(k, t_to_x)) return;  // So does Link().
      f.setZero();
      riccati::MultiplyAdd(1.0, t_to_x, Block(Dynamics(k), 0, 0, next_nx, n),
                           f);
    }
    MatrixMap f_covariance = Mat(w_.data(), next_nx, n);
    f_covariance.setZero();
    riccati::MultiplyAdd(1.0, f, covariance, f_covariance);
    MatrixMap next = Mat(m2_.data(), next_nx, next_nx);
    next.setZero();
    riccati::MultiplyTransposedAddLower(1.0, f_covariance, f, next, m_.data());
    riccati::Mirror(next);
  }
}

PivotStatus Riccati::FactorAll(bool relax, bool same_rows) {
  const PivotStatus stages = FactorStages(relax, same_rows);
  if (stages != PivotStatus::kOk) return stages;
  const PivotStatus status = FactorFirstState();
  if (status != PivotStatus::kOk) return status;
  const PivotStatus last = FactorParameters();
  factored_ = last == PivotStatus::kOk;
  return last;
}

bool Riccati::IsPlain(Index k) const {
  const StageOffsets& s = ocp_.stages[k];
  if (np_ > 0) return false;
  if (k + 1 < num_stages_) {
    const Stage& next = stages_[k + 1];
    if (s.num_dynamics != s.nx || next.cost.ng > 0 || next.is_smoothed ||
        next.t_to_x != nullptr) {
      return false;
    }
  }
  for (Index i = 0; i < s.num_constraints; ++i) {
    const RowKind kind = system_->kinds[s.constraints + i];
    if (kind != RowKind::kRegularized && kind != RowKind::kInactive)
      return false;
  }
  if (!system_->pinned.empty()) {
    for (Index j = 0; j < s.nx + s.nu; ++j) {
      if (system_->pinned[s.x + j]) return false;
    }
  }
  return true;
}

bool Riccati::IsMinusIdentity(Index k) const {
  const auto next = system_->jacobian->next_state(k);
  const bool is_diagonal = system_->jacobian->next_is_diagonal(k);
  for (Index j = 0; j < next.cols(); ++j) {
    if (next(j, j) != -1.0) return false;
    for (Index i = 0; !is_diagonal && i < next.rows(); ++i) {
      if (i != j && next(i, j) != 0.0) return false;
    }
  }
  return true;
}

bool Riccati::HasPlainLink(Index k) const {
  if (!IsMinusIdentity(k - 1)) return false;
  const RowKind* kinds = system_->kinds.data() + ocp_.stages[k - 1].dynamics;
  return std::all_of(kinds, kinds + ocp_.stages[k].nx,
                     [](RowKind kind) { return kind == RowKind::kExact; });
}

PivotStatus Riccati::FactorPlainStage(Index k) {
  Stage& stage = stages_[k];
  const StageOffsets& s = ocp_.stages[k];
  const auto jacobian = system_->jacobian->stage(k);
  stage.is_plain = true;
  stage.num_leftover = stage.num_kept = 0;
  stage.pinned_x = stage.pinned_u = IndexList();
  stage.condensed = {arenas_.indices.Take(s.num_constraints), 0};
  for (Index i = 0; i < s.num_constraints; ++i) {
    if (system_->kinds[s.constraints + i] == RowKind::kRegularized) {
      stage.condensed.Add(s.num_dynamics + i);
    }
  }
  riccati::PlainStage& plain = stage.plain;
  plain.nx = s.nx;
  plain.nu = s.nu;
  plain.last = k + 1 == num_stages_;
  if (system_->hessian != nullptr) {
    const auto hessian = system_->hessian->stage(k);
    plain.hessian = hessian.data();
    plain.hessian_stride = hessian.outerStride();
  } else {
    plain.hessian = nullptr;
  }
  plain.jacobian = jacobian.data();
  plain.jacobian_stride = jacobian.outerStride();
  plain.diagonal = system_->diagonal.data() + s.x;
  plain.rows = stage.condensed.data;
  plain.num_rows = stage.condensed.size;
  plain.num_constraints = s.num_constraints;
  plain.by_row = h_.data();
  plain.d = system_->d.data() + s.dynamics;
  plain.p_next = plain.last ? nullptr : stages_[k + 1].cost.p;
  plain.q_next = plain.last ? nullptr : stages_[k + 1].cost.q;
  plain.l = arenas_.factors.Take((s.nu + s.nx) * s.nu);
  plain.p = arenas_.factors.Take(s.nx * s.nx);
  plain.w = arenas_.vectors.Take(s.nu);
  cost_ = plain.p;
  cost_stride_ = s.nx;
  const PivotStatus status = stage.plain_methods.factor(plain, m_.data());

  // With nothing to transform, the stage before uses P where it is.
  stage.link_is_plain = k > 0 && HasPlainLink(k);
  if (stage.link_is_plain) {
    stage.t_to_x = nullptr;
    stage.is_smoothed = false;
    stage.cost.ng = 0;
    stage.cost.p = plain.p;
    stage.cost.g = nullptr;
    stage.cost.q = arenas_.vectors.Take(s.nx);
    stage.cost.g_rhs = nullptr;
    stage.smoothed = stage.cost;
  }
  return status;
}

// M starts as the Hessian. It is ordered [u, x, p], while the user's blocks are
// ordered [x, u, p].
void Riccati::LoadHessian(Index k, MatrixMap m) {
  const StageOffsets& s = ocp_.stages[k];
  const Index nx = s.nx;
  const Index nu = s.nu;
  const Index nxu = nx + nu;
  MatrixMap m_uu = Block(m, 0, 0, nu, nu);
  MatrixMap m_xu = Block(m, nu, 0, nx, nu);
  MatrixMap m_xx = Block(m, nu, nu, nx, nx);
  MatrixMap m_pu = Block(m, nxu, 0, np_, nu);
  MatrixMap m_px = Block(m, nxu, nu, np_, nx);
  MatrixMap m_pp = Block(m, nxu, nxu, np_, np_);

  if (system_->hessian != nullptr) {
    const auto h = system_->hessian->stage(k);
    m_uu = h.block(nx, nx, nu, nu);
    m_xu = h.block(nx, 0, nu, nx).transpose();
    m_xx = h.topLeftCorner(nx, nx);
    if (np_ > 0) {
      m_pu = h.block(nxu, nx, np_, nu);
      m_px = h.block(nxu, 0, np_, nx);
      m_pp = h.block(nxu, nxu, np_, np_);
    }
  } else {
    m.setZero();
  }
  for (Index j = 0; j < nu; ++j) m(j, j) += system_->diagonal[s.u + j];
  for (Index j = 0; j < nx; ++j) {
    m(nu + j, nu + j) += system_->diagonal[s.x + j];
  }
}

// Adds F' P F, for the dynamics F. `sparse_f` may be null.
void Riccati::AddNextCost(Index k, const CostToGo& cost,
                          const riccati::SparseColumns* sparse_f, MatrixMap m) {
  const StageOffsets& s = ocp_.stages[k];
  const Index nx = s.nx;
  const Index nu = s.nu;
  const Index nxu = nx + nu;
  const Index n = nxu + np_;
  const Index nt = s.num_dynamics;
  if (sparse_f != nullptr) {
    MatrixMap w = Mat(w_.data(), nt, n);
    w.setZero();
    MultiplyAdd(Mat(cost.p, nt, nt), *sparse_f, w);
    w.rightCols(np_) = Mat(cost.p, nt, nt + np_).rightCols(np_);
    MatrixMap w_transposed = Mat(m2_.data(), n, nt);
    w_transposed = w.transpose();
    TransposeMultiplyAddLower(*sparse_f, w_transposed, m);
    return;
  }
  const ConstMatrixMap f = Dynamics(k);
  const ConstMatrixMap p = Mat(cost.p, nt, nt + np_);
  MatrixMap w = Mat(w_.data(), nt, n);
  w.setZero();
  riccati::MultiplyAdd(1.0, Block(p, 0, 0, nt, nt), f, w);
  const ConstMatrixMap a = Block(f, 0, 0, nt, nx);
  const ConstMatrixMap b = Block(f, 0, nx, nt, nu);
  const MatrixMap w_x = Block(w, 0, 0, nt, nx);
  const MatrixMap w_u = Block(w, 0, nx, nt, nu);
  riccati::TransposeMultiplyAddLower(1.0, b, w_u, Block(m, 0, 0, nu, nu));
  riccati::TransposeMultiplyAdd(1.0, a, w_u, Block(m, nu, 0, nx, nu));
  riccati::TransposeMultiplyAddLower(1.0, a, w_x, Block(m, nu, nu, nx, nx));
  if (np_ > 0) {
    const MatrixMap m_pp = Block(m, nxu, nxu, np_, np_);
    const ConstMatrixMap f_p = Block(f, 0, nxu, nt, np_);
    const ConstMatrixMap p_tp = Block(p, 0, nt, nt, np_);
    MatrixMap w_p = Block(w, 0, nxu, nt, np_);
    w_p += p_tp;  // P_tt E + P_tp.
    riccati::TransposeMultiplyAdd(1.0, w_p, b, Block(m, nxu, 0, np_, nu));
    riccati::TransposeMultiplyAdd(1.0, w_p, a, Block(m, nxu, nu, np_, nx));
    riccati::TransposeMultiplyAdd(1.0, w_p, f_p, m_pp);
    riccati::TransposeMultiplyAdd(1.0, f_p, p_tp, m_pp);
  }
}

// The column of the user's blocks, over [x, u, p], that is number j of M.
Index Riccati::UserColumn(const StageOffsets& s, Index j) {
  return j < s.nu ? s.nx + j : j < s.nx + s.nu ? j - s.nu : j;
}

void Riccati::CopyRows(Index k, const IndexList& list, MatrixMap to) const {
  if (list.size == 0) return;  // The block may have no memory.
  const StageOffsets& s = ocp_.stages[k];
  const auto block = system_->jacobian->stage(k);
  const auto rows = block.bottomRows(s.num_constraints);
  for (Index j = 0; j < to.cols(); ++j) {
    const double* from = rows.data() + UserColumn(s, j) * rows.outerStride();
    for (Index i = 0; i < list.size; ++i) to(i, j) = from[list[i]];
  }
}

// Adds C' D^-1 C.
void Riccati::AddCondensedRows(Index k, MatrixMap m) {
  const Stage& stage = stages_[k];
  if (stage.condensed.size == 0) return;
  const StageOffsets& s = ocp_.stages[k];
  const Index n = m.cols();
  const auto block = system_->jacobian->stage(k);
  const auto rows = block.bottomRows(s.num_constraints);
  MatrixMap c_transposed = Mat(c_.data(), n, stage.condensed.size);
  double* scale = h_.data();
  for (Index i = 0; i < stage.condensed.size; ++i) {
    scale[i] = 1.0 / std::sqrt(system_->d[s.constraints + stage.condensed[i]]);
  }
  for (Index j = 0; j < n; ++j) {
    const double* from = rows.data() + UserColumn(s, j) * rows.outerStride();
    for (Index i = 0; i < stage.condensed.size; ++i) {
      c_transposed(j, i) = scale[i] * from[stage.condensed[i]];
    }
  }
  riccati::SymmetricUpdate(
      1.0, Block(c_transposed, 0, 0, n, stage.condensed.size), m);
}

// The stage's own exact rows, then those left over from the next stage, with
// the sizes of what their entries were summed from. Leaves the values of
// `sparse_f` as absolute values.
void Riccati::BuildExactRows(Index k, const CostToGo& cost,
                             riccati::SparseColumns* sparse_f,
                             const SizedRows& to) {
  const Stage& stage = stages_[k];
  const StageOffsets& s = ocp_.stages[k];
  const Index nt = s.num_dynamics;
  const Index n = to.value.cols();
  const auto block = system_->jacobian->stage(k);
  MatrixMap e = to.value;
  MatrixMap e_size = to.size;
  CopyRows(k, stage.exact, e);
  e_size.topRows(stage.exact.size) = e.topRows(stage.exact.size).cwiseAbs();
  if (cost.ng > 0 && sparse_f != nullptr) {
    MatrixMap g_f = Block(e, stage.exact.size, 0, cost.ng, n);
    g_f.setZero();
    MultiplyAdd(Mat(cost.g, cost.ng, nt), *sparse_f, g_f);
    g_f.rightCols(np_) = Mat(cost.g, cost.ng, nt + np_).rightCols(np_);
    for (int i = 0; i < sparse_f->start[n]; ++i) {
      sparse_f->value[i] = std::abs(sparse_f->value[i]);
    }
    MatrixMap g_f_size = Block(e_size, stage.exact.size, 0, cost.ng, n);
    g_f_size.setZero();
    MultiplyAdd(Mat(cost.g_size, cost.ng, nt), *sparse_f, g_f_size);
    g_f_size.rightCols(np_) =
        Mat(cost.g_size, cost.ng, nt + np_).rightCols(np_);
  } else if (cost.ng > 0) {
    const ConstMatrixMap g = Mat(cost.g, cost.ng, nt + np_);
    MatrixMap g_f = Mat(w_.data(), cost.ng, n);
    g_f.setZero();
    if (nt > 0) {
      riccati::MultiplyAdd(1.0, Block(g, 0, 0, cost.ng, nt), Dynamics(k), g_f);
    }
    g_f.rightCols(np_) += g.rightCols(np_);
    for (Index j = 0; j < n; ++j) {
      e.col(j).tail(cost.ng) = g_f.col(UserColumn(s, j));
    }
    const ConstMatrixMap g_size = Mat(cost.g_size, cost.ng, nt + np_);
    g_f.setZero();
    g_f.rightCols(np_) = g_size.rightCols(np_);
    for (Index j = 0; j < n; ++j) {
      for (Index t = 0; t < nt; ++t) {
        const double f = std::abs(block(t, j));
        if (f != 0.0) g_f.col(j) += f * g_size.col(t);
      }
    }
    for (Index j = 0; j < n; ++j) {
      e_size.col(j).tail(cost.ng) = g_f.col(UserColumn(s, j));
    }
  }
}

PivotStatus Riccati::FactorStage(Index k) {
  Stage& stage = stages_[k];
  stage.is_plain = false;
  stage.link_is_plain = false;
  const StageOffsets& s = ocp_.stages[k];
  const Index nx = s.nx;
  const Index nu = s.nu;
  const Index nxu = nx + nu;
  const Index nz = nx + np_;
  const Index n = nxu + np_;
  const Index nt = s.num_dynamics;
  MatrixMap m = Mat(m_.data(), n, n);
  LoadHessian(k, m);
  largest_hessian_ =
      std::max(largest_hessian_, m.diagonal().lpNorm<Eigen::Infinity>());
  const bool last = k + 1 == num_stages_;
  const CostToGo cost = last ? CostToGo() : stages_[k + 1].smoothed;
  // The dynamics by nonzeros, in the order of M.
  riccati::SparseColumns sparse_f{0, sparse_start_.data(), sparse_row_.data(),
                                  sparse_value_.data()};
  // Worthwhile for robots, whose dynamics are mostly zeros. Parameters may only
  // enter through the cost.
  const bool is_sparse = nt > 0 &&
                         FindSparseColumns(Dynamics(k), nx, nu, &sparse_f) &&
                         sparse_f.start[nxu] == sparse_f.start[n];
  if (nt > 0) AddNextCost(k, cost, is_sparse ? &sparse_f : nullptr, m);
  if (!last) m.bottomRightCorner(np_, np_) += p_pp_;

  stage.exact = ListRows(s.constraints, s.num_constraints, RowKind::kExact);
  stage.relaxed = IndexList();
  if (relax_) std::swap(stage.exact, stage.relaxed);
  stage.condensed =
      ListRows(s.constraints, s.num_constraints, RowKind::kRegularized);
  stage.pinned_x = ListPinned(s.x, nx);
  stage.pinned_u = ListPinned(s.u, nu);
  if (relax_) {  // Adds J' D^-1 J of the rows dx = 0.
    for (Index i = 0; i < stage.pinned_x.size; ++i) {
      const Index j = stage.pinned_x[i];
      m(nu + j, nu + j) += 1.0 / relaxed_pin_d_[s.x + j];
    }
    stage.pinned_x = IndexList();
  }
  AddCondensedRows(k, m);

  const Index num_exact = stage.exact.size + cost.ng;
  MatrixMap e = Mat(e_.data(), num_exact, n);
  MatrixMap e_size = Mat(e_size_.data(), num_exact, n);
  const bool knows_rows = num_exact > 0 && tape_.knows_next();
  if (num_exact > 0) {
    if (!knows_rows) {
      BuildExactRows(k, cost, is_sparse ? &sparse_f : nullptr, {e, e_size});
      MeasureControls(k);
    }
    met_exact_rows_ = true;
  }

  MatrixMap c = Mat(c_.data(), stage.relaxed.size, n);
  CopyRows(k, stage.relaxed, c);
  stage.d_relaxed = arenas_.factors.Take(stage.relaxed.size);
  for (Index i = 0; i < stage.relaxed.size; ++i) {
    stage.d_relaxed[i] = relaxed_d_[s.constraints + stage.relaxed[i]];
  }

  // A pinned control is zero here. Decouple it; the multiplier of du = 0
  // absorbs its equation. Pinned states are rows, see ReduceByLeftover().
  for (Index i = 0; i < stage.pinned_u.size; ++i) {
    const Index j = stage.pinned_u[i];
    m.row(j).setZero();
    m.col(j).setZero();
    m(j, j) = 1.0;
    e.col(j).setZero();
    e_size.col(j).setZero();
    c.col(j).setZero();
  }

  const PivotStatus status =
      stage.controls.Factor(nu, m, {e, e_size}, column_size_.data(), c,
                            stage.d_relaxed, tape_, arenas_);
  if (status != PivotStatus::kOk) return status;

  MatrixMap p = Block(m, nu, nu, nz, nz);
  // A NaN off the diagonal spreads to it in the stages before, or is found in
  // the first state's problem.
  const double trace = p.trace();
  if (!std::isfinite(trace)) return PivotStatus::kNotFinite;
  if (largest_hessian_ > 0.0) {
    growth_ = std::max(growth_, std::abs(trace) / largest_hessian_);
  }
  cost_ = p.data();
  cost_stride_ = n;
  const Index left = stage.controls.leftover();
  ReduceByLeftover({Block(e, num_exact - left, nu, left, nz),
                    Block(e_size, num_exact - left, nu, left, nz)},
                   p, &stage);
  riccati::Mirror(p);
  return PivotStatus::kOk;
}

// The largest entry of every row of the stage, inverted.
void Riccati::MeasureRows(Index k) {
  if (measured_stage_ == k) return;
  measured_stage_ = k;
  const auto block = system_->jacobian->stage(k);
  const auto next_state = system_->jacobian->next_state(k);
  VectorMap largest(row_size_.data(), block.rows());
  largest.setZero();
  for (Index j = 0; j < block.cols(); ++j) {
    largest = largest.cwiseMax(block.col(j).cwiseAbs());
  }
  auto dynamics = largest.head(next_state.rows());
  if (system_->jacobian->next_is_diagonal(k)) {
    dynamics = dynamics.cwiseMax(next_state.diagonal().cwiseAbs());
  } else {
    for (Index j = 0; j < next_state.cols(); ++j) {
      dynamics = dynamics.cwiseMax(next_state.col(j).cwiseAbs());
    }
  }
  for (double& size : largest) size = size > 0.0 ? 1.0 / size : 0.0;
}

// Sets column_size_ from the whole stage, so that rows are preferably met by
// controls that also have a strong effect on the next state.
void Riccati::MeasureControls(Index k) {
  MeasureRows(k);
  const StageOffsets& s = ocp_.stages[k];
  const auto block = system_->jacobian->stage(k);
  const ConstVectorMap inverse(row_size_.data(), block.rows());
  for (Index j = 0; j < s.nu; ++j) {
    double size =
        block.rows() == 0
            ? 0.0
            : block.col(s.nx + j).cwiseAbs().cwiseProduct(inverse).maxCoeff();
    column_size_[j] = size > 0.0 ? size : 1.0;
  }
}

// The same for the states and parameters that leftover rows may determine. If
// one hardly matters in any of these rows, that alone does not make it a good
// pivot.
void Riccati::MeasureStates(Index k, const ConstMatrixMap& rows) {
  const StageOffsets& s = ocp_.stages[k];
  const Index nz = rows.cols();
  riccati::RelativeColumnSizes(rows, nz, column_size_.data());
  if (k + 1 == num_stages_) return;
  MeasureRows(k);
  const auto block = system_->jacobian->stage(k);
  const ConstVectorMap inverse(row_size_.data(), s.num_dynamics);
  for (Index j = 0; j < nz; ++j) {
    const Index column = j < s.nx ? j : j + s.nu;
    column_size_[j] = std::max(column_size_[j], block.col(column)
                                                    .head(s.num_dynamics)
                                                    .cwiseProduct(inverse)
                                                    .lpNorm<Eigen::Infinity>());
  }
}

void Riccati::ReduceByLeftover(const SizedRows& rows, MatrixMap p,
                               Stage* stage) {
  const Index left = rows.value.rows();
  const Index nz = rows.value.cols();
  const Index num_rows = left + stage->pinned_x.size;
  stage->num_leftover = num_rows;
  stage->num_kept = 0;
  if (num_rows == 0) return;
  MatrixMap all = Mat(leftover_.data(), num_rows, nz);
  MatrixMap all_size = Mat(leftover_size_.data(), num_rows, nz);
  stage->transform = arenas_.factors.Take(num_rows * num_rows);
  MatrixMap transform = Mat(stage->transform, num_rows, num_rows);
  int* swaps = arenas_.indices.Take(nz);
  Index rank;
  if (tape_.knows_next()) {
    rank = tape_.Play({all, all_size}, nz, transform, swaps);
  } else {
    riccati::DropRoundoff(rows, riccati::kRankTolerance, pivot_work_.data());
    all.topRows(left) = rows.value;
    all_size.topRows(left) = rows.size;
    all.bottomRows(stage->pinned_x.size).setZero();
    for (Index i = 0; i < stage->pinned_x.size; ++i) {
      all(left + i, stage->pinned_x[i]) = 1.0;
    }
    all_size.bottomRows(stage->pinned_x.size) =
        all.bottomRows(stage->pinned_x.size);
    MeasureStates(stage - stages_.data(), all_size);
    rank = riccati::RankRevealingEliminate(
        {all, all_size}, nz, riccati::kRankTolerance, transform, swaps,
        column_size_.data(), pivot_work_.data());
    tape_.Record({all, all_size}, nz, rank, transform, swaps);
  }
  stage->num_kept = rank;
  if (rank < num_rows) dependent_rows_ = true;
  if (rank == 0) return;
  // Back to the original order of the columns.
  for (Index r = rank - 1; r >= 0; --r) {
    if (swaps[r] == r) continue;
    all.col(r).swap(all.col(swaps[r]));
    all_size.col(r).swap(all_size.col(swaps[r]));
  }
  stage->basis = arenas_.indices.Take(nz);
  for (Index j = 0; j < nz; ++j) stage->basis[j] = static_cast<int>(j);
  for (Index r = 0; r < rank; ++r) {
    std::swap(stage->basis[r], stage->basis[swaps[r]]);
  }
  riccati::DropRoundoff(
      {Block(all, 0, 0, rank, nz), Block(all_size, 0, 0, rank, nz)},
      riccati::kRankTolerance, pivot_work_.data());

  stage->g = arenas_.factors.Take(rank * nz);
  stage->p_basis = arenas_.factors.Take(nz * rank);
  stage->p_reduced = arenas_.factors.Take(nz * rank);
  stage->q_basis = arenas_.vectors.Take(rank);
  MatrixMap g = Mat(stage->g, rank, nz);
  MatrixMap p_basis = Mat(stage->p_basis, nz, rank);
  MatrixMap w = Mat(stage->p_reduced, nz, rank);
  g = all.topRows(rank);
  for (Index b = 0; b < rank; ++b) {
    const Index j = stage->basis[b];
    p_basis.col(b).head(j) = p.row(j).head(j).transpose();
    p_basis.col(b).tail(nz - j) = p.col(j).tail(nz - j);
  }
  MatrixMap g_transposed = Mat(w_.data(), nz, rank);
  g_transposed = g.transpose();
  MatrixMap p_bb = Mat(m2_.data(), rank, rank);
  for (Index b = 0; b < rank; ++b) {
    for (Index c = 0; c < rank; ++c) p_bb(c, b) = p_basis(stage->basis[c], b);
  }
  const auto subtract_half = [&] {  // w -= G' P_bb / 2.
    riccati::MultiplyAdd(-0.5, g_transposed, p_bb, w);
  };
  // With W = P_b - G' P_bb / 2, the new matrix is P - W G - G' W'.
  w = p_basis;
  subtract_half();
  riccati::SubtractBothProducts(w, g_transposed, p);
  subtract_half();
  for (Index b = 0; b < rank; ++b) {
    p.row(stage->basis[b]).setZero();
    p.col(stage->basis[b]).setZero();
  }
}

bool Riccati::InvertNext(Index k, MatrixMap inverse) {
  const auto next = system_->jacobian->next_state(k);
  if (!next.allFinite()) return false;
  // T (-N) S = I, with column swaps S, so the inverse is S T.
  const Index nx = next.rows();
  MatrixMap reduced = Mat(w_.data(), nx, nx);
  reduced = -next;
  inverse.setIdentity();
  int* swaps = sparse_start_.data();
  if (riccati::GaussJordan(reduced, inverse, swaps) < nx) return false;
  for (Index r = nx - 1; r >= 0; --r) {
    if (swaps[r] != r) inverse.row(r).swap(inverse.row(swaps[r]));
  }
  return true;
}

PivotStatus Riccati::Link(Index k) {
  Stage& stage = stages_[k];
  const Index nx = ocp_.stages[k].nx;
  const Index nz = nx + np_;
  const Index ng = stage.num_kept;
  CostToGo& cost = stage.cost;
  cost.ng = ng;
  cost.p = arenas_.factors.Take(nx * nz);
  cost.g = arenas_.factors.Take(ng * nz);
  cost.g_size = arenas_.factors.Take(ng * nz);
  cost.q = arenas_.vectors.Take(nx);
  cost.g_rhs = arenas_.vectors.Take(ng);
  MatrixMap p = Mat(cost.p, nx, nz);
  MatrixMap g = Mat(cost.g, ng, nz);
  MatrixMap g_size = Mat(cost.g_size, ng, nz);
  MatrixMap p_xx = Block(p, 0, 0, nx, nx);
  const ConstMatrixMap p_all(cost_, nz, nz, Eigen::OuterStride<>(cost_stride_));
  p = p_all.topRows(nx);
  p_pp_ = p_all.bottomRightCorner(np_, np_);
  const ConstMatrixMap leftover = Mat(leftover_.data(), stage.num_leftover, nz);
  const ConstMatrixMap leftover_size =
      Mat(leftover_size_.data(), stage.num_leftover, nz);
  for (Index i = 0; i < ng; ++i) {
    g.row(i) = leftover.row(i);
    g_size.row(i) = leftover_size.row(i);
  }

  stage.t_to_x = nullptr;
  if (IsMinusIdentity(k - 1)) return Smooth(k);

  stage.t_to_x = arenas_.factors.Take(nx * nx);
  MatrixMap t_to_x = Mat(stage.t_to_x, nx, nx);
  if (!InvertNext(k - 1, t_to_x)) return PivotStatus::kNotFinite;

  MatrixMap w = Mat(w_.data(), nx, nx);
  w.setZero();
  riccati::MultiplyAdd(1.0, p_xx, t_to_x, w);
  p_xx.setZero();
  riccati::TransposeMultiplyAddLower(1.0, t_to_x, w, p_xx);
  riccati::Mirror(p_xx);
  if (np_ > 0) {
    MatrixMap w_p = Mat(w_.data(), nx, np_);
    w_p = p.rightCols(np_);
    p.rightCols(np_).noalias() = t_to_x.transpose() * w_p;
  }
  if (ng > 0) {
    MatrixMap w_g = Mat(w_.data(), ng, nx);
    w_g = g.leftCols(nx);
    g.leftCols(nx).noalias() = w_g * t_to_x;
    w_g = g_size.leftCols(nx);
    for (Index j = 0; j < nx; ++j) {
      g_size.col(j).setZero();
      for (Index i = 0; i < nx; ++i) {
        g_size.col(j) += std::abs(t_to_x(i, j)) * w_g.col(i);
      }
    }
  }
  return Smooth(k);
}

PivotStatus Riccati::Smooth(Index k) {
  Stage& stage = stages_[k];
  const Index dynamics = ocp_.stages[k - 1].dynamics;
  const Index nx = ocp_.stages[k].nx;
  const Index nz = nx + np_;
  stage.smoothed = stage.cost;
  stage.is_smoothed = false;
  for (Index i = 0; i < nx; ++i) {
    const RowKind kind = system_->kinds[dynamics + i];
    // Without its row, the next state would be free.
    if (kind == RowKind::kInactive) return PivotStatus::kNotFinite;
    if (kind != RowKind::kExact) stage.is_smoothed = true;
  }
  if (!stage.is_smoothed) return PivotStatus::kOk;

  IndexList& rows = stage.smoothed_rows;
  rows = {arenas_.indices.Take(nx), 0};
  stage.sqrt_d = arenas_.factors.Take(nx);
  for (Index i = 0; i < nx; ++i) {
    if (system_->kinds[dynamics + i] == RowKind::kExact) continue;
    stage.sqrt_d[rows.size] = std::sqrt(system_->d[dynamics + i]);
    rows.Add(i);
  }
  const Index nv = rows.size;
  const Index n = nv + nz;
  const Index ng = stage.cost.ng;
  const ConstMatrixMap p = Mat(stage.cost.p, nx, nz);
  const ConstMatrixMap g = Mat(stage.cost.g, ng, nz);
  MatrixMap m = Mat(m2_.data(), n, n);
  const ConstMatrixMap g_size = Mat(stage.cost.g_size, ng, nz);
  MatrixMap e = Mat(e_.data(), ng, n);
  MatrixMap e_size = Mat(e_size_.data(), ng, n);
  for (Index j = 0; j < nv; ++j) {
    const double s_j = stage.sqrt_d[j];
    for (Index i = j; i < nv; ++i) {
      m(i, j) = s_j * stage.sqrt_d[i] * p(rows[i], rows[j]);
    }
    m(j, j) += 1.0;
    m.col(j).tail(nz) = -s_j * p.row(rows[j]).transpose();
    e.col(j) = -s_j * g.col(rows[j]);
    e_size.col(j) = s_j * g_size.col(rows[j]);
  }
  MatrixMap p_new = Block(m, nv, nv, nz, nz);
  p_new.topLeftCorner(nx, nx) = p.leftCols(nx);
  p_new.bottomLeftCorner(np_, nx) = p.rightCols(np_).transpose();
  p_new.bottomRightCorner(np_, np_) = p_pp_;
  if (ng > 0) tape_has_d_ = true;
  e.rightCols(nz) = g;
  e_size.rightCols(nz) = g_size;
  // Prefers rows with a large D: v = D^1/2 y is huge where it is small.
  for (Index j = 0; j < nv; ++j) column_size_[j] = 1.0;
  const PivotStatus status =
      stage.smoothing.Factor(nv, m, {e, e_size}, column_size_.data(),
                             Mat(c_.data(), 0, n), nullptr, tape_, arenas_);
  if (status != PivotStatus::kOk) return status;

  riccati::Mirror(p_new);
  CostToGo& smoothed = stage.smoothed;
  smoothed.ng = stage.smoothing.leftover();
  smoothed.p = arenas_.factors.Take(nx * nz);
  smoothed.g = arenas_.factors.Take(smoothed.ng * nz);
  smoothed.g_size = arenas_.factors.Take(smoothed.ng * nz);
  smoothed.q = arenas_.vectors.Take(nx);
  Mat(smoothed.p, nx, nz) = p_new.topRows(nx);
  p_pp_ = p_new.bottomRightCorner(np_, np_);
  const SizedRows left{Block(e, ng - smoothed.ng, nv, smoothed.ng, nz),
                       Block(e_size, ng - smoothed.ng, nv, smoothed.ng, nz)};
  riccati::DropRoundoff(left, riccati::kRankTolerance, pivot_work_.data());
  Mat(smoothed.g, smoothed.ng, nz) = left.value;
  Mat(smoothed.g_size, smoothed.ng, nz) = left.size;
  return PivotStatus::kOk;
}

PivotStatus Riccati::FactorFirstState() {
  const Stage& stage = stages_[0];
  const Index nx = ocp_.stages[0].nx;
  const Index nz = nx + np_;
  const Index ng = stage.num_kept;
  MatrixMap m = Mat(m2_.data(), nz, nz);
  m = ConstMatrixMap(cost_, nz, nz, Eigen::OuterStride<>(cost_stride_));
  if (!m.allFinite()) return PivotStatus::kNotFinite;

  const auto initial = system_->jacobian->initial();
  const Index ni = initial.rows();
  initial_exact_ = {arenas_.indices.Take(ni), 0};
  initial_regularized_ = {arenas_.indices.Take(ni), 0};
  for (Index i = 0; i < ni; ++i) {
    const RowKind kind = system_->kinds[i];
    if (kind == RowKind::kInactive) continue;
    (kind == RowKind::kExact ? initial_exact_ : initial_regularized_).Add(i);
  }
  const Index num_exact = initial_exact_.size;
  MatrixMap e = Mat(e_.data(), num_exact + ng, nz);
  MatrixMap e_size = Mat(e_size_.data(), num_exact + ng, nz);
  e.setZero();
  for (Index i = 0; i < num_exact; ++i) {
    e.row(i).head(nx) = initial.row(initial_exact_[i]);
    e_size.row(i) = e.row(i).cwiseAbs();
  }
  const ConstMatrixMap g = Mat(leftover_.data(), stage.num_leftover, nz);
  const ConstMatrixMap g_size =
      Mat(leftover_size_.data(), stage.num_leftover, nz);
  for (Index i = 0; i < ng; ++i) {
    e.row(num_exact + i) = g.row(i);
    e_size.row(num_exact + i) = g_size.row(i);
  }
  MatrixMap c = Mat(c_.data(), initial_regularized_.size, nz);
  c.setZero();
  initial_d_ = arenas_.factors.Take(ni);
  for (Index i = 0; i < initial_regularized_.size; ++i) {
    c.row(i).head(nx) = initial.row(initial_regularized_[i]);
    initial_d_[i] = system_->d[initial_regularized_[i]];
  }
  // Rows dx = 0 are among the leftover ones, and P is without them already.
  for (Index i = 0; i < stage.pinned_x.size; ++i) {
    e.col(stage.pinned_x[i]).head(num_exact).setZero();
    e_size.col(stage.pinned_x[i]).head(num_exact).setZero();
    c.col(stage.pinned_x[i]).setZero();
  }
  riccati::RelativeColumnSizes(e_size, nx, column_size_.data());
  const PivotStatus status = first_state_.Factor(
      nx, m, {e, e_size}, column_size_.data(), c, initial_d_, tape_, arenas_);
  if (status != PivotStatus::kOk) return status;
  p_pp_ = m.bottomRightCorner(np_, np_);

  pinned_p_ = ListPinned(ocp_.parameters, np_);
  const Index left = first_state_.leftover();
  num_p_leftover_ = left;
  num_p_kept_ = 0;
  if (left == 0) return PivotStatus::kOk;
  MatrixMap rows = Mat(leftover_.data(), left, np_);
  MatrixMap rows_size = Mat(leftover_size_.data(), left, np_);
  rows = e.bottomRightCorner(left, np_);
  rows_size = e_size.bottomRightCorner(left, np_);
  for (Index i = 0; i < pinned_p_.size; ++i) {
    rows.col(pinned_p_[i]).setZero();
    rows_size.col(pinned_p_[i]).setZero();
  }
  riccati::DropRoundoff({rows, rows_size}, riccati::kRankTolerance,
                        pivot_work_.data());
  p_kept_ = arenas_.indices.Take(left);
  MatrixMap copy = Mat(leftover_copy_.data(), left, np_);
  MatrixMap copy_size = Mat(leftover_size_copy_.data(), left, np_);
  copy = rows;
  copy_size = rows_size;
  num_p_kept_ = riccati::SelectIndependentRows(
      {copy, copy_size}, riccati::kRankTolerance, p_kept_, column_size_.data(),
      pivot_work_.data());
  if (num_p_kept_ < left) dependent_rows_ = true;
  return PivotStatus::kOk;
}

PivotStatus Riccati::FactorParameters() {
  MatrixMap m = Mat(m2_.data(), np_, np_);
  m = p_pp_;
  MatrixMap e = Mat(e_.data(), num_p_kept_, np_);
  MatrixMap e_size = Mat(e_size_.data(), num_p_kept_, np_);
  const ConstMatrixMap rows = Mat(leftover_.data(), num_p_leftover_, np_);
  const ConstMatrixMap sizes = Mat(leftover_size_.data(), num_p_leftover_, np_);
  for (Index i = 0; i < num_p_kept_; ++i) {
    e.row(i) = rows.row(p_kept_[i]);
    e_size.row(i) = sizes.row(p_kept_[i]);
  }
  for (Index j = 0; j < np_; ++j) {
    m(j, j) += system_->diagonal[ocp_.parameters + j];
  }
  for (Index i = 0; i < pinned_p_.size; ++i) {
    const int j = pinned_p_[i];
    m.row(j).setZero();
    m.col(j).setZero();
    m(j, j) = 1.0;
  }
  riccati::RelativeColumnSizes(e_size, np_, column_size_.data());
  return parameters_.Factor(np_, m, {e, e_size}, column_size_.data(),
                            Mat(c_.data(), 0, np_), nullptr, tape_, arenas_);
}

void Riccati::SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) {
  if (!factored_) {
    rhs.setZero();
    return;
  }
  for (Index c = 0; c < rhs.cols(); ++c) SolveColumn(rhs.col(c).data());
}

void Riccati::SolveColumn(double* v) {
  double* rows = v + ocp_.num_steps;
  double* parameters = v + ocp_.parameters;
  gamma_.setZero();
  for (Index k = num_stages_ - 1; k >= 0; --k) BackwardStage(k, v);

  const Stage& first = stages_[0];
  const Index num_exact = initial_exact_.size;
  for (Index i = 0; i < num_exact; ++i) e_rhs_[i] = rows[initial_exact_[i]];
  for (Index i = 0; i < first.num_kept; ++i) {
    e_rhs_[num_exact + i] = raw_[i];
  }
  for (Index i = 0; i < initial_regularized_.size; ++i) {
    c_rhs_[i] = rows[initial_regularized_[i]];
  }
  first_state_.Backward(q_.data(), gamma_.data(), e_rhs_.data(), c_rhs_.data());

  for (Index j = 0; j < np_; ++j) gamma_[j] += parameters[j];
  for (Index i = 0; i < pinned_p_.size; ++i) gamma_[pinned_p_[i]] = 0.0;
  for (Index i = 0; i < num_p_kept_; ++i) {
    e_rhs_[i] = first_state_.leftover_rhs()[p_kept_[i]];
  }
  parameters_.Backward(gamma_.data(), nullptr, e_rhs_.data(), nullptr);

  // The kept rows are independent up to the tolerance, but roundoff may still
  // leave one over. It gets a zero multiplier.
  raw_.head(num_p_leftover_).setZero();
  parameters_.Forward(nullptr, raw_.data(), parameters, y_e_.data(), nullptr,
                      work_.data());
  for (Index i = 0; i < num_p_kept_; ++i) raw_[p_kept_[i]] = y_e_[i];

  first_state_.Forward(parameters, raw_.data(), v + ocp_.stages[0].x,
                       y_e_.data(), y_c_.data(), work_.data());
  for (Index i = 0; i < num_exact; ++i) rows[initial_exact_[i]] = y_e_[i];
  for (Index i = 0; i < initial_regularized_.size; ++i) {
    rows[initial_regularized_[i]] = y_c_[i];
  }
  for (Index i = 0; i < first.num_kept; ++i) raw_[i] = y_e_[num_exact + i];
  for (Index k = 0; k < num_stages_; ++k) ForwardStage(k, v);
}

// On entry, q_, gamma_ and raw_ belong to stage k + 1. Leaves those of k.
void Riccati::BackwardStage(Index k, const double* v) {
  Stage& stage = stages_[k];
  const StageOffsets& s = ocp_.stages[k];
  const double* rows = v + ocp_.num_steps;
  const double* c = rows + s.constraints;
  const Index nx = s.nx;
  const Index nu = s.nu;
  if (stage.is_plain) {
    if (k + 1 < num_stages_) {
      VectorMap(stage.plain.q_next, nx) = q_.head(nx);
    }
    stage.plain_methods.backward(stage.plain, v + s.x, rows + s.dynamics,
                                 q_.data());
    return;
  }
  VectorMap r_u(r_z_.data(), nu);
  VectorMap r_x(r_z_.data() + nu, nx);
  r_u = ConstVectorMap(v + s.u, nu);
  r_x = ConstVectorMap(v + s.x, nx);

  if (k + 1 < num_stages_) {
    Stage& next = stages_[k + 1];
    const Index nt = s.num_dynamics;
    const ConstVectorMap r(rows + s.dynamics, nt);
    VectorMap q(next.cost.q, nt);
    if (next.t_to_x == nullptr) {
      q = q_.head(nt);
    } else {
      q.noalias() = Mat(next.t_to_x, nt, nt).transpose() * q_.head(nt);
    }
    for (Index i = 0; i < next.num_kept; ++i) {
      next.cost.g_rhs[i] = raw_[i];
    }
    const double* g_rhs = next.cost.g_rhs;
    if (next.is_smoothed) {
      for (Index i = 0; i < next.smoothed_rows.size; ++i) {
        a_[i] = -next.sqrt_d[i] * q[next.smoothed_rows[i]];
      }
      t_.head(nt) = q;
      t_.segment(nt, np_) = gamma_;
      next.smoothing.Backward(a_.data(), t_.data(), g_rhs, nullptr);
      VectorMap(next.smoothed.q, nt) = t_.head(nt);
      gamma_ = t_.segment(nt, np_);
      g_rhs = next.smoothing.leftover_rhs();
    }
    // Minus the gradient of the cost to go at t = -r.
    const CostToGo& cost = next.smoothed;
    const ConstMatrixMap p = Mat(cost.p, nt, nt + np_);
    h_.head(nt) = ConstVectorMap(cost.q, nt);
    riccati::Apply(1.0, Block(p, 0, 0, nt, nt), r.data(), h_.data());
    if (np_ > 0) {
      riccati::ApplyTransposed(1.0, Block(p, 0, nt, nt, np_), r.data(),
                               gamma_.data());
    }
    if (cost.ng > 0) {
      double* e_left = e_rhs_.data() + stage.exact.size;
      VectorMap(e_left, cost.ng) = ConstVectorMap(g_rhs, cost.ng);
      riccati::Apply(1.0, Mat(cost.g, cost.ng, nt), r.data(), e_left);
    }
  }

  // The dynamics and the condensed rows at once, since they are stored
  // together. Other rows count as zero.
  Index num_rows = s.num_dynamics;
  if (stage.condensed.size > 0) {
    num_rows += s.num_constraints;
    double* y = h_.data() + s.num_dynamics;
    std::fill_n(y, s.num_constraints, 0.0);
    for (Index i = 0; i < stage.condensed.size; ++i) {
      const int row = stage.condensed[i];
      y[row] = c[row] / system_->d[s.constraints + row];
    }
  }
  const ConstMatrixMap rows_by_z = StageRows(k, num_rows);
  riccati::ApplyTransposed(1.0, Block(rows_by_z, 0, 0, num_rows, nx), h_.data(),
                           r_x.data());
  riccati::ApplyTransposed(1.0, Block(rows_by_z, 0, nx, num_rows, nu),
                           h_.data(), r_u.data());
  riccati::ApplyTransposed(1.0, Block(rows_by_z, 0, nx + nu, num_rows, np_),
                           h_.data(), gamma_.data());
  for (Index i = 0; i < stage.pinned_u.size; ++i) r_u[stage.pinned_u[i]] = 0.0;
  for (Index i = 0; i < stage.exact.size; ++i) e_rhs_[i] = c[stage.exact[i]];
  for (Index i = 0; i < stage.relaxed.size; ++i) {
    c_rhs_[i] = c[stage.relaxed[i]];
  }
  q_.head(nx) = r_x;
  q_.segment(nx, np_) = gamma_;
  stage.controls.Backward(r_u.data(), q_.data(), e_rhs_.data(), c_rhs_.data());
  if (const Index rank = stage.num_kept; rank > 0) {
    const Index nz = nx + np_;
    const Index left = stage.controls.leftover();
    const ConstMatrixMap transform =
        Mat(stage.transform, stage.num_leftover, stage.num_leftover);
    VectorMap g_rhs(raw_.data(), rank);
    g_rhs.setZero();
    riccati::Apply(1.0, Block(transform, 0, 0, rank, left),
                   stage.controls.leftover_rhs(), g_rhs.data());
    VectorMap q_basis(stage.q_basis, rank);
    for (Index b = 0; b < rank; ++b) q_basis[b] = q_[stage.basis[b]];
    VectorMap q(q_.data(), nz);
    riccati::ApplyTransposed(-1.0, Mat(stage.g, rank, nz), q_basis.data(),
                             q.data());
    riccati::Apply(-1.0, Mat(stage.p_reduced, nz, rank), g_rhs.data(),
                   q.data());
    for (Index b = 0; b < rank; ++b) q[stage.basis[b]] = 0.0;
  }
  gamma_ = q_.segment(nx, np_);
}

// On entry, dx_k is in place and raw_ has the multipliers of the rows G of
// stage k. Leaves both for k + 1.
void Riccati::ForwardStage(Index k, double* v) {
  const Stage& stage = stages_[k];
  const StageOffsets& s = ocp_.stages[k];
  double* rows = v + ocp_.num_steps;
  if (stage.is_plain) {
    stage.plain_methods.forward(stage.plain, v + s.x, rows + s.dynamics);
    if (k + 1 < num_stages_) raw_.head(stages_[k + 1].num_leftover).setZero();
    return;
  }
  double* c = rows + s.constraints;
  const ConstVectorMap p(v + ocp_.parameters, np_);
  const ConstVectorMap x(v + s.x, s.nx);
  VectorMap u(v + s.u, s.nu);
  x_.head(s.nx) = x;
  x_.segment(s.nx, np_) = p;
  if (const Index rank = stage.num_kept; rank > 0) {
    // What the substitution took out of P and q belongs to these multipliers.
    const Index nz = s.nx + np_;
    VectorMap mu(y_e_.data(), rank);
    mu = raw_.head(rank) + ConstVectorMap(stage.q_basis, rank);
    riccati::ApplyTransposed(-1.0, Mat(stage.p_basis, nz, rank), x_.data(),
                             mu.data());
    raw_.head(stage.num_leftover).setZero();
    riccati::ApplyTransposed(
        1.0,
        Block(Mat(stage.transform, stage.num_leftover, stage.num_leftover), 0,
              0, rank, stage.num_leftover),
        mu.data(), raw_.data());
  } else {
    raw_.head(stage.num_leftover).setZero();
  }
  stage.controls.Forward(x_.data(), raw_.data(), u.data(), y_e_.data(),
                         y_c_.data(), work_.data());
  // As in the backward pass: t = A x + B u + E p - r for the dynamics, and the
  // condensed rows below them.
  const bool is_last = k + 1 == num_stages_;
  const Index num_rows =
      s.num_dynamics + (stage.condensed.size > 0 ? s.num_constraints : 0);
  if (!is_last) {
    h_.head(s.num_dynamics) =
        -ConstVectorMap(rows + s.dynamics, s.num_dynamics);
  }
  h_.segment(s.num_dynamics, num_rows - s.num_dynamics).setZero();
  const ConstMatrixMap rows_by_z = StageRows(k, num_rows);
  riccati::Apply(1.0, Block(rows_by_z, 0, 0, num_rows, s.nx + s.nu), v + s.x,
                 h_.data());
  if (np_ > 0) {
    riccati::Apply(1.0, Block(rows_by_z, 0, s.nx + s.nu, num_rows, np_),
                   p.data(), h_.data());
  }
  for (Index i = 0; i < stage.condensed.size; ++i) {
    const int row = stage.condensed[i];
    c[row] =
        (h_[s.num_dynamics + row] - c[row]) / system_->d[s.constraints + row];
  }
  for (Index i = 0; i < stage.exact.size; ++i) c[stage.exact[i]] = y_e_[i];
  for (Index i = 0; i < stage.relaxed.size; ++i) {
    c[stage.relaxed[i]] = y_c_[i];
  }
  if (is_last) return;

  const Stage& next = stages_[k + 1];
  const Index nt = s.num_dynamics;
  VectorMap r(rows + s.dynamics, nt);
  VectorMap t(t_.data(), nt);
  t = h_.head(nt);
  t_.segment(nt, np_) = p;

  const double* mu = y_e_.data() + stage.exact.size;
  if (next.is_smoothed) {
    next.smoothing.Forward(t_.data(), mu, a_.data(), e_rhs_.data(), nullptr,
                           work_.data());
    mu = e_rhs_.data();
    for (Index i = 0; i < next.smoothed_rows.size; ++i) {
      t[next.smoothed_rows[i]] -= next.sqrt_d[i] * a_[i];
    }
  }
  const CostToGo& cost = next.cost;
  r = -ConstVectorMap(cost.q, nt);
  riccati::Apply(1.0, Mat(cost.p, nt, nt + np_), t_.data(), r.data());
  if (cost.ng > 0) {
    riccati::ApplyTransposed(1.0, Mat(cost.g, cost.ng, nt), mu, r.data());
  }
  VectorMap x_next(v + ocp_.stages[k + 1].x, nt);
  if (next.t_to_x == nullptr) {
    x_next = t;
  } else {
    x_next.noalias() = Mat(next.t_to_x, nt, nt) * t;
  }
  for (Index i = 0; i < next.num_kept; ++i) raw_[i] = mu[i];
}

const FeedbackGains* Riccati::gains() const {
  if (!factored_) return nullptr;
  if (gains_valid_) return &gains_;
  for (Index k = 0; k < num_stages_; ++k) {
    const Index nu = ocp_.stages[k].nu;
    MatrixMap gain = Mat(gain_.data(), nu, ocp_.stages[k].nx + np_);
    if (stages_[k].is_plain) {
      const riccati::PlainStage& plain = stages_[k].plain;
      const ConstMatrixMap l = Mat(plain.l, plain.nu + plain.nx, plain.nu);
      gain = -l.bottomRows(plain.nx).transpose();
      riccati::SolveLowerTransposed(l, gain);
    } else {
      stages_[k].controls.Gain(gain, gain_work_.data());
    }
    gains_.state[k] = gain.leftCols(ocp_.stages[k].nx);
    gains_.parameters[k] = gain.rightCols(np_);
  }
  gains_valid_ = true;
  return &gains_;
}

}  // namespace

std::unique_ptr<KktSolver> MakeRiccati() { return std::make_unique<Riccati>(); }

}  // namespace slop
