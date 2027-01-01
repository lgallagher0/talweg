#pragma once

#include <algorithm>
#include <chrono>

#include "absl/status/status.h"
#include "slop/core/stored_matrix.h"
#include "slop/core/types.h"

namespace slop {

// minimize   1/2 d' (H + diag(diagonal)) d + gradient' d
// subject to row_lower <= A d <= row_upper
//                lower <=   d <= upper
//
// A row with a finite `row_weight` is soft: it costs row_weight[i] times the
// distance of (A d)_i to its interval instead, and |y_i| <= row_weight[i]. For
// soft L1 rows, elastic mode and restoration. The trust region is part of
// `lower` and `upper`. Equal bounds are allowed in both.
struct QpProblem {
  const StoredMatrix* hessian = nullptr;  // Null makes it an LP.
  Eigen::VectorXd diagonal;               // Size d, also for an LP.
  Eigen::VectorXd gradient;
  const StoredMatrix* a = nullptr;  // Never null; it can have 0 rows.
  Eigen::VectorXd row_lower;
  Eigen::VectorXd row_upper;
  // Positive. Empty if every row is hard. Which rows are soft is part of the
  // structure, so it may not change after Setup.
  Eigen::VectorXd row_weight;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;

  // The values of H, diagonal and A are those of the previous call. True when a
  // trust region only changes its radius.
  bool same_matrices = false;

  // Solve() gives up with kTimeLimit soon after this: at the latest when the
  // factorization in progress ends.
  std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max();
  bool is_late() const { return SecondsLeft() <= 0.0; }
  double SecondsLeft() const;  // Infinite without a deadline.

  bool is_soft(Index i) const {
    return row_weight.size() > 0 && row_weight[i] < kInfinity;
  }
};

enum class QpStatus {
  kSolved,
  kInfeasible,  // Proven. The caller may start restoration.
  kUnbounded,
  kIterationLimit,  // The result is the best point found.
  kTimeLimit,       // The result may be anything.
  kFailed,
};

// At a solution, (H + diagonal) d + gradient + A' y + z = 0. As everywhere, a
// multiplier is positive at an upper bound and negative at a lower bound.
struct QpResult {
  QpStatus status = QpStatus::kFailed;
  Eigen::VectorXd d;
  Eigen::VectorXd y;  // One per row.
  Eigen::VectorXd z;  // One per variable.
  int iterations = 0;
};

class QpBackend {
 public:
  virtual ~QpBackend() = default;

  // Whether H + diagonal may be indefinite. If not, the caller convexifies.
  virtual bool accepts_indefinite() const { return false; }

  // Allocates. Reads only sizes, patterns, and which rows are equalities or
  // soft. Call it before Solve, and again if any of these change.
  virtual absl::Status Setup(const QpProblem& qp) = 0;

  // Forgets what earlier problems taught, such as a working set or a shift.
  virtual void Reset() {}

  // Solves to `tolerance`, absolute, on every optimality condition. If
  // `warm_start` is not null, it is the result of a similar problem; the
  // backend may also reuse its own state, such as a working set. A backend that
  // cannot warm-start ignores it. It may be the same object as `result`.
  virtual void Solve(const QpProblem& qp, double tolerance,
                     const QpResult* warm_start, QpResult* result) = 0;
};

// The largest violation of each optimality condition, all absolute.
struct QpError {
  double primal = 0.0;           // Bounds and hard rows.
  double dual = 0.0;             // The gradient, and multipliers of soft rows
                                 // beyond their weight.
  double complementarity = 0.0;  // See Complementarity.
  double largest() const { return std::max({primal, dual, complementarity}); }
};
QpError CheckQp(const QpProblem& qp, const QpResult& result);

// How far a multiplier is from complementarity: its size times the distance of
// `value` to the limit that its sign points to. Where that limit is infinite,
// its size alone.
double Complementarity(double multiplier, double value, double lower,
                       double upper);

// Solutions with larger errors are not used.
inline constexpr double kUsableQpError = 1e-6;

// The objective, soft rows included.
double QpObjective(const QpProblem& qp, const ConstVectorRef& d);

}  // namespace slop
