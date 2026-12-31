#pragma once

#include <memory>
#include <vector>

#include "Eigen/SparseCholesky"
#include "talweg/linalg/kkt.h"
#include "talweg/qp/qp_backend.h"
#include "talweg/solver/config.h"

namespace talweg {

// Makes QPs with an indefinite Hessian H convex, for problems that are too
// large for NonconvexQp. The convex solver gets
//
//   H + shift * I + weight * E' E
//
// where E d = b are hard equality rows, scaled to length 1. The last part
// changes nothing at feasible points, so the shift only has to make the Hessian
// positive definite on the null space of E. An LDL or Riccati solver finds it.
// Products of rows of one stage stay within the stage and the next, so matrices
// remain sparse. Rows with many entries would fill the matrix, so E leaves them
// out.
//
// The tolerances of convex solvers are absolute, and roundoff is not: they
// cannot balance a gradient of 1e9 to 1e-9, and go on until their iteration
// limit. So they get the objective divided by the size of its gradient.
class ShiftedQp final : public QpBackend {
 public:
  // Without `convex_matrix`, `convex` only needs a Hessian that is positive
  // definite on the null space of the equalities. It then gets no E' E, which
  // would connect the stages of a control problem, and needs a kkt_solver.
  ShiftedQp(std::unique_ptr<QpBackend> convex, const Shift& options,
            bool convex_matrix = true)
      : convex_(std::move(convex)),
        options_(options),
        convex_matrix_(convex_matrix) {}

  // Analyzed for the matrices of the QP. Without one, the shift makes the whole
  // Hessian positive definite.
  void set_kkt_solver(KktSolver* solver) { kkt_solver_ = solver; }

  bool accepts_indefinite() const override { return true; }
  absl::Status Setup(const QpProblem& qp) override;
  void Reset() override {
    last_shift_ = 0.0;
    convex_->Reset();
  }
  // The result solves the QP with the shift.
  void Solve(const QpProblem& qp, double tolerance, const QpResult* warm_start,
             QpResult* result) override;

  // Whether the matrices need no shift. After Setup.
  bool IsConvex(const QpProblem& qp);

  double shift() const { return shift_; }  // Of the last QP.

 private:
  using Sparse = Eigen::SparseMatrix<double>;

  void Load(const QpProblem& qp);
  void ChooseRows(const QpProblem& qp);
  bool Convexify(const QpProblem& qp);
  // Sets weight_ and sum_ if this shift is enough.
  bool TryShift(const QpProblem& qp, double shift);
  // Whether H + shift * I + weight * E' E is safely positive definite. Leaves
  // it in sum_.
  bool IsPositive(double shift, double weight);
  // The same on the null space of E.
  bool IsPositiveOnNullSpace(const QpProblem& qp, double shift);
  double NextShift(double shift) const;

  std::unique_ptr<QpBackend> convex_;
  Shift options_;
  bool convex_matrix_;
  KktSolver* kkt_solver_ = nullptr;
  KktSystem kkt_;

  Sparse hessian_;            // Lower triangle, with the QP's diagonal.
  Sparse equalities_;         // E
  Eigen::VectorXd row_norm_;  // Of A. E is divided by it.
  Sparse product_;            // Lower triangle of E' E.
  Sparse sum_;
  double size_ = 1.0;  // Of the Hessian.
  // Of the objective, since the matrices were loaded.
  double scale_ = 1.0;
  Eigen::SimplicialLLT<Sparse> cholesky_;
  bool is_analyzed_ = false;
  bool is_convex_ = false;  // Whether the last matrices could be made convex.
  std::vector<unsigned char> is_equality_;
  std::vector<unsigned char> in_e_;  // Per row.

  StoredMatrix convex_hessian_;
  QpProblem problem_;  // For the convex solver.
  double weight_ = 0.0;
  double shift_ = 0.0;
  double last_shift_ = 0.0;  // The last one that was needed.
};

}  // namespace talweg
