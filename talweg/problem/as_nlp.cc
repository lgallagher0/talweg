#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "talweg/core/stored_matrix.h"
#include "talweg/problem/flat_ocp.h"
#include "talweg/problem/nlp.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/stage_evaluator.h"

namespace talweg {
namespace {

MatrixRef Ref(StoredMatrix::DenseMap map) {
  return MatrixRef(map.data(), map.rows(), map.cols(), map.outerStride());
}

class OcpAsNlp final : public Nlp {
 public:
  explicit OcpAsNlp(OcpProblem problem) : problem_(std::move(problem)) {
    status_ = problem_.Validate();
    if (!status_.ok()) return;
    structure_ = FlattenStructure(problem_);
    ocp_ = std::make_shared<OcpOffsets>(std::get<OcpLayout>(structure_.layout));
    jacobian_ = StoredMatrix::OcpJacobian(ocp_);
    residual_jacobian_ = StoredMatrix::OcpResidualJacobian(ocp_);
    hessian_ = StoredMatrix::OcpHessian(ocp_);
    Index point = 0;
    for (Index k = 0; k < problem_.num_stages(); ++k) {
      const StageStructure& s = problem_.stage(k).structure();
      points_.push_back({point, s.state->point_size(), s.num_controls});
      point += s.state->point_size() + s.num_controls;
      stages_.emplace_back(&problem_.stage(k), k, StageEvaluator::Options());
      stages_.back().Restart(problem_.parameter_bounds());
      if (stages_.back().supplies_hessian()) {
        structure_.hessian = DerivativeSource::kAnalytic;
      }
    }
    const Index nx = ocp_->stages[0].nx;
    initial_step_ = Eigen::VectorXd::Zero(nx);
    initial_from_ = Eigen::MatrixXd::Zero(nx, nx);
    initial_to_ = initial_from_;
  }

  const NlpStructure& structure() const override { return structure_; }
  absl::Status Validate() const override { return status_; }

  void NewPoint(const ConstVectorRef&) override {
    // The stages see the point, or a new solve at the same point, when they are
    // next evaluated.
    for (StageEvaluator& stage : stages_) stage.ForgetPoint();
  }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    if (gradient != nullptr) gradient->setZero();
    double sum = 0.0;
    for (Index k = 0; k < num_stages(); ++k) {
      if (gradient == nullptr) {
        sum += MoveStage(k, x).Cost();
        continue;
      }
      const StageEvaluator& stage = Differentiate(k, x, {.cost = true});
      sum += stage.cost();
      const StageOffsets& s = ocp_->stages[k];
      const Index n = s.nx + s.nu;
      const Index p = ocp_->num_parameters;
      gradient->segment(s.x, n) = stage.cost_gradient().head(n);
      gradient->tail(p) += stage.cost_gradient().tail(p);
    }
    return sum;
  }

  void Residuals(const ConstVectorRef& x, VectorRef values,
                 MatrixRef* jacobian) override {
    for (Index k = 0; k < num_stages(); ++k) {
      const StageOffsets& s = ocp_->stages[k];
      if (s.num_residuals == 0) continue;
      auto out = values.segment(s.residuals, s.num_residuals);
      if (jacobian == nullptr) {
        MoveStage(k, x).Residuals(out);
      } else {
        out = Differentiate(k, x, {.residuals = true}).residuals();
      }
    }
    if (jacobian != nullptr) Copy(residual_jacobian_, *jacobian);
  }

  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    const Manifold& first = *problem_.stage(0).structure().state;
    const ConstVectorRef x0 = x.head(points_[0].nx);
    first.Difference(problem_.initial_state(), x0, initial_step_);
    for (Index i = 0; i < ocp_->num_initial_rows; ++i) {
      values[i] = initial_step_[problem_.initial_fixed()[i]];
    }
    for (Index k = 0; k < num_stages(); ++k) {
      const StageOffsets& s = ocp_->stages[k];
      auto gap = values.segment(s.dynamics, s.num_dynamics);
      auto constraints = values.segment(s.constraints, s.num_constraints);
      if (jacobian == nullptr) {
        StageEvaluator& stage = MoveStage(k, x);
        if (s.num_dynamics > 0) stage.Gap(NextState(k, x), gap);
        if (s.num_constraints > 0) stage.Constraints(constraints);
        continue;
      }
      const StageEvaluator& stage =
          Differentiate(k, x,
                        {.dynamics = s.num_dynamics > 0,
                         .constraints = s.num_constraints > 0});
      if (s.num_dynamics > 0) {
        stage.GapFrom(NextState(k, x), stage.next_state(), gap);
      }
      constraints = stage.constraints();
    }
    if (jacobian == nullptr) return;
    first.DifferenceJacobians(problem_.initial_state(), x0, initial_from_,
                              initial_to_);
    auto initial = jacobian_.initial();
    for (Index i = 0; i < ocp_->num_initial_rows; ++i) {
      initial.row(i) = initial_to_.row(problem_.initial_fixed()[i]);
    }
    Copy(jacobian_, *jacobian);
  }

  void LagrangianHessian(const ConstVectorRef& x, double objective_scale,
                         const ConstVectorRef& multipliers,
                         MatrixRef hessian) override {
    for (Index k = 0; k < num_stages(); ++k) {
      const StageOffsets& s = ocp_->stages[k];
      StageEvaluator& stage = MoveStage(k, x);
      // Sets the point, and what a curved state needs to turn multipliers of
      // the gap into weights of the next state.
      stage.PrepareHessian(NextState(k, x));
      stage.LagrangianHessian(objective_scale, multipliers.data() + s.dynamics,
                              multipliers.data() + s.constraints,
                              Ref(hessian_.stage(k)));
    }
    CopyHessian(hessian);
  }

  void ResidualHessian(const ConstVectorRef& x, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    hessian_.values().setZero();
    for (Index k = 0; k < num_stages(); ++k) {
      const StageOffsets& s = ocp_->stages[k];
      if (!stages_[k].supplies_residual_hessian()) continue;
      StageEvaluator& stage = MoveStage(k, x);
      stage.PrepareHessian(NextState(k, x));
      stage.AddResidualHessian(weights.data() + s.residuals,
                               Ref(hessian_.stage(k)));
    }
    CopyHessian(hessian);
  }

  void StepAccepted(const ConstVectorRef& x) override {
    for (Index k = 0; k < num_stages(); ++k) {
      stages_[k].StepAccepted(Variables(k, x), Parameters(x));
    }
  }

  std::unique_ptr<Nlp> Clone() const override {
    return std::make_unique<OcpAsNlp>(problem_.Clone());
  }

 private:
  struct Points {
    Index x;
    Index nx;
    Index nu;
  };

  Index num_stages() const { return static_cast<Index>(stages_.size()); }
  ConstVectorRef Variables(Index k, const ConstVectorRef& x) const {
    return x.segment(points_[k].x, points_[k].nx + points_[k].nu);
  }
  ConstVectorRef NextState(Index k, const ConstVectorRef& x) const {
    if (k + 1 >= num_stages()) return x.head(0);
    return x.segment(points_[k + 1].x, points_[k + 1].nx);
  }
  ConstVectorRef Parameters(const ConstVectorRef& x) const {
    return x.tail(ocp_->num_parameters);
  }
  StageEvaluator& MoveStage(Index k, const ConstVectorRef& x) {
    stages_[k].MoveTo(Variables(k, x), Parameters(x));
    return stages_[k];
  }
  const StageEvaluator& Differentiate(Index k, const ConstVectorRef& x,
                                      const StageParts& parts) {
    const StageOffsets& s = ocp_->stages[k];
    const MatrixRef rows = Ref(jacobian_.stage(k));
    StageEvaluator& stage = MoveStage(k, x);
    stage.Differentiate(
        parts, NextState(k, x), Ref(residual_jacobian_.stage(k)),
        rows.Block(0, 0, s.num_dynamics, rows.cols()),
        Ref(jacobian_.next_state(k)),
        rows.Block(s.num_dynamics, 0, s.num_constraints, rows.cols()));
    return stage;
  }

  void CopyHessian(const MatrixRef& to) const {
    if (to.is_dense()) {
      to.dense().triangularView<Eigen::Lower>().setZero();
    } else {
      for (double& value : to.values()) value = 0.0;
    }
    // Every stage has its own block for the parameters.
    const SparseIndex& index = hessian_.index();
    for (Index j = 0; j < index.cols; ++j) {
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        to(index.row[p], j) += hessian_.values()[index.position[p]];
      }
    }
  }

  static void Copy(const StoredMatrix& from, const MatrixRef& to) {
    const SparseIndex& index = from.index();
    for (Index j = 0; j < index.cols; ++j) {
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        to(index.row[p], j) = from.values()[index.position[p]];
      }
    }
  }

  OcpProblem problem_;
  absl::Status status_;
  NlpStructure structure_;
  std::shared_ptr<const OcpOffsets> ocp_;
  std::vector<Points> points_;
  std::vector<StageEvaluator> stages_;
  StoredMatrix jacobian_;
  StoredMatrix residual_jacobian_;
  StoredMatrix hessian_;
  Eigen::VectorXd initial_step_;
  Eigen::MatrixXd initial_from_;
  Eigen::MatrixXd initial_to_;
};

}  // namespace

std::unique_ptr<Nlp> AsNlp(OcpProblem problem) {
  return std::make_unique<OcpAsNlp>(std::move(problem));
}

}  // namespace talweg
