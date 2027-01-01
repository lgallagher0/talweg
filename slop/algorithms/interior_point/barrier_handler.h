// The barrier, as a class of its own because restoration builds on it.

#pragma once

#include <vector>

#include "slop/problem/problem_info.h"
#include "slop/solver/config.h"
#include "slop/solver/constraint_handler.h"

namespace slop {

// Every barrier variable has a gap g > 0 to its bound and a multiplier z > 0.
// The inner problem has -mu * log(g) in phi. The step solves the linearization
// of g * z = mu, and the KKT system gets Sigma = z / g.
//
// The variables are
//   x_j         one or two gaps, for bounds that are not fixed
//   slack_i     one or two gaps, for rows with `barrier`
//   above_i, below_i   one gap each, for rows with `elastic`, at cost `weight`
//
// Variables with one bound also get a tiny slope towards it, kDamping * mu * g,
// so that phi has a minimum where the original problem does not depend on them
// (Waechter and Biegler 2006, section 3.7).
class BarrierHandler : public ConstraintHandler {
 public:
  BarrierHandler(const Barrier& options, const Tolerances& tolerances,
                 const ProblemInfo& info,
                 const std::vector<RowTreatment>& treatments);

  void SetWeights(const std::vector<RowTreatment>& treatments) override;
  // Moves x and, in Initialize, slacks inside their bounds. In a warm start,
  // recognized by multipliers that are not zero, only by sqrt(mu): gap * z = mu
  // on the central path, so this is where gaps and multipliers are equal, and
  // rows that turned active or inactive since are equally far from it.
  void PreparePoint(const Trajectory* warm, Iterate* iterate) override;
  // A warm start continues with the mu it brings or, if it comes from a method
  // without one, with the mean of the products gap * z that are not zero. The
  // KKT error at the start says nothing about mu: that of a moved initial state
  // is large, and one step removes most of it.
  //
  // Multipliers that are zero start at 1, or at mu / gap in a warm start.
  // Elastics start where they minimize phi for the given x and slack, which
  // makes their rows exact.
  void Initialize(const Trajectory* warm, const Values& values,
                  Iterate* iterate) override;
  void AddMeasures(const Iterate& iterate, const Values& values,
                   Measures* measures) const override;
  void AddKkt(const Iterate& iterate, const Values& values, KktSystem* system,
              VectorRef rhs) const override;
  void CompleteStep(const Iterate& iterate, const Values& values,
                    Step* step) const override;
  // Keeps every z within a factor of mu / g. This also moves bounds away where
  // the feasible set has no interior: by up to 2e-12, relative to their size,
  // if a gap has shrunk to the size of roundoff. If the multiplier has exceeded
  // 1e10, a bound b moves by up to 1% of the primal tolerance times
  // max(1, |b|), but at most 10% of the tolerance. This changes phi.
  //
  // `iterate` may come from another handler that has moved its bounds. Those
  // here then move too, so that they contain it.
  void StepAccepted(const Values& values, Iterate* iterate) override;
  // Lowers mu once Error() is at most subproblem_tolerance * mu.
  bool Update(const ConstVectorRef& gradient, const Values& values,
              Iterate* iterate) override;
  void SaveParameters(Trajectory* trajectory) const override;

  double mu() const { return mu_; }
  void set_mu(double mu) { mu_ = mu; }
  // The smallest mu that the tolerances call for.
  virtual double FinalMu() const;

  // The optimality error of the inner problem for a given mu, scaled as in
  // equation (5) of the paper. `gradient` is that of the inner Lagrangian for
  // x, without the damping terms.
  double Error(const ConstVectorRef& gradient, const Values& values,
               const Iterate& iterate, double mu) const;

  // Sets above and below, and their multipliers, for the given x and slack.
  void SetElastics(const Values& values, Iterate* iterate) const;

  // After a move of x and slacks that did not come from this handler's step:
  // moves every z of x and slacks along its own linearized equation. If one
  // gets huge, all restart at 1.
  void MoveMultipliers(const Iterate& from, Iterate* to) const;

 private:
  // Sigma, and the derivative of the barrier's terms, for one variable.
  struct Terms {
    double sigma = 0.0;
    double gradient = 0.0;
  };
  // The bounds of one variable, x_j or slack_i.
  struct Bound {
    Index index = 0;  // j or i
    Index point = 0;  // The entry of x or slack.
    bool has_lower = false;
    bool has_upper = false;
    // Slope per unit of mu, for one-sided bounds.
    double damping = 0.0;
    double lower = 0.0;
    double upper = 0.0;
  };

  Terms BoundTerms(const Bound& b, double value, double z_lower,
                   double z_upper) const;
  Terms VariableTerms(const Iterate& it, const Bound& b) const;
  Terms SlackTerms(const Iterate& it, const Bound& b) const;
  // The elastics' own Lagrangian, so with lambda and the weight.
  Terms AboveTerms(const Iterate& it, Index i) const;
  Terms BelowTerms(const Iterate& it, Index i) const;

  // Calls visit(gap, z) for every barrier variable's gaps.
  template <typename IterateType, typename Visitor>
  void ForEachPair(IterateType& it, const Visitor& visit) const;

  void ResetBounds();
  double Push(double value, const Bound& b) const;
  double FractionToBoundary() const;
  // Below this, a gap is roundoff.
  double SmallestGap(double bound) const;

  Barrier options_;
  Tolerances tolerances_;
  const ProblemInfo& info_;
  std::vector<Bound> variables_;
  std::vector<Bound> slacks_;
  std::vector<Index> elastics_;
  std::vector<double> weights_;          // By row.
  std::vector<unsigned char> is_exact_;  // By row.
  std::vector<unsigned char> is_elastic_;
  double mu_;
  double push_;  // Relative to the size of the bound.
};

}  // namespace slop
