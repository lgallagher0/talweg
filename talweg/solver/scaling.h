#pragma once

#include "talweg/problem/evaluator.h"
#include "talweg/problem/problem_info.h"
#include "talweg/solver/config.h"

namespace talweg {

// What Evaluator::SetScaling and SetStepSizes take.
struct ScaleFactors {
  double objective = 1.0;
  Eigen::VectorXd groups;  // One per row group.
  Eigen::VectorXd steps;   // One per step coordinate.
};

// All of these write to `result`, whose memory they use again.
void NoScaleFactors(const ProblemInfo& info, ScaleFactors* result);

// Every group in `scaling` must exist: see CheckGeneralRules.
void UserScaleFactors(const UserScaling& scaling, const ProblemInfo& info,
                      ScaleFactors* result);

// Shrinks the objective and every group of rows with a gradient above the
// limit, as IPOPT does. `derivatives` are those at the start, unscaled. Fixed
// variables do not count.
void GradientScaleFactors(const GradientScaling& scaling,
                          const ProblemInfo& info,
                          const Derivatives& derivatives, ScaleFactors* result);

}  // namespace talweg
