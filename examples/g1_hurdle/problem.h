// The G1 follows a jump over a hurdle, as an optimal control problem.

#pragma once

#include <memory>

#include "support/reference.h"
#include "support/robot.h"

namespace g1 {

struct Program {
  slop::OcpProblem problem;
  slop::Trajectory guess;
};

// One set of torques acts for at most `longest` seconds. In that time the
// motion is computed in `steps` steps, and costs and limits count at each of
// them.
Program MakeProgram(std::shared_ptr<const Robot> robot,
                    std::shared_ptr<const Reference> reference, double longest,
                    int steps);

}  // namespace g1
