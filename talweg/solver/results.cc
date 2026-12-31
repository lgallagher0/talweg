#include "talweg/solver/results.h"

namespace talweg {

const char* ToString(SolveStatus status) {
  switch (status) {
    case SolveStatus::kConverged:
      return "converged";
    case SolveStatus::kAcceptable:
      return "acceptable";
    case SolveStatus::kLocallyInfeasible:
      return "locally infeasible";
    case SolveStatus::kUnbounded:
      return "unbounded";
    case SolveStatus::kMaxIterations:
      return "iteration limit";
    case SolveStatus::kTimeLimit:
      return "time limit";
    case SolveStatus::kStopped:
      return "stopped by an observer";
    case SolveStatus::kNumericalFailure:
      return "numerical failure";
  }
  return "unknown";
}

}  // namespace talweg
