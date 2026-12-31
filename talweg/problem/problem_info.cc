#include "talweg/problem/problem_info.h"

#include "absl/strings/str_cat.h"

namespace talweg {

std::string VariableName(const ProblemInfo& info, Index j) {
  const Index point = info.point_of_step[j];
  if (info.ocp != nullptr) {
    if (j >= info.ocp->parameters) {
      return absl::StrCat("parameters[", j - info.ocp->parameters, "]");
    }
    size_t k = 0;
    while (j >= info.ocp->stages[k].u + info.ocp->stages[k].nu) ++k;
    const StageOffsets& s = info.ocp->stages[k];
    const std::string stage = absl::StrCat("stage ", k, ", ");
    if (j >= s.u) return absl::StrCat(stage, "u[", j - s.u, "]");
    if (point < 0) return absl::StrCat(stage, "step ", j - s.x, " of x");
    // An Nlp in this layout does not tell where its stages' points start.
    if (!info.stage_points.empty()) {
      return absl::StrCat(stage, "x[", point - info.stage_points[k].x, "]");
    }
  }
  return point < 0 ? absl::StrCat("step ", j, " of x")
                   : absl::StrCat("x[", point, "]");
}

std::string RowName(const ProblemInfo& info, Index i) {
  std::string stage;
  Index first = 0;  // Where to start counting rows of the same group.
  if (info.ocp != nullptr && info.role(i) != RowRole::kInitialState) {
    size_t k = 0;
    const auto end = [&](const StageOffsets& s) {
      return s.constraints + s.num_constraints;
    };
    while (i >= end(info.ocp->stages[k])) ++k;
    first = info.ocp->stages[k].dynamics;
    stage = absl::StrCat("stage ", k, ", ");
  }
  Index row = 0;
  for (Index other = first; other < i; ++other) {
    row += info.row_group[other] == info.row_group[i];
  }
  return absl::StrCat(stage,
                      info.role(i) == RowRole::kConstraint ? "constraint " : "",
                      info.groups[info.row_group[i]].name, ", row ", row);
}

}  // namespace talweg
