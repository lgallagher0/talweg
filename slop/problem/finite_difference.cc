#include "slop/problem/finite_difference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>
#include <utility>

namespace slop {
namespace {

// Relative to the size of a variable. Smaller differences mean nothing.
constexpr double kSmallestStep = 1e-13;

}  // namespace

ProbeSpace::ProbeSpace(std::shared_ptr<const Manifold> manifold, Index num_flat)
    : manifold_(std::move(manifold)), num_flat_(num_flat) {
  if (manifold_ != nullptr) {
    manifold_points_ = manifold_->point_size();
    manifold_steps_ = manifold_->tangent_size();
  }
  point_of_step_.assign(manifold_steps_ + num_flat, -1);
  for (Index i = 0; i < manifold_points_; ++i) {
    const std::optional<Index> step = manifold_->FlatCoordinate(i);
    if (step.has_value()) point_of_step_[*step] = i;
  }
  for (Index i = 0; i < num_flat; ++i) {
    point_of_step_[manifold_steps_ + i] = manifold_points_ + i;
  }
  if (manifold_ != nullptr && manifold_->is_euclidean()) manifold_ = nullptr;
  lower = Eigen::VectorXd::Constant(num_steps(), -kInfinity);
  upper = Eigen::VectorXd::Constant(num_steps(), kInfinity);
  scale = Eigen::VectorXd::Ones(num_steps());
  ForgetEdges();
}

ProbeSpace::Room ProbeSpace::FindRoom(const Eigen::VectorXd& z, Index j,
                                      double largest_step) const {
  const double at = z[point_of_step_[j]];
  const double size = std::max(std::abs(at), scale[j]);
  const double above = upper[j] - at;
  const double below = at - lower[j];
  const double reach = largest_step * size;
  // Without room between the bounds, one side has to do. Beyond them, the
  // function is already used further outside than a probe goes.
  if (upper[j] - lower[j] < 4.0 * kSmallestStep * size || above < -reach ||
      below < -reach) {
    return {size, kInfinity, kInfinity};
  }
  // Rounding alone can put a point just outside. Probe inwards from there.
  return {size, std::max(0.0, above), std::max(0.0, below)};
}

void ProbeSpace::ChooseSteps(const Eigen::VectorXd& z, double central,
                             double one_sided, ProbeSteps* steps) const {
  for (Index j = 0; j < num_steps(); ++j) {
    const Index i = point_of_step_[j];
    if (i < 0) {
      steps->plus[j] = central > 0.0 ? central : one_sided;
      steps->minus[j] = central;
      continue;
    }
    if (const Edge& edge = edges_[j]; edge.away != 0) {
      const double reach = (central > 0.0 ? central : one_sided) *
                           std::max(std::abs(z[i]), scale[j]);
      if (std::abs(z[i] - edge.at) <= reach &&
          ChooseSide(z, j, edge.away > 0, one_sided, steps)) {
        continue;
      }
    }
    const Room room = FindRoom(z, j, std::max(central, one_sided));
    const double h = central * room.size;
    // A little more room than needed, since z + h is rounded.
    if (h > 0.0 && room.above > 1.001 * h && room.below > 1.001 * h) {
      // The exact change of the stored number.
      steps->plus[j] = (z[i] + h) - z[i];
      steps->minus[j] = z[i] - (z[i] - h);
      continue;
    }
    const bool forward =
        room.above >= one_sided * room.size || room.above >= room.below;
    ChooseSide(z, j, forward, one_sided, steps);
  }
}

bool ProbeSpace::ChooseSide(const Eigen::VectorXd& z, Index j, bool forward,
                            double one_sided, ProbeSteps* steps) const {
  steps->plus[j] = steps->minus[j] = 0.0;
  double& step = forward ? steps->plus[j] : steps->minus[j];
  const Index i = point_of_step_[j];
  if (i < 0) {
    step = one_sided;
    return true;
  }
  const Room room = FindRoom(z, j, one_sided);
  double h = std::min(one_sided * room.size, forward ? room.above : room.below);
  // z + (upper - z) can round to more than upper.
  if (lower[j] < upper[j] &&
      (forward ? z[i] + h > upper[j] : z[i] - h < lower[j])) {
    h *= 0.99;
  }
  h = forward ? (z[i] + h) - z[i] : z[i] - (z[i] - h);
  if (h < kSmallestStep * room.size) return false;
  step = h;
  return true;
}

void ProbeSpace::Move(const Eigen::VectorXd& z, absl::Span<const Index> cols,
                      double sign, const Eigen::VectorXd& steps,
                      Eigen::VectorXd& dx, Eigen::VectorXd& out) const {
  bool curved = false;
  for (Index j : cols) {
    const Index i = point_of_step_[j];
    if (i >= 0) {
      out[i] = z[i] + sign * steps[j];
    } else {
      dx[j] = sign * steps[j];
      curved = true;
    }
  }
  if (!curved) return;
  for (Index j : cols) {
    if (j < manifold_steps_) dx[j] = sign * steps[j];
  }
  manifold_->Integrate(z.head(manifold_points_), dx.head(manifold_steps_),
                       out.head(manifold_points_));
  for (Index j : cols) dx[j] = 0.0;
}

void ProbeSpace::Restore(const Eigen::VectorXd& z, absl::Span<const Index> cols,
                         Eigen::VectorXd& out) const {
  for (Index j : cols) {
    const Index i = point_of_step_[j];
    if (i < 0) {
      out.head(manifold_points_) = z.head(manifold_points_);
    } else {
      out[i] = z[i];
    }
  }
}

namespace {

// Neighbours of each vertex.
using Graph = std::vector<std::vector<Index>>;

// Rows to columns.
Graph Transpose(Index cols, const PatternRows& pattern) {
  const SparseIndex& index = *pattern.index;
  Graph by_row(index.rows);
  for (Index j = 0; j < cols; ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      const Index i = index.row[p];
      if ((*pattern.used)[i] == 0) continue;
      if (by_row[i].empty() || by_row[i].back() != j) by_row[i].push_back(j);
    }
  }
  return by_row;
}

ColumnGroups GroupByColor(const std::vector<Index>& color) {
  ColumnGroups groups;
  for (size_t j = 0; j < color.size(); ++j) {
    if (color[j] < 0) continue;
    if (color[j] >= static_cast<Index>(groups.size())) {
      groups.resize(color[j] + 1);
    }
    groups[color[j]].push_back(static_cast<Index>(j));
  }
  return groups;
}

// The smallest color that is not marked with `stamp`.
Index FirstFree(const std::vector<Index>& forbidden, Index stamp) {
  Index c = 0;
  while (c < static_cast<Index>(forbidden.size()) && forbidden[c] == stamp) ++c;
  return c;
}

// A star coloring: neighbours differ, and every path of four vertices has three
// colors. Each entry of a symmetric matrix can then be read off directly. See
// Gebremedhin, Manne and Pothen (2005), algorithm 4.1.
std::vector<Index> StarColor(const Graph& graph) {
  const Index n = static_cast<Index>(graph.size());
  std::vector<Index> order(n);
  std::iota(order.begin(), order.end(), Index{0});
  std::stable_sort(order.begin(), order.end(), [&](Index a, Index b) {
    return graph[a].size() > graph[b].size();
  });
  std::vector<Index> color(n, -1);
  std::vector<Index> forbidden(n + 1, -1);
  for (Index v : order) {
    for (Index w : graph[v]) {
      if (color[w] >= 0) forbidden[color[w]] = v;
      for (Index x : graph[w]) {
        if (x == v || color[x] < 0 || forbidden[color[x]] == v) continue;
        if (color[w] < 0) {
          forbidden[color[x]] = v;
          continue;
        }
        for (Index y : graph[x]) {
          if (y != w && color[y] == color[w]) {
            forbidden[color[x]] = v;
            break;
          }
        }
      }
    }
    color[v] = FirstFree(forbidden, v);
  }
  return color;
}

// A coloring in which vertices with a common neighbour differ too.
std::vector<Index> DistanceTwoColor(const Graph& graph) {
  const Index n = static_cast<Index>(graph.size());
  std::vector<Index> color(n, -1);
  std::vector<Index> forbidden(n + 1, -1);
  for (Index v = 0; v < n; ++v) {
    for (Index w : graph[v]) {
      if (color[w] >= 0) forbidden[color[w]] = v;
      for (Index x : graph[w]) {
        if (x != v && color[x] >= 0) forbidden[color[x]] = v;
      }
    }
    color[v] = FirstFree(forbidden, v);
  }
  return color;
}

}  // namespace

ColumnGroups SingleColumns(Index cols) {
  ColumnGroups groups(cols);
  for (Index j = 0; j < cols; ++j) groups[j] = {j};
  return groups;
}

ColumnGroups ColorColumns(Index cols, absl::Span<const PatternRows> patterns) {
  std::vector<Graph> by_row;
  for (const PatternRows& pattern : patterns) {
    by_row.push_back(Transpose(cols, pattern));
  }
  std::vector<Index> color(cols, -1);
  std::vector<Index> forbidden(cols + 1, -1);
  for (Index j = 0; j < cols; ++j) {
    bool empty = true;
    for (size_t k = 0; k < patterns.size(); ++k) {
      const SparseIndex& index = *patterns[k].index;
      for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
        if ((*patterns[k].used)[index.row[p]] == 0) continue;
        empty = false;
        for (Index other : by_row[k][index.row[p]]) {
          if (color[other] >= 0) forbidden[color[other]] = j;
        }
      }
    }
    if (!empty) color[j] = FirstFree(forbidden, j);
  }
  return GroupByColor(color);
}

SymmetricProbes ColorSymmetric(const SparseIndex& index, bool average) {
  const Index n = index.cols;
  Graph graph(n);
  std::vector<unsigned char> used(n, 0);
  for (Index j = 0; j < n; ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      const Index i = index.row[p];
      used[i] = used[j] = 1;
      if (i == j || (p > index.col_start[j] && index.row[p - 1] == i)) continue;
      graph[i].push_back(j);
      graph[j].push_back(i);
    }
  }
  std::vector<Index> color =
      average ? DistanceTwoColor(graph) : StarColor(graph);
  // For each vertex, the colors that only one of its neighbours has, sorted.
  Graph unique(n);
  for (Index i = 0; i < n && !average; ++i) {
    std::vector<Index> colors;
    for (Index w : graph[i]) colors.push_back(color[w]);
    std::sort(colors.begin(), colors.end());
    for (size_t k = 0; k < colors.size(); ++k) {
      if (k > 0 && colors[k - 1] == colors[k]) continue;
      if (k + 1 < colors.size() && colors[k + 1] == colors[k]) continue;
      unique[i].push_back(colors[k]);
    }
  }
  const auto is_alone = [&](Index row, Index c) {
    return std::binary_search(unique[row].begin(), unique[row].end(), c);
  };
  SymmetricProbes probes;
  probes.entries.resize(n);
  for (Index j = 0; j < n; ++j) {
    for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
      const Index i = index.row[p];
      if (p > index.col_start[j] && index.row[p - 1] == i) continue;
      const Index position = index.position[p];
      if (i == j) {
        probes.entries[color[j]].push_back({position, i, j, 1.0});
      } else if (average) {
        probes.entries[color[j]].push_back({position, i, j, 0.5});
        probes.entries[color[i]].push_back({position, j, i, 0.5});
      } else if (is_alone(i, color[j])) {
        probes.entries[color[j]].push_back({position, i, j, 1.0});
      } else {
        eigen_assert(is_alone(j, color[i]));
        probes.entries[color[i]].push_back({position, j, i, 1.0});
      }
    }
  }
  for (Index j = 0; j < n; ++j) {
    if (!used[j]) color[j] = -1;
  }
  probes.groups = GroupByColor(color);
  probes.entries.resize(probes.groups.size());
  return probes;
}

SymmetricProbes DenseSymmetric(Index size) {
  SymmetricProbes probes;
  probes.groups = SingleColumns(size);
  probes.entries.resize(size);
  for (Index j = 0; j < size; ++j) {
    for (Index i = j; i < size; ++i) {
      const Index position = i + j * size;
      const double weight = i == j ? 1.0 : 0.5;
      probes.entries[j].push_back({position, i, j, weight});
      if (i != j) probes.entries[i].push_back({position, j, i, weight});
    }
  }
  return probes;
}

}  // namespace slop
