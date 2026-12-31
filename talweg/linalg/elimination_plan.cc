#include "talweg/linalg/elimination_plan.h"

#include <algorithm>
#include <cstdint>
#include <numeric>

namespace talweg {
namespace {

// Larger blocks are not worth it: factoring them is what the solver of the
// reduced system does best.
constexpr int kMaxBlockSize = 12;

std::uint64_t Hash(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15u;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
  return x ^ (x >> 31);
}

void SortUnique(std::vector<int>* values) {
  std::sort(values->begin(), values->end());
  values->erase(std::unique(values->begin(), values->end()), values->end());
}

// Calls visit(row, col) once for each place in the pattern.
template <typename Visit>
void ForEachPlace(const SparseIndex* index, const Visit& visit) {
  if (index == nullptr) return;
  for (Index j = 0; j < index->cols; ++j) {
    for (Index p = index->col_start[j]; p < index->col_start[j + 1]; ++p) {
      if (p > index->col_start[j] && index->row[p] == index->row[p - 1]) {
        continue;
      }
      visit(static_cast<int>(index->row[p]), static_cast<int>(j));
    }
  }
}

}  // namespace

EliminationPlan PlanElimination(Index num_steps, Index num_rows,
                                const SparseIndex* hessian,
                                const SparseIndex* jacobian) {
  const int n = static_cast<int>(num_steps);
  EliminationPlan plan;

  // Variables with the same neighbors, themselves included, have the same sum
  // of hashes. A collision would only make a block less sparse.
  std::vector<std::uint64_t> signature(n);
  std::vector<unsigned char> linked_to_next(n, 0);
  for (int j = 0; j < n; ++j) signature[j] = Hash(j);
  ForEachPlace(hessian, [&](int i, int j) {
    if (i == j) return;
    signature[i] += Hash(j);
    signature[j] += Hash(i);
    if (i == j + 1) linked_to_next[j] = 1;
  });
  plan.block_of.resize(n);
  for (int j = 0; j < n; ++j) {
    const bool same =
        j > 0 && linked_to_next[j - 1] && signature[j] == signature[j - 1];
    if (!same) plan.blocks.push_back({.start = j, .size = 0});
    ++plan.blocks.back().size;
    plan.block_of[j] = static_cast<int>(plan.blocks.size()) - 1;
  }
  const int num_blocks = static_cast<int>(plan.blocks.size());

  // Links between blocks, and from rows to blocks.
  std::vector<std::vector<int>> links(num_blocks);
  std::vector<int> last(num_blocks, -1);
  ForEachPlace(hessian, [&](int i, int j) {
    const int a = plan.block_of[i];
    const int b = plan.block_of[j];
    if (a == b) return;
    // The first variable stands for its block, unless hashes collided.
    if (links[b].empty() || links[b].back() != a) links[b].push_back(a);
    if (links[a].empty() || links[a].back() != b) links[a].push_back(b);
  });
  for (std::vector<int>& list : links) SortUnique(&list);
  std::vector<std::vector<int>> row_blocks(num_rows);
  ForEachPlace(jacobian, [&](int i, int j) {
    const int b = plan.block_of[j];
    if (row_blocks[i].empty() || row_blocks[i].back() != b) {
      row_blocks[i].push_back(b);
    }
  });
  std::vector<std::vector<int>> rows_of(num_blocks);
  for (int i = 0; i < static_cast<int>(num_rows); ++i) {
    for (int b : row_blocks[i]) rows_of[b].push_back(i);
  }

  // Greedily, blocks with the smallest neighborhoods first. Such a block can
  // still be the wrong one: a camera that sees four points keeps all of them.
  // So this is also tried with the smallest blocks first, and the better of the
  // two is taken.
  std::vector<int> degree(num_blocks, 0);
  for (int b = 0; b < num_blocks; ++b) {
    for (int a : links[b]) degree[b] += plan.blocks[a].size;
  }
  std::vector<int> order(num_blocks);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return degree[a] < degree[b]; });
  std::vector<int> chosen;
  Index num_eliminated = 0;
  const auto choose = [&] {
    std::vector<unsigned char> blocked(num_blocks, 0);
    std::vector<unsigned char> row_taken(num_rows, 0);
    std::vector<int> choice;
    Index size = 0;
    for (int b : order) {
      if (blocked[b] || plan.blocks[b].size > kMaxBlockSize) continue;
      if (std::any_of(rows_of[b].begin(), rows_of[b].end(),
                      [&](int i) { return row_taken[i] != 0; })) {
        continue;
      }
      choice.push_back(b);
      size += plan.blocks[b].size;
      for (int a : links[b]) blocked[a] = 1;
      for (int i : rows_of[b]) row_taken[i] = 1;
    }
    if (size > num_eliminated) {
      num_eliminated = size;
      chosen = std::move(choice);
    }
  };
  choose();
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return plan.blocks[a].size < plan.blocks[b].size;
  });
  choose();
  plan.cluster_of.assign(num_blocks, -1);
  std::sort(chosen.begin(), chosen.end());
  for (int b : chosen) {
    plan.cluster_of[b] = static_cast<int>(plan.clusters.size());
    plan.clusters.push_back({.block = b,
                             .size = plan.blocks[b].size,
                             .rows = rows_of[b],
                             .neighbors = links[b]});
  }
  for (int b = 0; b < num_blocks; ++b) {
    if (plan.cluster_of[b] >= 0) continue;
    plan.blocks[b].reduced = plan.num_reduced;
    plan.num_reduced += plan.blocks[b].size;
  }
  plan.cluster_of_row.assign(num_rows, -1);
  plan.reduced_row.assign(num_rows, -1);
  for (size_t c = 0; c < plan.clusters.size(); ++c) {
    EliminationPlan::Cluster& cluster = plan.clusters[c];
    for (int i : cluster.rows) {
      plan.cluster_of_row[i] = static_cast<int>(c);
      for (int b : row_blocks[i]) {
        if (b != cluster.block) cluster.neighbors.push_back(b);
      }
    }
    SortUnique(&cluster.neighbors);
    for (int b : cluster.neighbors) {
      cluster.neighbor_size += plan.blocks[b].size;
    }
  }
  for (Index i = 0; i < num_rows; ++i) {
    if (plan.cluster_of_row[i] < 0) {
      plan.reduced_row[i] = plan.num_reduced_rows++;
    }
  }
  return plan;
}

double EliminableShare(const SparseLayout& layout, Index num_steps) {
  const int n = static_cast<int>(num_steps);
  // Rows of residuals, then those of constraints.
  int num_rows = 0;
  std::vector<std::vector<int>> cols;  // Of each row.
  for (const SparsityPattern* pattern :
       {&layout.residual_jacobian, &layout.jacobian}) {
    const int first = num_rows;
    for (const auto& [row, col] : pattern->nonzeros) {
      num_rows = std::max(num_rows, first + static_cast<int>(row) + 1);
    }
    cols.resize(num_rows);
    for (const auto& [row, col] : pattern->nonzeros) {
      cols[first + row].push_back(static_cast<int>(col));
    }
  }
  // Variables in the same rows form a block.
  std::vector<std::uint64_t> signature(n, 0);
  std::vector<int> degree(n, 0);
  for (int i = 0; i < num_rows; ++i) {
    SortUnique(&cols[i]);
    for (int j : cols[i]) {
      signature[j] += Hash(i);
      ++degree[j];
    }
  }
  std::vector<int> block_of(n);
  std::vector<int> start;
  for (int j = 0; j < n; ++j) {
    if (j == 0 || degree[j] == 0 || signature[j] != signature[j - 1]) {
      start.push_back(j);
    }
    block_of[j] = static_cast<int>(start.size()) - 1;
  }
  const int num_blocks = static_cast<int>(start.size());
  start.push_back(n);
  std::vector<std::vector<int>> rows_of(num_blocks);
  for (int i = 0; i < num_rows; ++i) {
    int last = -1;
    for (int j : cols[i]) {
      if (block_of[j] != last) rows_of[block_of[j]].push_back(i);
      last = block_of[j];
    }
  }
  std::vector<int> order(num_blocks);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return rows_of[a].size() < rows_of[b].size();
  });
  std::vector<unsigned char> taken(num_rows, 0);
  int eliminated = 0;
  for (int b : order) {
    const int size = start[b + 1] - start[b];
    if (size > kMaxBlockSize ||
        std::any_of(rows_of[b].begin(), rows_of[b].end(),
                    [&](int i) { return taken[i] != 0; })) {
      continue;
    }
    for (int i : rows_of[b]) taken[i] = 1;
    eliminated += size;
  }
  return n == 0 ? 0.0 : static_cast<double>(eliminated) / n;
}

}  // namespace talweg
