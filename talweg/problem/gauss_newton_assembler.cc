#include "talweg/problem/gauss_newton_assembler.h"

#include <algorithm>
#include <utility>
#include <variant>

#include "talweg/problem/loss.h"

namespace talweg {

void GaussNewtonAssembler::SetUp(const std::vector<ResidualGroup>* groups,
                                 const SparseIndex& jacobian, Index num_steps,
                                 ThreadPool* pool) {
  groups_ = groups;
  num_steps_ = num_steps;
  pool_ = pool;
  Index num_residuals = 0;
  for (const ResidualGroup& group : *groups) num_residuals += group.size;
  std::vector<std::vector<WideUnit::Entry>> by_row(num_residuals);
  for (Index j = 0; j < num_steps; ++j) {
    for (Index p = jacobian.col_start[j]; p < jacobian.col_start[j + 1]; ++p) {
      by_row[jacobian.row[p]].push_back({jacobian.position[p], 0, j});
    }
  }
  Index group = 0;
  Index row = 0;
  for (const ResidualGroup& g : *groups) {
    const Index size = g.size;
    if (std::holds_alternative<LeastSquares>(g.loss)) {
      const auto same_columns = [&](Index i, Index k) {
        return std::ranges::equal(by_row[i], by_row[k], {},
                                  &WideUnit::Entry::col, &WideUnit::Entry::col);
      };
      for (Index i = 0, next; i < size; i = next) {
        next = i + 1;
        while (next < size && same_columns(row + i, row + next)) ++next;
        AddUnit(row + i, next - i, group, by_row);
      }
    } else {
      AddUnit(row, size, group, by_row);
    }
    ++group;
    row += size;
  }
}

void GaussNewtonAssembler::AddUnit(
    Index row, Index size, Index group,
    const std::vector<std::vector<WideUnit::Entry>>& by_row) {
  WideUnit unit{.row = row, .size = size, .group = group};
  for (Index i = 0; i < size; ++i) {
    for (WideUnit::Entry entry : by_row[row + i]) {
      entry.row = i;
      unit.entries.push_back(entry);
      unit.cols.push_back(entry.col);
    }
  }
  std::sort(unit.cols.begin(), unit.cols.end());
  unit.cols.erase(std::unique(unit.cols.begin(), unit.cols.end()),
                  unit.cols.end());
  for (WideUnit::Entry& entry : unit.entries) {
    entry.col =
        std::lower_bound(unit.cols.begin(), unit.cols.end(), entry.col) -
        unit.cols.begin();
  }
  wide_units_.push_back(std::move(unit));
}

SparsityPattern GaussNewtonAssembler::Pattern() const {
  const Index n = num_steps_;
  SparsityPattern pattern;
  std::vector<std::vector<std::pair<int, int>>> places(n);
  for (size_t u = 0; u < wide_units_.size(); ++u) {
    const std::vector<Index>& cols = wide_units_[u].cols;
    for (size_t b = 0; b < cols.size(); ++b) {
      places[cols[b]].emplace_back(static_cast<int>(u), static_cast<int>(b));
    }
  }
  std::vector<Index> last_col(n, -1);  // That has an entry in this row.
  std::vector<Index> rows;
  for (Index j = 0; j < n; ++j) {
    rows.clear();
    for (const auto& [u, b] : places[j]) {
      const std::vector<Index>& cols = wide_units_[u].cols;
      for (size_t a = b; a < cols.size(); ++a) {
        if (last_col[cols[a]] == j) continue;
        last_col[cols[a]] = j;
        rows.push_back(cols[a]);
      }
    }
    std::ranges::sort(rows);
    for (Index row : rows) pattern.nonzeros.emplace_back(row, j);
  }
  return pattern;
}

void GaussNewtonAssembler::Place(const SparseIndex& index, Index offset) {
  for (const WideUnit& unit : wide_units_) {
    const Index cols = static_cast<Index>(unit.cols.size());
    const size_t first_load = loads_.size();
    const int first_col = static_cast<int>(cols_.size());
    const int first_run = static_cast<int>(runs_.size());
    for (const WideUnit::Entry& entry : unit.entries) {
      const int position = static_cast<int>(entry.position);
      const int to = static_cast<int>(entry.col + entry.row * cols);
      if (loads_.size() > first_load && entry.col > 0) {
        Load& last = loads_.back();
        const int stride =
            last.size == 1 ? position - last.position : last.stride;
        if (to == last.to + last.size &&
            position == last.position + last.size * stride) {
          last.stride = stride;
          ++last.size;
          continue;
        }
      }
      loads_.push_back({position, 0, to, 1});
    }
    for (size_t b = 0; b < unit.cols.size(); ++b) {
      cols_.push_back(static_cast<int>(unit.cols[b]));
      for (size_t a = b; a < unit.cols.size(); ++a) {
        const int slot =
            static_cast<int>(offset + index.Find(unit.cols[a], unit.cols[b]));
        if (a > b && runs_.back().slot + runs_.back().size == slot) {
          ++runs_.back().size;
        } else {
          runs_.push_back({slot, 1});
        }
      }
    }
    units_.push_back({.row = static_cast<int>(unit.row),
                      .size = static_cast<int>(unit.size),
                      .group = static_cast<int>(unit.group),
                      .num_cols = static_cast<int>(cols),
                      .num_loads = static_cast<int>(loads_.size() - first_load),
                      .first_col = first_col,
                      .first_load = static_cast<int>(first_load),
                      .first_run = first_run});
  }
  wide_units_ = {};
  Index max_cols = 0, max_rows = 0;
  for (const Unit& unit : units_) {
    max_cols = std::max<Index>(max_cols, unit.num_cols);
    max_rows = std::max<Index>(max_rows, unit.size);
  }
  // With room for one more row, see AddUnitMatrix().
  gradient_.resize(max_cols);
  jacobian_.resize((max_rows + 1) * max_cols);
  if (pool_ != nullptr) SplitColumns();
}

void GaussNewtonAssembler::SplitColumns() {
  // More tasks balance better, but split more units.
  constexpr int kTasksPerThread = 6;
  const Index n = num_steps_;
  std::vector<double> work(n + 1, 0.0);
  double all = 0.0;
  for (const Unit& unit : units_) {
    for (int b = 0; b < unit.num_cols; ++b) {
      const double entries = 4.0 + 1.0 * unit.size * (unit.num_cols - b);
      work[cols_[unit.first_col + b]] += entries;
      all += entries;
    }
  }
  // A fast core does about 5 of these entries per nanosecond. Below this,
  // threads gain nothing, and split units only cost.
  constexpr double kMinWork = 5e5;
  constexpr double kSecondsPerEntry = 2e-10;
  tasks_.clear();
  if (all < kMinWork) return;
  matrix_work_.seconds = kSecondsPerEntry * all;
  gradient_work_.seconds = 0.5 * matrix_work_.seconds;
  matrix_work_.before = matrix_work_.seconds;
  gradient_work_.before = gradient_work_.seconds;
  const int num_tasks = kTasksPerThread * pool_->num_threads();
  std::vector<int> task_of(n);
  int task = 0;
  double done = 0.0;
  for (Index j = 0; j < n; ++j) {
    while (task + 1 < num_tasks && done > all * (task + 1) / num_tasks) ++task;
    task_of[j] = task;
    done += work[j];
  }
  tasks_.assign(num_tasks, {});
  for (ColumnTask& t : tasks_) {
    t.jacobian.resize(jacobian_.size());
    t.gradient.resize(gradient_.size());
  }
  for (size_t u = 0; u < units_.size(); ++u) {
    const Unit& unit = units_[u];
    int run = unit.first_run;
    int last = -1;
    for (int b = 0; b < unit.num_cols; ++b) {
      const int owner = task_of[cols_[unit.first_col + b]];
      if (owner != last) {
        tasks_[owner].parts.push_back(
            {.unit = static_cast<int>(u), .begin = b, .first_run = run});
        last = owner;
      }
      tasks_[owner].parts.back().end = b + 1;
      for (int a = b; a < unit.num_cols; ++run) a += runs_[run].size;
    }
  }
}

template <typename F>
void GaussNewtonAssembler::ForEachPart(LoopWork* work, const F& add) {
  if (tasks_.empty()) {
    for (size_t u = 0; u < units_.size(); ++u) {
      const Unit& unit = units_[u];
      add(UnitPart{.unit = static_cast<int>(u),
                   .begin = 0,
                   .end = unit.num_cols,
                   .first_run = unit.first_run},
          jacobian_.data(), gradient_.data());
    }
    return;
  }
  pool_->For(static_cast<Index>(tasks_.size()), work, [&](Index t) {
    ColumnTask& task = tasks_[t];
    for (const UnitPart& part : task.parts) {
      add(part, task.jacobian.data(), task.gradient.data());
    }
  });
}

void GaussNewtonAssembler::LoadUnit(const Residuals& at, const Unit& unit,
                                    double* jacobian, double* gradient) const {
  const Index cols = unit.num_cols;
  std::fill_n(jacobian, cols * unit.size, 0.0);
  const double* values = at.jacobian.values().data();
  const Load* loads = loads_.data() + unit.first_load;
  for (int l = 0; l < unit.num_loads; ++l) {
    const Load& load = loads[l];
    for (int k = 0; k < load.size; ++k) {
      jacobian[load.to + k] +=
          values[load.position + static_cast<Index>(k) * load.stride];
    }
  }
  std::fill_n(gradient, cols, 0.0);
  for (Index i = 0; i < unit.size; ++i) {
    const double r = at.residuals[unit.row + i];
    const double* row = jacobian + i * cols;
    for (Index j = 0; j < cols; ++j) gradient[j] += r * row[j];
  }
}

void GaussNewtonAssembler::AddGradient(const Residuals& at,
                                       Eigen::VectorXd& gradient,
                                       Eigen::VectorXd& diagonal) {
  ForEachPart(&gradient_work_,
              [&](const UnitPart& part, double* jacobian, double* local) {
                AddUnitGradient(at, part, jacobian, local, gradient.data(),
                                diagonal.data());
              });
}

void GaussNewtonAssembler::AddUnitGradient(const Residuals& at,
                                           const UnitPart& part,
                                           double* jacobian, double* local,
                                           double* gradient,
                                           double* diagonal) const {
  const Unit& unit = units_[part.unit];
  const int* unit_cols = cols_.data() + unit.first_col;
  LoadUnit(at, unit, jacobian, local);
  const GaussNewtonWeight weight = EvaluateGaussNewtonWeight(
      (*groups_)[unit.group].loss,
      at.residuals.segment(unit.row, unit.size).squaredNorm());
  const Index cols = unit.num_cols;
  for (Index j = part.begin; j < part.end; ++j) {
    double squares = 0.0;
    for (Index i = 0; i < unit.size; ++i) {
      const double entry = jacobian[j + i * cols];
      squares += entry * entry;
    }
    const double product = local[j];
    // The first weight is that of the residual itself, too.
    gradient[unit_cols[j]] += weight.first * product;
    diagonal[unit_cols[j]] +=
        weight.first * squares + weight.second * product * product;
  }
}

void GaussNewtonAssembler::AddMatrix(const Residuals& at, double scale,
                                     const HessianSources* sources,
                                     VectorRef values) {
  double* data = values.data();
  ForEachPart(&matrix_work_,
              [&](const UnitPart& part, double* jacobian, double* local) {
                AddUnitMatrix(at, part, scale, sources, jacobian, local, data);
              });
}

void GaussNewtonAssembler::AddUnitMatrix(const Residuals& at,
                                         const UnitPart& part, double scale,
                                         const HessianSources* sources,
                                         double* jacobian, double* local,
                                         double* values) const {
  const Unit& unit = units_[part.unit];
  const Run* run = runs_.data() + part.first_run;
  LoadUnit(at, unit, jacobian, local);
  const GaussNewtonWeight weight = EvaluateGaussNewtonWeight(
      (*groups_)[unit.group].loss,
      at.residuals.segment(unit.row, unit.size).squaredNorm(),
      sources != nullptr && (*sources)[unit.group].has_value());
  const Index cols = unit.num_cols;
  // The second term is that of one more row.
  Index rows = unit.size;
  if (weight.second != 0.0) {
    std::copy_n(local, cols, jacobian + rows * cols);
    ++rows;
  }
  for (Index b = part.begin; b < part.end; ++b) {
    for (Index a = b; a < cols; ++run) {
      double* target = values + run->slot;
      const auto factor = [&](Index i) {
        return scale * (i < unit.size ? weight.first : weight.second) *
               jacobian[b + i * cols];
      };
      // Along the columns, which vectorizes, and mostly two rows at a time,
      // since images and planes have two dimensions.
      Index i = 0;
      for (; i + 1 < rows; i += 2) {
        const double* row = jacobian + a + i * cols;
        const double first = factor(i), second = factor(i + 1);
        for (Index k = 0; k < run->size; ++k) {
          target[k] += first * row[k] + second * row[k + cols];
        }
      }
      if (i < rows) {
        const double* row = jacobian + a + i * cols;
        const double first = factor(i);
        for (Index k = 0; k < run->size; ++k) target[k] += first * row[k];
      }
      a += run->size;
    }
  }
}

}  // namespace talweg
