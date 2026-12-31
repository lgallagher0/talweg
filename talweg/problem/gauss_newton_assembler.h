#pragma once

#include <optional>
#include <vector>

#include "talweg/core/stored_matrix.h"
#include "talweg/core/thread_pool.h"
#include "talweg/core/types.h"
#include "talweg/problem/structure.h"

namespace talweg {

// Adds residuals to gradients and Gauss-Newton matrices whose storage is not
// dense. Works on one unit after the other: the residuals that share a robust
// loss, or rows of a least-squares group that depend on the same variables.
// The Gauss-Newton matrix of a unit is dense in those.
class GaussNewtonAssembler {
 public:
  struct Residuals {
    const Eigen::VectorXd& residuals;
    const StoredMatrix& jacobian;
  };
  // By group: where second derivatives of its residuals come from.
  using HessianSources = std::vector<std::optional<DerivativeSource>>;

  // Has to be set up before anything else is called. `groups` must stay where
  // they are. The pool may be null.
  void SetUp(const std::vector<ResidualGroup>* groups,
             const SparseIndex& jacobian, Index num_steps, ThreadPool* pool);
  // The lower triangle of J' J, column by column.
  SparsityPattern Pattern() const;
  // Finds the entries of Pattern() in `index`, whose values start at `offset`
  // of those that AddMatrix gets. Call it once.
  void Place(const SparseIndex& index, Index offset);

  // Adds to the gradient of the sum of losses, and to the diagonal of its
  // Gauss-Newton matrix.
  void AddGradient(const Residuals& at, Eigen::VectorXd& gradient,
                   Eigen::VectorXd& diagonal);
  // Adds `scale` times the Gauss-Newton matrix. If `sources` is not null,
  // groups that have one use their loss as it is.
  void AddMatrix(const Residuals& at, double scale,
                 const HessianSources* sources, VectorRef values);

 private:
  // How units are found, before Place().
  struct WideUnit {
    struct Entry {
      Index position;  // In the residual Jacobian's values.
      Index row;       // Relative to the unit.
      Index col;       // Into `cols`.
    };
    Index row = 0;
    Index size = 0;
    Index group = 0;
    std::vector<Index> cols;
    std::vector<Entry> entries;
  };

  // All units are kept in a few arrays that are read from front to back. With
  // an index for every entry, they would take several times the memory of the
  // derivatives themselves. Problems made of blocks have few and long runs
  // instead.
  struct Unit {
    int row = 0;
    int size = 0;
    int group = 0;
    int num_cols = 0;
    int num_loads = 0;
    int first_col = 0;  // In cols_, and so on.
    int first_load = 0;
    int first_run = 0;
  };
  // Every `stride`-th value of the residual Jacobian, from `position` on, goes
  // to `to` and what follows. The unit's part is stored row by row.
  struct Load {
    int position;
    int stride;
    int to;
    int size;
  };
  // Where the lower triangle goes in the Hessian's values, column by column.
  // None crosses a column.
  struct Run {
    int slot;
    int size;
  };

  // The part of a unit that ends up in some columns of the Hessian: those of
  // its own columns from `begin` on, before `end`.
  struct UnitPart {
    int unit = 0;
    int begin = 0;
    int end = 0;
    int first_run = 0;  // Of column `begin`.
  };
  // All that is added to a range of the Hessian's columns, in the order of the
  // units, so that sums do not depend on how columns are split.
  struct ColumnTask {
    std::vector<UnitPart> parts;
    std::vector<double> jacobian;  // Scratch space, as jacobian_.
    std::vector<double> gradient;
  };

  void AddUnit(Index row, Index size, Index group,
               const std::vector<std::vector<WideUnit::Entry>>& by_row);
  void SplitColumns();
  // Calls add(part, jacobian, gradient) for all units, with scratch space for
  // LoadUnit. On several threads, each unit may come in several parts.
  template <typename F>
  void ForEachPart(LoopWork* work, const F& add);
  // Loads the unit's part of the Jacobian into `jacobian`, row by row, and J' r
  // into `gradient`.
  void LoadUnit(const Residuals& at, const Unit& unit, double* jacobian,
                double* gradient) const;
  void AddUnitGradient(const Residuals& at, const UnitPart& part,
                       double* jacobian, double* local, double* gradient,
                       double* diagonal) const;
  void AddUnitMatrix(const Residuals& at, const UnitPart& part, double scale,
                     const HessianSources* sources, double* jacobian,
                     double* local, double* values) const;

  const std::vector<ResidualGroup>* groups_ = nullptr;
  Index num_steps_ = 0;
  ThreadPool* pool_ = nullptr;
  std::vector<WideUnit> wide_units_;  // Empty after Place().
  std::vector<Unit> units_;
  std::vector<int> cols_;
  std::vector<Load> loads_;
  std::vector<Run> runs_;
  std::vector<ColumnTask> tasks_;  // Only with a pool.
  LoopWork gradient_work_;
  LoopWork matrix_work_;
  std::vector<double> jacobian_;  // Scratch space for one unit.
  std::vector<double> gradient_;
};

}  // namespace talweg
