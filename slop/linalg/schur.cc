// The Schur complement solver: eliminates small blocks of variables one by one,
// with their rows, and solves the rest with another solver.
//
// For a block p with kept rows r, linked to the kept variables f:
//
//   [ E   A'  W' ] [ dp ]   [ b_p ]
//   [ A  -D   B  ] [ y  ] = [ b_r ]
//   [ W   B'  F  ] [ df ]   [ b_f ]
//
// With E = L L',  Y = W L^-T,  G = A L^-T,  M = D + G G',  C = B - G Y':
//
//   F  <-  F - Y Y' + C' M^-1 C
//
// Eliminating the block first keeps large penalties harmless: D only enters
// through M, where it is added to something that is not small. Rows with a D
// that is safe to divide by are folded into E, W and F first, which is cheaper.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "slop/core/lapack.h"
#include "slop/core/thread_pool.h"
#include "slop/linalg/backends.h"
#include "slop/linalg/elimination_plan.h"
#include "slop/linalg/runs.h"
#include "slop/linalg/small_blocks.h"
#include "slop/linalg/solvers.h"

namespace slop {
namespace {

using small_blocks::AddProducts;
using small_blocks::Factorize;
using small_blocks::SolveLower;
using small_blocks::SolveUpper;

// As in DenseKkt.
constexpr double kMaxFoldRatio = 100.0;
// How much larger the terms of a row may get than those of the kept variables.
constexpr double kMaxGrowth = 1e6;

// Only asked once something went wrong: values that are not finite end up in a
// pivot, where they look like wrong inertia.
bool IsFinite(const KktSystem& system) {
  return (system.hessian == nullptr || system.hessian->values().allFinite()) &&
         system.jacobian->values().allFinite();
}

const SparseIndex* IndexOf(const StoredMatrix* matrix) {
  return matrix == nullptr || matrix->is_dense() ? nullptr : &matrix->index();
}

class Schur final : public KktSolver {
 public:
  explicit Schur(ThreadPool* pool) : pool_(pool) {}

  absl::Status Analyze(const KktSystem& system) override {
    for (const StoredMatrix* matrix : {system.hessian, system.jacobian}) {
      if (matrix != nullptr && matrix->is_dense() && matrix->rows() > 0) {
        return absl::InvalidArgumentError(
            "the Schur complement solver needs a sparse layout");
      }
    }
    if (system.low_rank != nullptr) {
      return absl::InvalidArgumentError("low_rank needs WithLowRank");
    }
    plan_ = PlanElimination(system.num_steps(), system.num_rows(),
                            IndexOf(system.hessian), IndexOf(system.jacobian));
    fallback_ = nullptr;
    useless_ = 0;
    reduced_ldl_ = nullptr;
    LayOutClusters();
    LayOutReducedSystem(system);
    LayOutBatches();
    LayOutRows(system);
    LayOutHessian(system);
    reduced_.hessian = &reduced_hessian_;
    reduced_.jacobian = &reduced_jacobian_;
    reduced_.Reset();
    reduced_rhs_.setZero(plan_.num_reduced + plan_.num_reduced_rows, 1);
    reduced_solution_ = reduced_rhs_;
    return AnalyzeReduced(plan_.num_reduced_rows == 0, &reduced_solver_);
  }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    use_fallback_ = false;
    system_ = &system;
    if (!Load(system)) return {FactorStatus::kFailed, std::nullopt};
    has_rows_ = plan_.num_reduced_rows > 0;
    const int failed = EliminateAll();
    if (failed >= 0) {
      if (!IsFinite(system)) return {FactorStatus::kFailed, std::nullopt};
      // Without rows to make up for it, one bad block is enough.
      if (clusters_[failed].num_kept == 0) {
        return {FactorStatus::kWrongInertia, std::nullopt};
      }
      return UseFallback(system);
    }
    for (const Cluster& c : clusters_) has_rows_ |= c.num_kept > 0;
    active_ = reduced_solver_.get();
    FactorResult result = active_->Factor(reduced_);
    if (result.status == FactorStatus::kFailed) return result;
    if (result.status != FactorStatus::kOk && !IsFinite(system)) {
      return {FactorStatus::kFailed, std::nullopt};
    }
    if (result.status != FactorStatus::kOk && !result.inertia.has_value()) {
      // As with any Cholesky, the matrix may only be badly conditioned. Either
      // way, more damping or regularization helps.
      if (!has_rows_) return {FactorStatus::kWrongInertia, std::nullopt};
      if (reduced_ldl_ == nullptr && !AnalyzeReduced(false, &reduced_ldl_).ok())
        return result;
      active_ = reduced_ldl_.get();
      result = active_->Factor(reduced_);
      if (result.status == FactorStatus::kFailed) return result;
    }
    // With more stiff rows than variables on a block, what is left of them can
    // drown the reduced system.
    if (result.status == FactorStatus::kSingular && MayFallbackHelp()) {
      const FactorResult second = UseFallback(system);
      useless_ = second.status == FactorStatus::kSingular ? useless_ + 1 : 0;
      return second;
    }
    if (result.inertia.has_value()) {
      // Each cluster has the inertia that it should.
      result.inertia->positive += system.num_steps() - plan_.num_reduced;
      result.inertia->negative += system.num_rows() - plan_.num_reduced_rows;
    }
    return result;
  }

  bool ImproveFactors(const KktSystem& system) override {
    // Without rows this is a damped least-squares step with hardly any damping
    // left. It is judged by its cost, and not worth many times the work.
    if (use_fallback_ || !has_rows_ || !MayFallbackHelp()) return false;
    use_fallback_ = UseFallback(system).status == FactorStatus::kOk;
    // Whether solves are accurate now is not known here. Too few tries cost
    // little: the step is then only good to about 1e-9.
    ++useless_;
    return use_fallback_;
  }

  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    if (use_fallback_) {
      const Eigen::MatrixXd copy = rhs;
      fallback_->Solve(copy, rhs);
      return;
    }
    for (Index c = 0; c < rhs.cols(); ++c) SolveOne(rhs.col(c));
  }

 private:
  // Places in the big arrays, for one eliminated block.
  struct Cluster {
    int first = 0;  // Variable.
    int size = 0;
    int neighbor_size = 0;
    Index diagonal = 0;  // In diagonal_: size x size, column by column.
    Index coupling = 0;  // In coupling_: size x neighbor_size.
    Index columns = 0;   // In columns_: reduced variables, neighbor_size.
    Index pairs = 0;     // In pairs_, only with a sparse reduced system.
    int first_row = 0;   // In rows_.
    int num_rows = 0;
    Index row_values = 0;  // In row_values_, see Row.
    int num_kept = 0;      // Rows not folded. They come first in kept_.
    int num_folded = 0;
    Index small = 0;  // In small_: num_rows^2.
  };
  // Clusters with similar neighbors, whose products are added up together. One
  // call of the BLAS for many of them takes a fraction of the time.
  struct Batch {
    int first = 0;  // In batch_clusters_.
    int count = 0;
    int num_rows = 0;  // Sum of the clusters' sizes.
    int size = 0;      // Variables of all neighbors, or 0 to go one by one.
    bool is_large = false;
    std::vector<int> neighbors;  // Kept blocks, in order.
    // Only with a sparse reduced system: as in pairs_, or -1.
    std::vector<Index> pairs;
    // Of each neighbor, its first variable in the batch, and the end.
    std::vector<int> starts;
    // Of each cluster, its first row in the batch and its first one in places.
    std::vector<int> rows;
    std::vector<int> first_place;
    // For each neighbor of each cluster, its first variable in the batch.
    std::vector<int> places;
    // If large, the first neighbors of groups of columns, and the end.
    std::vector<int> panels;
  };
  // Where one batch is worked on.
  struct Workspace {
    std::vector<double> rows;     // The other order of row_values_.
    std::vector<double> factor;   // Couplings, one column per row of Y'.
    std::vector<double> product;  // That times its transpose.
    int failed = -1;              // The first cluster that did.
  };
  // The kept blocks whose columns of the reduced Hessian one thread adds to.
  struct Share {
    int index = 0;
    int count = 1;
    bool Has(int block) const { return count == 1 || block % count == index; }
  };
  // A row of a cluster. Its values are those of the block, then those of the
  // neighbors.
  struct Row {
    int index = 0;    // Among all rows.
    int entries = 0;  // First in row_entries_.
  };
  void LayOutClusters();
  void LayOutReducedSystem(const KktSystem& system);
  void LayOutBatches();
  // Tells the pool about how long loops take, until it has measured them.
  void EstimateWork();
  void LayOutRows(const KktSystem& system);
  void LayOutHessian(const KktSystem& system);
  absl::Status AnalyzeReduced(bool cholesky,
                              std::unique_ptr<KktSolver>* solver) const;

  bool Load(const KktSystem& system);
  // Eliminates all clusters and adds what they leave to the reduced Hessian.
  // Returns the first cluster that failed, or -1.
  //
  // What one batch leaves does not depend on others, and each entry of the
  // reduced Hessian sums it up in the order of the batches. So results are the
  // same for any number of threads.
  int EliminateAll();
  // Returns false if a pivot is too small or a value is not finite.
  bool Eliminate(int c, Workspace* work);
  // Eliminates the clusters of a batch. Also finds the product of their
  // couplings, unless the batch is large or goes one by one.
  void EliminateBatch(const Batch& batch, Workspace* work);
  void LoadFactor(const Batch& batch, int k, double* factor) const;
  // Adds what EliminateBatch() left to a share of the reduced Hessian.
  void AddBatch(const Batch& batch, const Workspace& work, Share share,
                std::vector<double>* buffer);
  // Subtracts the product, whose columns belong to neighbors [begin, end).
  void SubtractProduct(const Batch& batch, const double* product, int begin,
                       int end, Share share);
  // For large batches, the product and its subtraction, by groups of columns.
  void SubtractLargeProduct(const Batch& batch);
  // Adds sign * X' X to the reduced Hessian, for the `inner` x neighbors matrix
  // X of a cluster.
  void AddToReduced(int c, double sign, const double* x, int inner,
                    Share share);
  // Calls body(i) for 0 <= i < count, on several threads if there is a pool.
  template <typename F>
  void ForEach(Index count, LoopWork* work, const F& body) {
    if (pool_ != nullptr) {
      pool_->For(count, work, body);
    } else {
      for (Index i = 0; i < count; ++i) body(i);
    }
  }
  // The parts of a solve before and after the reduced system. `b` is its
  // right-hand side or a part of it, and z its solution.
  void SolveForward(const Cluster& c, double* x, double* y, double* b);
  void SolveBackward(const Cluster& c, const double* z, double* x, double* y);
  // Calls visit(k, value) for the entries of a folded row.
  template <typename F>
  void ForEachEntry(int which, const F& visit) const {
    const double* values = system_->jacobian->values().data();
    for (int p = rows_[which].entries; p < row_entries_end_[which]; ++p) {
      visit(static_cast<int>(row_entries_[p].to), values[row_entries_[p].from]);
    }
  }
  void SolveOne(VectorRef rhs);
  // Factoring everything helps if a block has more stiff rows than variables,
  // or if a stiff row hides a tiny eigenvalue. But a scene that its rows leave
  // free to move is nearly singular for any solver, and finding that out again
  // for every step would take longer than everything else. So in that case it
  // is only tried a few times.
  bool MayFallbackHelp() const {
    constexpr int kMaxUseless = 2;
    return useless_ < kMaxUseless ||
           std::ranges::any_of(
               clusters_, [](const Cluster& c) { return c.num_kept > c.size; });
  }
  FactorResult UseFallback(const KktSystem& system) {
    if (fallback_ == nullptr) {
      fallback_ = MakeMumps();
      if (!fallback_->Analyze(system).ok()) {
        fallback_ = nullptr;
        return {FactorStatus::kFailed, std::nullopt};
      }
    }
    use_fallback_ = true;
    return fallback_->Factor(system);
  }

  // Where entry (i, j) of the reduced Hessian is, i in block a, j in block b,
  // both relative to their blocks.
  Index ReducedPlace(int a, int b, int i, int j) const;

  ThreadPool* pool_;  // Or null.
  LoopWork eliminate_work_;
  LoopWork add_work_;
  LoopWork load_work_;
  LoopWork large_work_;
  LoopWork forward_work_;
  LoopWork backward_work_;

  EliminationPlan plan_;
  std::vector<Cluster> clusters_;
  std::vector<double> diagonal_;  // E, then L.
  std::vector<double> coupling_;  // W', then Y'.
  std::vector<int> columns_;
  std::vector<Row> rows_;
  std::vector<EntryCopy> row_entries_;  // `to` is relative to the row's values.
  std::vector<int> row_entries_end_;
  // For each cluster: its kept rows of [A, B], one after the other, then
  // turned into G and M_L^-1 C. Then, from the end backward, the folded rows,
  // divided by the root of D.
  std::vector<double> row_values_;
  std::vector<double> small_;      // Factors of M.
  std::vector<int> kept_;          // Rows, indexed like rows_.
  std::vector<double> inverse_d_;  // By row. Zero unless folded.
  std::vector<double> kept_rhs_;   // L_M^-1 u, indexed like rows_.
  std::vector<double> kept_size_;  // Also indexed like rows_.

  bool dense_ = true;  // The reduced Hessian.
  // Sparse only. For each pair of linked kept blocks, its first value. Pairs
  // of a block with itself store the lower triangle only.
  absl::flat_hash_map<std::int64_t, Index> pair_place_;
  std::vector<Index> pairs_;

  std::vector<Batch> batches_;
  std::vector<int> batch_clusters_;
  std::vector<Workspace> workspaces_;             // One per batch in flight.
  Workspace large_;                               // For large ones.
  std::vector<std::vector<double>> row_buffers_;  // One per share.
  // Right-hand sides of the reduced system that are summed up at the end, one
  // per range of clusters. Empty if there is only one range.
  std::vector<Eigen::VectorXd> partial_rhs_;

  // From the Hessian. Those of cluster c start at first_*_run_[c].
  std::vector<EntryRun> to_diagonal_;
  std::vector<EntryRun> to_coupling_;
  std::vector<int> first_diagonal_run_;
  std::vector<int> first_coupling_run_;
  std::vector<EntryRun> to_reduced_;
  std::vector<EntryRun> to_jacobian_;
  std::vector<Index> reduced_diagonal_;  // Places in the reduced Hessian.
  std::vector<double> reduced_size_;     // Diagonal of F.

  const KktSystem* system_ = nullptr;
  KktSystem reduced_;
  StoredMatrix reduced_hessian_;
  double* reduced_hessian_values_ = nullptr;
  StoredMatrix reduced_jacobian_;
  std::unique_ptr<KktSolver> reduced_solver_;
  std::unique_ptr<KktSolver> reduced_ldl_;  // If Cholesky gives up.
  KktSolver* active_ = nullptr;
  Eigen::MatrixXd reduced_rhs_;
  Eigen::MatrixXd reduced_solution_;
  std::unique_ptr<KktSolver> fallback_;
  bool use_fallback_ = false;
  int useless_ = 0;        // Times in a row that it did not help.
  bool has_rows_ = false;  // Any that are not folded.
};

void Schur::LayOutClusters() {
  clusters_.clear();
  columns_.clear();
  Index diagonal = 0, coupling = 0;
  int row = 0;
  for (const EliminationPlan::Cluster& from : plan_.clusters) {
    Cluster& c = clusters_.emplace_back();
    c.first = plan_.blocks[from.block].start;
    c.size = from.size;
    c.neighbor_size = from.neighbor_size;
    c.diagonal = diagonal;
    c.coupling = coupling;
    c.columns = static_cast<Index>(columns_.size());
    c.first_row = row;
    c.num_rows = static_cast<int>(from.rows.size());
    diagonal += c.size * c.size;
    coupling += static_cast<Index>(c.size) * c.neighbor_size;
    row += c.num_rows;
    for (int b : from.neighbors) {
      const EliminationPlan::Block& block = plan_.blocks[b];
      for (int j = 0; j < block.size; ++j) {
        columns_.push_back(block.reduced + j);
      }
    }
  }
  diagonal_.assign(diagonal, 0.0);
  coupling_.assign(coupling, 0.0);
}

Index Schur::ReducedPlace(int a, int b, int i, int j) const {
  if (dense_) {
    return plan_.blocks[a].reduced + i +
           static_cast<Index>(plan_.blocks[b].reduced + j) * plan_.num_reduced;
  }
  const Index start = pair_place_.at(static_cast<std::int64_t>(b) << 32 | a);
  const int rows = plan_.blocks[a].size;
  // Columns of a triangle get shorter.
  return a == b ? start + i + j * rows - j * (j + 1) / 2 : start + i + j * rows;
}

void Schur::LayOutReducedSystem(const KktSystem& system) {
  const Index n = plan_.num_reduced;
  // All pairs of blocks that are linked, now or by an elimination.
  std::vector<std::int64_t> pairs;
  const auto add = [&](int a, int b) {  // a >= b
    pairs.push_back(static_cast<std::int64_t>(b) << 32 | a);
  };
  const auto compact = [&] {
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  };
  for (size_t b = 0; b < plan_.blocks.size(); ++b) {
    if (plan_.blocks[b].reduced >= 0) {
      add(static_cast<int>(b), static_cast<int>(b));
    }
  }
  if (const SparseIndex* index = IndexOf(system.hessian)) {
    for (Index j = 0; j < index->cols; ++j) {
      const int b = plan_.block_of[j];
      if (plan_.blocks[b].reduced < 0) continue;
      int last = -1;
      for (Index p = index->col_start[j]; p < index->col_start[j + 1]; ++p) {
        const int a = plan_.block_of[index->row[p]];
        if (a != last && plan_.blocks[a].reduced >= 0) add(a, b);
        last = a;
      }
    }
  }
  size_t limit = 1 << 22;
  for (const EliminationPlan::Cluster& cluster : plan_.clusters) {
    const std::vector<int>& f = cluster.neighbors;
    for (size_t b = 0; b < f.size(); ++b) {
      for (size_t a = b; a < f.size(); ++a) add(f[a], f[b]);
    }
    if (pairs.size() > limit) {
      compact();
      limit = std::max(limit, 2 * pairs.size());
    }
  }
  compact();

  double entries = 0.0;
  for (std::int64_t pair : pairs) {
    entries += static_cast<double>(plan_.blocks[pair & 0xffffffff].size) *
               plan_.blocks[pair >> 32].size;
  }
  // A dense factorization runs at many times the speed of a sparse one.
  constexpr Index kAlwaysDense = 200;
  constexpr Index kNeverDense = 12'000;
  constexpr double kMinShare = 0.1;
  dense_ =
      n <= kAlwaysDense ||
      (n <= kNeverDense && entries >= kMinShare * static_cast<double>(n) * n);
  pair_place_.clear();
  pairs_.clear();
  if (dense_) {
    reduced_hessian_ = StoredMatrix::Dense(n, n, /*symmetric=*/true);
    return;
  }
  SparsityPattern pattern;
  for (std::int64_t pair : pairs) {
    const EliminationPlan::Block& row = plan_.blocks[pair & 0xffffffff];
    const EliminationPlan::Block& col = plan_.blocks[pair >> 32];
    pair_place_[pair] = static_cast<Index>(pattern.nonzeros.size());
    const bool triangle = &row == &col;
    for (int j = 0; j < col.size; ++j) {
      for (int i = triangle ? j : 0; i < row.size; ++i) {
        pattern.nonzeros.emplace_back(row.reduced + i, col.reduced + j);
      }
    }
  }
  reduced_hessian_ = StoredMatrix::Sparse(n, n, pattern, /*symmetric=*/true);
  for (size_t c = 0; c < clusters_.size(); ++c) {
    clusters_[c].pairs = static_cast<Index>(pairs_.size());
    const std::vector<int>& f = plan_.clusters[c].neighbors;
    for (size_t b = 0; b < f.size(); ++b) {
      for (size_t a = b; a < f.size(); ++a) {
        pairs_.push_back(ReducedPlace(f[a], f[b], 0, 0));
      }
    }
  }
}

void Schur::LayOutBatches() {
  // How much faster the BLAS is than AddProducts(), at least.
  constexpr double kSpeed = 5.0;
  // How much work a batch may waste on zeros.
  constexpr double kMaxWaste = 4.0;
  constexpr int kMaxRows = 192;
  // Above this, several threads share one batch.
  constexpr int kMaxSmall = 400;
  constexpr int kPanel = 96;
  const auto neighbors = [&](int c) -> const std::vector<int>& {
    return plan_.clusters[c].neighbors;
  };
  batch_clusters_.resize(clusters_.size());
  std::iota(batch_clusters_.begin(), batch_clusters_.end(), 0);
  std::ranges::stable_sort(batch_clusters_, [&](int a, int b) {
    return neighbors(a) < neighbors(b);
  });
  batches_.clear();
  const int end = static_cast<int>(batch_clusters_.size());
  double largest_factor = 0.0, largest_product = 0.0;
  double large_factor = 0.0, large_product = 0.0;
  std::vector<int> merged;
  for (int first = 0; first < end;) {
    Batch batch{.first = first};
    double useful = 0.0;  // Work without batches.
    for (int k = first; k < end; ++k) {
      const Cluster& c = clusters_[batch_clusters_[k]];
      const std::vector<int>& more = neighbors(batch_clusters_[k]);
      merged.clear();
      std::ranges::set_union(batch.neighbors, more, std::back_inserter(merged));
      double size = 0.0;
      for (int b : merged) size += plan_.blocks[b].size;
      const int num_rows = batch.num_rows + c.size;
      const double work =
          useful + 1.0 * c.size * c.neighbor_size * c.neighbor_size;
      if (k > first &&
          (num_rows > kMaxRows || num_rows * size * size > kMaxWaste * work)) {
        break;
      }
      std::swap(batch.neighbors, merged);
      batch.size = static_cast<int>(size);
      batch.num_rows = num_rows;
      ++batch.count;
      useful = work;
    }
    first += batch.count;
    const double size = batch.size;
    // Adding the product to the reduced system takes time too.
    if (size * size * (batch.num_rows / kSpeed + 4.0) > useful) {
      batch.size = 0;
      batches_.push_back(std::move(batch));
      continue;
    }
    std::vector<int> place(plan_.blocks.size());
    int next = 0;
    for (int b : batch.neighbors) {
      place[b] = next;
      batch.starts.push_back(next);
      next += plan_.blocks[b].size;
    }
    batch.starts.push_back(next);
    int row = 0;
    for (int k = batch.first; k < batch.first + batch.count; ++k) {
      batch.rows.push_back(row);
      batch.first_place.push_back(static_cast<int>(batch.places.size()));
      row += clusters_[batch_clusters_[k]].size;
      for (int b : neighbors(batch_clusters_[k])) {
        batch.places.push_back(place[b]);
      }
    }
    if (!dense_) {
      for (size_t b = 0; b < batch.neighbors.size(); ++b) {
        for (size_t a = b; a < batch.neighbors.size(); ++a) {
          const auto found = pair_place_.find(
              static_cast<std::int64_t>(batch.neighbors[b]) << 32 |
              batch.neighbors[a]);
          batch.pairs.push_back(found == pair_place_.end() ? -1
                                                           : found->second);
        }
      }
    }
    batch.is_large = batch.size > kMaxSmall;
    if (batch.is_large) {
      batch.panels = {0};
      const int count = static_cast<int>(batch.neighbors.size());
      for (int b = 1; b < count; ++b) {
        if (batch.starts[b] - batch.starts[batch.panels.back()] >= kPanel) {
          batch.panels.push_back(b);
        }
      }
      batch.panels.push_back(count);
      large_factor = std::max(large_factor, size * batch.num_rows);
      large_product = std::max(large_product, size * size);
    } else {
      largest_factor = std::max(largest_factor, size * batch.num_rows);
      largest_product = std::max(largest_product, size * size);
    }
    batches_.push_back(std::move(batch));
  }
  constexpr int kPerThread = 4;
  const int threads = pool_ == nullptr ? 1 : pool_->num_threads();
  workspaces_.assign(threads == 1 ? 1 : kPerThread * threads, {});
  for (Workspace& work : workspaces_) {
    work.factor.resize(static_cast<size_t>(largest_factor));
    work.product.resize(static_cast<size_t>(largest_product));
  }
  large_.factor.resize(static_cast<size_t>(large_factor));
  large_.product.resize(static_cast<size_t>(large_product));
  row_buffers_.assign(threads == 1 ? 1 : 2 * threads, {});

  EstimateWork();

  // A range of clusters each, as far as summing up takes little time.
  constexpr int kMaxRanges = 16;
  partial_rhs_.clear();
  if (static_cast<double>(coupling_.size()) >
      8.0 * kMaxRanges * plan_.num_reduced) {
    partial_rhs_.assign(kMaxRanges, Eigen::VectorXd::Zero(plan_.num_reduced));
  }
}

void Schur::EstimateWork() {
  double eliminate = 0.0, add = 0.0, solve = 0.0, large = 0.0;
  int num_large = 0;
  for (const Batch& batch : batches_) {
    const double square = 1.0 * batch.size * batch.size;
    for (int k = batch.first; k < batch.first + batch.count; ++k) {
      const Cluster& c = clusters_[batch_clusters_[k]];
      eliminate += 1.0 * c.size * c.size * c.neighbor_size;
      solve += 1.0 * c.size * c.neighbor_size;
      if (batch.size == 0) {
        add += 0.5 * c.size * c.neighbor_size * c.neighbor_size;
      }
    }
    if (batch.is_large) {
      large += 0.5 * square * batch.num_rows;
      ++num_large;
    } else {
      eliminate += 0.05 * square * batch.num_rows;
      add += 0.5 * square;
    }
  }
  constexpr double kSeconds = 2e-10;  // Per product.
  const double num_groups =
      std::max(1.0, std::ceil(1.0 * batches_.size() / workspaces_.size()));
  const auto set = [](double seconds, LoopWork* work) {
    *work = {.seconds = seconds, .before = seconds};
  };
  set(kSeconds * eliminate / num_groups, &eliminate_work_);
  set(kSeconds * add / num_groups, &add_work_);
  set(0.2 * kSeconds * large / std::max(1, num_large), &large_work_);
  set(kSeconds * solve, &forward_work_);
  set(kSeconds * solve, &backward_work_);
}

void Schur::LayOutRows(const KktSystem& system) {
  const Index m = system.num_rows();
  // Where each kept block starts among the neighbors of the current cluster.
  std::vector<int> offset(plan_.blocks.size(), -1);
  std::vector<std::vector<EntryCopy>> by_row(m);  // `to` is a variable for now.
  SparsityPattern kept;
  std::vector<EntryCopy> to_jacobian;
  std::vector<Index> kept_from;
  if (const SparseIndex* index = IndexOf(system.jacobian)) {
    for (Index j = 0; j < index->cols; ++j) {
      for (Index p = index->col_start[j]; p < index->col_start[j + 1]; ++p) {
        const Index i = index->row[p];
        if (plan_.cluster_of_row[i] >= 0) {
          by_row[i].push_back({index->position[p], j});
        } else {
          const EliminationPlan::Block& block = plan_.blocks[plan_.block_of[j]];
          kept.nonzeros.emplace_back(plan_.reduced_row[i],
                                     block.reduced + j - block.start);
          kept_from.push_back(index->position[p]);
        }
      }
    }
  }
  const Index rows = plan_.num_reduced_rows;
  const Index cols = plan_.num_reduced;
  if (dense_) {
    reduced_jacobian_ = StoredMatrix::Dense(rows, cols);
    for (size_t k = 0; k < kept_from.size(); ++k) {
      const auto& [row, col] = kept.nonzeros[k];
      to_jacobian.push_back({kept_from[k], row + col * rows});
    }
  } else {
    reduced_jacobian_ = StoredMatrix::Sparse(rows, cols, kept);
    for (size_t k = 0; k < kept_from.size(); ++k) {
      to_jacobian.push_back({kept_from[k], static_cast<Index>(k)});
    }
  }
  to_jacobian_ = FindRuns(&to_jacobian);

  rows_.clear();
  row_entries_.clear();
  row_entries_end_.clear();
  Index row_values = 0, small = 0;
  Index largest = 0;
  for (size_t c = 0; c < clusters_.size(); ++c) {
    Cluster& cluster = clusters_[c];
    const EliminationPlan::Cluster& from = plan_.clusters[c];
    int next = cluster.size;
    for (int b : from.neighbors) {
      offset[b] = next;
      next += plan_.blocks[b].size;
    }
    offset[from.block] = 0;
    for (int i : from.rows) {
      rows_.push_back(
          {.index = i, .entries = static_cast<int>(row_entries_.size())});
      for (const EntryCopy& entry : by_row[i]) {
        const int b = plan_.block_of[entry.to];
        row_entries_.push_back(
            {entry.from, offset[b] + entry.to - plan_.blocks[b].start});
      }
      row_entries_end_.push_back(static_cast<int>(row_entries_.size()));
    }
    cluster.row_values = row_values;
    cluster.small = small;
    const Index width = cluster.size + cluster.neighbor_size;
    row_values += cluster.num_rows * width;
    small += static_cast<Index>(cluster.num_rows) * cluster.num_rows;
    largest = std::max(largest, cluster.num_rows * width);
  }
  row_values_.assign(row_values, 0.0);
  small_.assign(small, 0.0);
  kept_.assign(rows_.size(), 0);
  kept_rhs_.assign(rows_.size(), 0.0);
  inverse_d_.assign(m, 0.0);
  kept_size_.assign(rows_.size(), 0.0);
  for (Workspace& work : workspaces_) work.rows.resize(largest);
  for (std::vector<double>& buffer : row_buffers_) buffer.resize(largest);
}

void Schur::LayOutHessian(const KktSystem& system) {
  std::vector<EntryCopy> to_diagonal, to_coupling, to_reduced;
  to_diagonal_.clear();
  to_coupling_.clear();
  to_reduced_.clear();
  first_diagonal_run_.assign(clusters_.size() + 1, 0);
  first_coupling_run_.assign(clusters_.size() + 1, 0);
  reduced_diagonal_.clear();
  for (size_t b = 0; b < plan_.blocks.size(); ++b) {
    if (plan_.blocks[b].reduced < 0) continue;
    for (int j = 0; j < plan_.blocks[b].size; ++j) {
      reduced_diagonal_.push_back(
          ReducedPlace(static_cast<int>(b), static_cast<int>(b), j, j));
    }
  }
  reduced_size_.assign(plan_.num_reduced, 0.0);
  const SparseIndex* index = IndexOf(system.hessian);
  if (index == nullptr) return;
  std::vector<std::vector<int>> offsets(clusters_.size());
  for (size_t c = 0; c < clusters_.size(); ++c) {
    int next = 0;
    for (int b : plan_.clusters[c].neighbors) {
      offsets[c].push_back(next);
      next += plan_.blocks[b].size;
    }
  }
  for (Index j = 0; j < index->cols; ++j) {
    const int b = plan_.block_of[j];
    const int cluster_b = plan_.cluster_of[b];
    const int in_b = static_cast<int>(j) - plan_.blocks[b].start;
    for (Index p = index->col_start[j]; p < index->col_start[j + 1]; ++p) {
      const Index i = index->row[p];
      const int a = plan_.block_of[i];
      const int cluster_a = plan_.cluster_of[a];
      const int in_a = static_cast<int>(i) - plan_.blocks[a].start;
      const Index from = index->position[p];
      if (cluster_a < 0 && cluster_b < 0) {
        to_reduced.push_back({from, ReducedPlace(a, b, in_a, in_b)});
      } else if (cluster_a >= 0 && cluster_b >= 0) {  // The same one.
        const Cluster& c = clusters_[cluster_a];
        to_diagonal.push_back({from, c.diagonal + in_a + in_b * c.size});
      } else {
        const int which = std::max(cluster_a, cluster_b);
        const int other = cluster_a >= 0 ? b : a;
        const int in_block = cluster_a >= 0 ? in_a : in_b;
        const int in_other = cluster_a >= 0 ? in_b : in_a;
        const Cluster& c = clusters_[which];
        const std::vector<int>& f = plan_.clusters[which].neighbors;
        const auto k = std::lower_bound(f.begin(), f.end(), other) - f.begin();
        to_coupling.push_back(
            {from,
             c.coupling + in_block +
                 static_cast<Index>(offsets[which][k] + in_other) * c.size});
      }
    }
  }
  std::vector<Index> diagonals, couplings;
  for (const Cluster& c : clusters_) {
    diagonals.push_back(c.diagonal);
    couplings.push_back(c.coupling);
  }
  to_diagonal_ = FindRuns(&to_diagonal, diagonals);
  to_coupling_ = FindRuns(&to_coupling, couplings);
  to_reduced_ = FindRuns(&to_reduced);
  const auto set_first = [&](const std::vector<EntryRun>& runs,
                             const std::vector<Index>& starts,
                             std::vector<int>* first) {
    size_t run = 0;
    for (size_t c = 0; c < starts.size(); ++c) {
      while (run < runs.size() && runs[run].to < starts[c]) ++run;
      (*first)[c] = static_cast<int>(run);
    }
    first->back() = static_cast<int>(runs.size());
  };
  set_first(to_diagonal_, diagonals, &first_diagonal_run_);
  set_first(to_coupling_, couplings, &first_coupling_run_);
}

absl::Status Schur::AnalyzeReduced(bool cholesky,
                                   std::unique_ptr<KktSolver>* solver) const {
  // The sparse Cholesky goes entry by entry. MUMPS works with blocks, which
  // pays off once there are enough.
  constexpr Index kMaxSimple = 10'000;
  if (dense_) {
    *solver = cholesky ? MakeDenseCholesky() : MakeDenseLdl();
  } else if (cholesky && reduced_hessian_.values().size() < kMaxSimple) {
    *solver = MakeSparseCholesky();
  } else {
    *solver = MakeMumps();
  }
  // Solutions are refined here, for the whole system. Without rows, no better
  // factors are wanted either: see ImproveFactors.
  (*solver)->set_refinement(
      {.max_refinements = 0, .tolerance = cholesky ? kInfinity : 1e-10});
  return (*solver)->Analyze(reduced_);
}

bool Schur::Load(const KktSystem& system) {
  reduced_hessian_.values().setZero();
  reduced_hessian_values_ = reduced_hessian_.values().data();
  reduced_jacobian_.values().setZero();
  double sum = 0.0;  // Not finite if any value is not.
  if (system.hessian != nullptr) {
    for (const EntryRun& run : to_reduced_) {
      sum += AddRun(run, system.hessian->values().data(),
                    reduced_hessian_.values().data());
    }
  }
  for (const EntryRun& run : to_jacobian_) {
    sum += AddRun(run, system.jacobian->values().data(),
                  reduced_jacobian_.values().data());
  }

  reduced_.dual_regularization = system.dual_regularization;
  if (system.pinned.empty()) {
    reduced_.pinned.clear();
  } else {
    reduced_.pinned.resize(plan_.num_reduced);
  }
  for (const EliminationPlan::Block& block : plan_.blocks) {
    if (block.reduced < 0) continue;
    for (int j = 0; j < block.size; ++j) {
      const int k = block.reduced + j;
      reduced_.diagonal[k] = system.diagonal[block.start + j];
      if (!system.pinned.empty()) {
        reduced_.pinned[k] = system.pinned[block.start + j];
      }
      reduced_size_[k] = reduced_.diagonal[k] +
                         reduced_hessian_.values()[reduced_diagonal_[k]];
    }
  }
  for (Index i = 0; i < system.num_rows(); ++i) {
    const int k = plan_.reduced_row[i];
    if (system.kinds[i] != RowKind::kInactive) sum += 0.0 * system.d[i];
    if (k < 0) continue;
    reduced_.kinds[k] = system.kinds[i];
    reduced_.d[k] = system.d[i];
  }
  for (Index j = 0; j < system.num_steps(); ++j) {
    sum += 0.0 * system.diagonal[j];
  }
  return sum == 0.0;
}

void Schur::AddToReduced(int c, double sign, const double* x, int inner,
                         Share share) {
  const std::vector<int>& f = plan_.clusters[c].neighbors;
  double* values = reduced_hessian_values_;
  const Index* pair = dense_ ? nullptr : pairs_.data() + clusters_[c].pairs;
  const double* right = x;
  for (size_t b = 0; b < f.size(); ++b) {
    const EliminationPlan::Block& col = plan_.blocks[f[b]];
    if (!share.Has(f[b])) {
      right += static_cast<Index>(inner) * col.size;
      if (!dense_) pair += f.size() - b;
      continue;
    }
    const double* left = right;
    for (size_t a = b; a < f.size(); ++a) {
      const EliminationPlan::Block& row = plan_.blocks[f[a]];
      if (dense_) {
        // Writes above the diagonal are harmless.
        AddProducts(sign, left, right, inner, row.size, col.size,
                    values + row.reduced +
                        static_cast<Index>(col.reduced) * plan_.num_reduced,
                    plan_.num_reduced);
      } else {
        double* out = values + *pair++;
        if (a > b) {
          AddProducts(sign, left, right, inner, row.size, col.size, out,
                      row.size);
        } else {
          for (int j = 0; j < col.size; ++j) {
            for (int i = j; i < col.size; ++i) {
              double product = 0.0;
              for (int k = 0; k < inner; ++k) {
                product += left[k + i * inner] * right[k + j * inner];
              }
              *out++ += sign * product;
            }
          }
        }
      }
      left += static_cast<Index>(inner) * row.size;
    }
    right += static_cast<Index>(inner) * col.size;
  }
}

int Schur::EliminateAll() {
  const Index num_shares = static_cast<Index>(row_buffers_.size());
  for (size_t first = 0; first < batches_.size(); first += workspaces_.size()) {
    // Batches that are worked on together.
    const size_t count = std::min(workspaces_.size(), batches_.size() - first);
    ForEach(static_cast<Index>(count), &eliminate_work_, [&](Index k) {
      EliminateBatch(batches_[first + k], &workspaces_[k]);
    });
    for (size_t k = 0; k < count; ++k) {
      if (workspaces_[k].failed >= 0) return workspaces_[k].failed;
    }
    // Up to the next large one, which uses all threads for itself.
    for (size_t begin = 0; begin < count;) {
      size_t end = begin + 1;
      while (end < count && !batches_[first + end - 1].is_large) ++end;
      ForEach(num_shares, &add_work_, [&](Index s) {
        const Share share{.index = static_cast<int>(s),
                          .count = static_cast<int>(num_shares)};
        for (size_t k = begin; k < end; ++k) {
          AddBatch(batches_[first + k], workspaces_[k], share,
                   &row_buffers_[s]);
        }
      });
      const Batch& last = batches_[first + end - 1];
      if (last.is_large) SubtractLargeProduct(last);
      begin = end;
    }
  }
  return -1;
}

void Schur::LoadFactor(const Batch& batch, int k, double* factor) const {
  const int which = batch_clusters_[batch.first + k];
  const Cluster& c = clusters_[which];
  const Index size = batch.size;
  double* first = factor + batch.rows[k] * size;
  std::fill_n(first, c.size * size, 0.0);
  const double* from = coupling_.data() + c.coupling;
  const int* place = batch.places.data() + batch.first_place[k];
  for (int b : plan_.clusters[which].neighbors) {
    double* to = first + *place++;
    for (int j = 0; j < plan_.blocks[b].size; ++j) {
      for (int i = 0; i < c.size; ++i) to[j + i * size] = *from++;
    }
  }
}

void Schur::EliminateBatch(const Batch& batch, Workspace* work) {
  work->failed = -1;
  for (int k = batch.first; k < batch.first + batch.count; ++k) {
    if (!Eliminate(batch_clusters_[k], work)) {
      work->failed = batch_clusters_[k];
      return;
    }
  }
  if (batch.size == 0 || batch.is_large) return;
  const Index size = batch.size;
  for (int k = 0; k < batch.count; ++k) {
    LoadFactor(batch, k, work->factor.data());
  }
  std::fill_n(work->product.data(), size * size, 0.0);
  lapack::SymmetricRankUpdate(size, batch.num_rows, work->factor.data(), size,
                              work->product.data(), size);
}

void Schur::AddBatch(const Batch& batch, const Workspace& work, Share share,
                     std::vector<double>* buffer) {
  for (int k = batch.first; k < batch.first + batch.count; ++k) {
    const int which = batch_clusters_[k];
    const Cluster& c = clusters_[which];
    const Index width = c.size + c.neighbor_size;
    const double* rows = row_values_.data() + c.row_values;
    for (int r = 0; r < c.num_folded; ++r) {
      AddToReduced(which, 1.0, rows + (c.num_rows - 1 - r) * width + c.size, 1,
                   share);
    }
    if (batch.size == 0) {
      AddToReduced(which, -1.0, coupling_.data() + c.coupling, c.size, share);
    }
    if (c.num_kept == 0) continue;
    const int m = c.num_kept;
    for (int i = 0; i < c.neighbor_size; ++i) {
      for (int r = 0; r < m; ++r) {
        (*buffer)[r + static_cast<Index>(i) * m] = rows[r * width + c.size + i];
      }
    }
    AddToReduced(which, 1.0, buffer->data(), m, share);
  }
  if (batch.size == 0 || batch.is_large) return;
  SubtractProduct(batch, work.product.data(), 0,
                  static_cast<int>(batch.neighbors.size()), share);
}

void Schur::SubtractProduct(const Batch& batch, const double* product,
                            int begin, int end, Share share) {
  const Index size = batch.size;
  const int count = static_cast<int>(batch.neighbors.size());
  double* values = reduced_hessian_values_;
  for (int b = begin; b < end; ++b) {
    if (!share.Has(batch.neighbors[b])) continue;
    const EliminationPlan::Block& col = plan_.blocks[batch.neighbors[b]];
    const Index left = batch.starts[b];
    // The pairs before are those of b columns that get shorter.
    const Index* pair = dense_ ? nullptr
                               : batch.pairs.data() +
                                     static_cast<Index>(b) * count -
                                     static_cast<Index>(b) * (b - 1) / 2;
    for (int a = b; a < count; ++a) {
      const EliminationPlan::Block& row = plan_.blocks[batch.neighbors[a]];
      const Index top = batch.starts[a];
      const Index start = dense_
                              ? row.reduced + static_cast<Index>(col.reduced) *
                                                  plan_.num_reduced
                              : *pair++;
      if (start < 0) continue;
      double* out = values + start;
      for (int j = 0; j < col.size; ++j) {
        const double* from = product + top + (left + j) * size;
        // A sparse block on the diagonal stores its lower triangle only.
        const int skip = a == b ? j : 0;
        if (dense_) {
          out =
              values + start + skip + static_cast<Index>(j) * plan_.num_reduced;
        }
        for (int i = skip; i < row.size; ++i) *out++ -= from[i];
      }
    }
  }
}

void Schur::SubtractLargeProduct(const Batch& batch) {
  const Index size = batch.size;
  const double* factor = large_.factor.data();
  ForEach(batch.count, &load_work_, [&](Index k) {
    LoadFactor(batch, static_cast<int>(k), large_.factor.data());
  });
  ForEach(static_cast<Index>(batch.panels.size()) - 1, &large_work_,
          [&](Index p) {
            const int begin = batch.panels[p], end = batch.panels[p + 1];
            const Index left = batch.starts[begin];
            const Index bottom = batch.starts[end];
            const Index cols = bottom - left;
            double* product = large_.product.data() + left * size;
            for (Index j = 0; j < cols; ++j) {
              std::fill_n(product + left + j * size, size - left, 0.0);
            }
            lapack::SymmetricRankUpdate(cols, batch.num_rows, factor + left,
                                        size, product + left, size);
            if (bottom < size) {
              lapack::MatrixProductUpdate(size - bottom, cols, batch.num_rows,
                                          factor + bottom, size, factor + left,
                                          size, product + bottom, size);
            }
            SubtractProduct(batch, large_.product.data(), begin, end, {});
          });
}

bool Schur::Eliminate(int c, Workspace* work) {
  Cluster& cluster = clusters_[c];
  const KktSystem& system = *system_;
  const int e = cluster.size;
  const int f = cluster.neighbor_size;
  double* diagonal = diagonal_.data() + cluster.diagonal;
  double* coupling = coupling_.data() + cluster.coupling;
  const int* columns = columns_.data() + cluster.columns;
  std::fill_n(diagonal, e * e, 0.0);
  std::fill_n(coupling, static_cast<Index>(e) * f, 0.0);
  cluster.num_kept = 0;
  cluster.num_folded = 0;
  if (system.hessian != nullptr) {
    const double* from = system.hessian->values().data();
    double sum = 0.0;
    for (int k = first_diagonal_run_[c]; k < first_diagonal_run_[c + 1]; ++k) {
      sum += AddRun(to_diagonal_[k], from, diagonal_.data());
    }
    for (int k = first_coupling_run_[c]; k < first_coupling_run_[c + 1]; ++k) {
      sum += AddRun(to_coupling_[k], from, coupling_.data());
    }
    if (sum != 0.0) return false;
  }
  for (int j = 0; j < e; ++j) {
    diagonal[j + j * e] += system.diagonal[cluster.first + j];
  }
  if (!system.pinned.empty()) {
    for (int j = 0; j < e; ++j) {
      if (!system.pinned[cluster.first + j]) continue;
      for (int i = 0; i < e; ++i) {
        diagonal[i + j * e] = 0.0;
        diagonal[j + i * e] = 0.0;
      }
      diagonal[j + j * e] = 1.0;
      for (int k = 0; k < f; ++k) coupling[j + k * e] = 0.0;
    }
    for (int k = 0; k < f; ++k) {
      if (!reduced_.pinned[columns[k]]) continue;
      std::fill_n(coupling + static_cast<Index>(k) * e, e, 0.0);
    }
  }

  // Loads the rows. The folded ones are used up at once.
  const int width = e + f;
  double* rows = row_values_.data() + cluster.row_values;
  double* small = small_.data() + cluster.small;
  for (int r = 0; r < cluster.num_rows; ++r) {
    const int which = cluster.first_row + r;
    const Row& row = rows_[which];
    inverse_d_[row.index] = 0.0;
    const RowKind kind = system.kinds[row.index];
    if (kind == RowKind::kInactive) continue;
    double* v = rows + static_cast<Index>(cluster.num_kept) * width;
    std::fill_n(v, width, 0.0);
    const double* from = system.jacobian->values().data();
    for (int p = row.entries; p < row_entries_end_[which]; ++p) {
      v[row_entries_[p].to] += from[row_entries_[p].from];
    }
    if (!system.pinned.empty()) {
      for (int j = 0; j < e; ++j) {
        if (system.pinned[cluster.first + j]) v[j] = 0.0;
      }
      for (int k = 0; k < f; ++k) {
        if (reduced_.pinned[columns[k]]) v[e + k] = 0.0;
      }
    }
    const double d = kind == RowKind::kExact ? system.dual_regularization
                                             : system.d[row.index];
    // How stiff the row is next to what it would be added to. On the kept
    // variables, negative curvature drowns as easily as positive. On the block
    // that does not matter: no pivot can be roundoff there, see kMinPivot.
    double weight = 0.0;
    for (int j = 0; j < e; ++j) {
      if (v[j] != 0.0) {
        weight = std::max(weight, v[j] * v[j] / diagonal[j + j * e]);
      }
    }
    for (int k = 0; k < f; ++k) {
      if (v[e + k] != 0.0) {
        weight = std::max(
            weight, v[e + k] * v[e + k] / std::abs(reduced_size_[columns[k]]));
      }
    }
    // Not true if anything is infinite or not a number.
    if (kind != RowKind::kExact && d > 0.0 && weight <= kMaxFoldRatio * d) {
      const double inverse = 1.0 / d;
      inverse_d_[row.index] = inverse;
      for (int j = 0; j < e; ++j) {
        for (int i = j; i < e; ++i) {
          diagonal[i + j * e] += inverse * v[i] * v[j];
        }
      }
      for (int k = 0; k < f; ++k) {
        if (v[e + k] == 0.0) continue;
        for (int j = 0; j < e; ++j) {
          coupling[j + k * e] += inverse * v[e + k] * v[j];
        }
      }
      // This may be the same place.
      double* folded =
          rows +
          static_cast<Index>(cluster.num_rows - 1 - cluster.num_folded) * width;
      const double root = std::sqrt(inverse);
      for (int k = 0; k < f; ++k) folded[e + k] = root * v[e + k];
      ++cluster.num_folded;
      continue;
    }
    kept_[cluster.first_row + cluster.num_kept] = row.index;
    ++cluster.num_kept;
  }
  if (!Factorize(diagonal, e)) return false;
  SolveLower(diagonal, e, coupling, f);
  const int m = cluster.num_kept;
  if (m == 0) return true;

  // G = A L^-T, C = B - G Y', and M.
  for (int r = 0; r < m; ++r) {
    double* v = rows + static_cast<Index>(r) * width;
    SolveLower(diagonal, e, v);
    double kept_size = 0.0;
    for (int k = 0; k < f; ++k) {
      if (v[e + k] != 0.0) {
        kept_size =
            std::max(kept_size,
                     v[e + k] * v[e + k] / std::abs(reduced_size_[columns[k]]));
      }
      for (int j = 0; j < e; ++j) v[e + k] -= v[j] * coupling[j + k * e];
    }
    const int i = kept_[cluster.first_row + r];
    for (int s = 0; s <= r; ++s) {
      const double* u = rows + static_cast<Index>(s) * width;
      double value = 0.0;
      for (int j = 0; j < e; ++j) value += v[j] * u[j];
      if (r == s) {
        value += system.kinds[i] == RowKind::kExact ? system.dual_regularization
                                                    : system.d[i];
        kept_size_[cluster.first_row + r] = kept_size;
      }
      small[r + s * m] = value;
    }
  }
  if (!Factorize(small, m)) return false;
  for (int r = 0; r < m; ++r) {
    // The block hardly affects what is left of this row, so it cannot give its
    // multiplier.
    const double pivot = small[r + r * m] * small[r + r * m];
    if (!(kept_size_[cluster.first_row + r] <= kMaxGrowth * pivot)) {
      return false;
    }
  }
  // L_M^-1 C, stored column by column.
  for (int k = 0; k < f; ++k) {
    double* column = work->rows.data();
    for (int r = 0; r < m; ++r) {
      column[r] = rows[static_cast<Index>(r) * width + e + k];
    }
    SolveLower(small, m, column);
    // Nor may what the rows together do to the kept variables drown those: one
    // may tie the block to a camera, and the next one fix the block.
    const double limit = kMaxGrowth * std::abs(reduced_size_[columns[k]]);
    for (int r = 0; r < m; ++r) {
      if (!(column[r] * column[r] <= limit)) return false;
    }
    for (int r = 0; r < m; ++r) {
      rows[static_cast<Index>(r) * width + e + k] = column[r];
    }
  }
  return true;
}

void Schur::SolveOne(VectorRef rhs) {
  const KktSystem& system = *system_;
  const Index n = system.num_steps();
  auto x = rhs.head(n);
  auto y = rhs.tail(system.num_rows());
  auto b = reduced_rhs_.col(0);
  for (const EliminationPlan::Block& block : plan_.blocks) {
    if (block.reduced < 0) continue;
    b.segment(block.reduced, block.size) = x.segment(block.start, block.size);
  }
  for (Index i = 0; i < y.size(); ++i) {
    if (plan_.reduced_row[i] >= 0) {
      b[plan_.num_reduced + plan_.reduced_row[i]] = y[i];
    }
  }

  const Index num_clusters = static_cast<Index>(clusters_.size());
  if (partial_rhs_.empty()) {
    for (const Cluster& c : clusters_) {
      SolveForward(c, x.data(), y.data(), b.data());
    }
  } else {
    const Index ranges = static_cast<Index>(partial_rhs_.size());
    ForEach(ranges, &forward_work_, [&](Index r) {
      Eigen::VectorXd& part = partial_rhs_[r];
      part.setZero();
      const Index end = (r + 1) * num_clusters / ranges;
      for (Index c = r * num_clusters / ranges; c < end; ++c) {
        SolveForward(clusters_[c], x.data(), y.data(), part.data());
      }
    });
    for (const Eigen::VectorXd& part : partial_rhs_) {
      b.head(plan_.num_reduced) += part;
    }
  }
  if (!reduced_.pinned.empty()) {
    for (int k = 0; k < plan_.num_reduced; ++k) {
      if (reduced_.pinned[k]) b[k] = 0.0;
    }
  }

  active_->Solve(reduced_rhs_, reduced_solution_);
  const auto z = reduced_solution_.col(0);
  for (const EliminationPlan::Block& block : plan_.blocks) {
    if (block.reduced < 0) continue;
    x.segment(block.start, block.size) = z.segment(block.reduced, block.size);
  }
  for (Index i = 0; i < y.size(); ++i) {
    if (plan_.reduced_row[i] >= 0) {
      y[i] = z[plan_.num_reduced + plan_.reduced_row[i]];
    }
  }
  ForEach(num_clusters, &backward_work_, [&](Index c) {
    SolveBackward(clusters_[c], z.data(), x.data(), y.data());
  });
}

void Schur::SolveForward(const Cluster& c, double* x, double* y, double* b) {
  const KktSystem& system = *system_;
  const int* columns = columns_.data() + c.columns;
  double* t = x + c.first;
  for (int r = c.first_row; r < c.first_row + c.num_rows; ++r) {
    const double weight = inverse_d_[rows_[r].index] * y[rows_[r].index];
    if (weight == 0.0) continue;
    ForEachEntry(r, [&](int k, double value) {
      (k < c.size ? t[k] : b[columns[k - c.size]]) += weight * value;
    });
  }
  if (!system.pinned.empty()) {
    for (int j = 0; j < c.size; ++j) {
      if (system.pinned[c.first + j]) t[j] = 0.0;
    }
  }
  SolveLower(diagonal_.data() + c.diagonal, c.size, t);
  const double* coupling = coupling_.data() + c.coupling;
  for (int k = 0; k < c.neighbor_size; ++k) {
    double product = 0.0;
    for (int j = 0; j < c.size; ++j) product += coupling[j + k * c.size] * t[j];
    b[columns[k]] -= product;
  }
  if (c.num_kept == 0) return;
  // u = b_r - G t, then b_f + C' M^-1 u.
  const int width = c.size + c.neighbor_size;
  const double* rows = row_values_.data() + c.row_values;
  double* u = kept_rhs_.data() + c.first_row;
  for (int r = 0; r < c.num_kept; ++r) {
    const double* v = rows + static_cast<Index>(r) * width;
    u[r] = y[kept_[c.first_row + r]];
    for (int j = 0; j < c.size; ++j) u[r] -= v[j] * t[j];
  }
  SolveLower(small_.data() + c.small, c.num_kept, u);
  for (int r = 0; r < c.num_kept; ++r) {
    const double* v = rows + static_cast<Index>(r) * width + c.size;
    for (int k = 0; k < c.neighbor_size; ++k) b[columns[k]] += v[k] * u[r];
  }
}

void Schur::SolveBackward(const Cluster& c, const double* z, double* x,
                          double* y) {
  const int* columns = columns_.data() + c.columns;
  double* t = x + c.first;
  const double* coupling = coupling_.data() + c.coupling;
  for (int k = 0; k < c.neighbor_size; ++k) {
    const double value = z[columns[k]];
    for (int j = 0; j < c.size; ++j) t[j] -= coupling[j + k * c.size] * value;
  }
  if (c.num_kept > 0) {
    // y = M^-1 (C df - u), then L' dp = t - Y' df - G' y.
    const int width = c.size + c.neighbor_size;
    const double* rows = row_values_.data() + c.row_values;
    double* u = kept_rhs_.data() + c.first_row;
    for (int r = 0; r < c.num_kept; ++r) {
      const double* v = rows + static_cast<Index>(r) * width + c.size;
      u[r] = -u[r];
      for (int k = 0; k < c.neighbor_size; ++k) u[r] += v[k] * z[columns[k]];
    }
    SolveUpper(small_.data() + c.small, c.num_kept, u);
    for (int r = 0; r < c.num_kept; ++r) {
      const double* v = rows + static_cast<Index>(r) * width;
      y[kept_[c.first_row + r]] = u[r];
      for (int j = 0; j < c.size; ++j) t[j] -= v[j] * u[r];
    }
  }
  SolveUpper(diagonal_.data() + c.diagonal, c.size, t);
  for (int r = c.first_row; r < c.first_row + c.num_rows; ++r) {
    const int i = rows_[r].index;
    if (inverse_d_[i] == 0.0) continue;
    double value = -y[i];
    ForEachEntry(r, [&](int k, double entry) {
      value += entry * (k < c.size ? t[k] : z[columns[k - c.size]]);
    });
    y[i] = inverse_d_[i] * value;
  }
}

}  // namespace

std::unique_ptr<KktSolver> MakeSchur(ThreadPool* pool) {
  return std::make_unique<Schur>(pool);
}

}  // namespace slop
