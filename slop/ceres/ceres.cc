#include "slop/ceres/ceres.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "slop/problem/bounds.h"

namespace slop {
namespace {

using RowMajor =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <typename T>
std::shared_ptr<const T> Hold(const T* object, ceres::Ownership ownership) {
  if (ownership == ceres::TAKE_OWNERSHIP) {
    return std::shared_ptr<const T>(object);
  }
  return std::shared_ptr<const T>(std::shared_ptr<const T>(), object);
}

// Memory that lasts between calls, one per thread and use.
struct Scratch {
  std::vector<double> values;
  double* Get(Index size) {
    if (static_cast<Index>(values.size()) < size) values.resize(size);
    return values.data();
  }
};

class CeresTerm final : public BlockTerm {
 public:
  explicit CeresTerm(std::shared_ptr<const ceres::CostFunction> function)
      : function_(std::move(function)),
        sizes_(function_->parameter_block_sizes().begin(),
               function_->parameter_block_sizes().end()) {
    for (Index size : sizes_) num_points_ += size;
  }

  Index size() const override { return function_->num_residuals(); }
  bool uses_coordinates() const override { return true; }
  bool Accepts(Index num_blocks) const override {
    return num_blocks == static_cast<Index>(sizes_.size());
  }
  bool AcceptsSizes(absl::Span<const Index> point_sizes) const override {
    return std::equal(point_sizes.begin(), point_sizes.end(), sizes_.begin(),
                      sizes_.end());
  }

  void Evaluate(absl::Span<const ConstVectorRef> blocks, VectorRef values,
                MatrixRef* jacobian) const override {
    absl::InlinedVector<const double*, 8> parameters;
    for (const ConstVectorRef& block : blocks) {
      parameters.push_back(block.data());
    }
    if (jacobian == nullptr) {
      if (!function_->Evaluate(parameters.data(), values.data(), nullptr)) {
        values.setConstant(std::numeric_limits<double>::quiet_NaN());
      }
      return;
    }
    thread_local Scratch scratch;
    // One row-major matrix per block, one after the other.
    double* data = scratch.Get(size() * num_points_);
    absl::InlinedVector<double*, 8> jacobians;
    Index next = 0;
    for (Index block_size : sizes_) {
      jacobians.push_back(data + next * size());
      next += block_size;
    }
    const bool ok =
        function_->Evaluate(parameters.data(), values.data(), jacobians.data());
    auto out = jacobian->dense();
    if (!ok) {
      values.setConstant(std::numeric_limits<double>::quiet_NaN());
      out.setConstant(std::numeric_limits<double>::quiet_NaN());
      return;
    }
    next = 0;
    for (size_t b = 0; b < sizes_.size(); ++b) {
      for (Index i = 0; i < size(); ++i) {
        const double* row = jacobians[b] + i * sizes_[b];
        for (Index j = 0; j < sizes_[b]; ++j) out(i, next + j) = row[j];
      }
      next += sizes_[b];
    }
  }

 private:
  std::shared_ptr<const ceres::CostFunction> function_;
  std::vector<Index> sizes_;
  Index num_points_ = 0;
};

class CeresManifold final : public Manifold {
 public:
  explicit CeresManifold(std::shared_ptr<const ceres::Manifold> manifold)
      : manifold_(std::move(manifold)),
        point_size_(manifold_->AmbientSize()),
        tangent_size_(manifold_->TangentSize()) {
    FindFlatCoordinates();
  }

  Index point_size() const override { return point_size_; }
  Index tangent_size() const override { return tangent_size_; }

  void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                 VectorRef result) const override {
    // Ceres does not promise that the output may be the input.
    thread_local Scratch scratch;
    double* out = scratch.Get(point_size_);
    if (tangent_size_ == 0) {
      result = x;
      return;
    }
    const bool ok = manifold_->Plus(x.data(), dx.data(), out);
    for (Index i = 0; i < point_size_; ++i) {
      result[i] = ok ? out[i] : std::numeric_limits<double>::quiet_NaN();
    }
  }

  void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                  VectorRef dx) const override {
    if (tangent_size_ == 0) return;
    if (!manifold_->Minus(to.data(), from.data(), dx.data())) {
      dx.setConstant(std::numeric_limits<double>::quiet_NaN());
    }
  }

  // Central differences, since Ceres only has these Jacobians at from == to.
  void DifferenceJacobians(const ConstVectorRef& from, const ConstVectorRef& to,
                           MatrixRef d_from, MatrixRef d_to) const override {
    constexpr double kStep = 6e-6;
    Eigen::VectorXd dx = Eigen::VectorXd::Zero(tangent_size_);
    Eigen::VectorXd plus = dx, minus = dx, moved(point_size_);
    for (Index j = 0; j < tangent_size_; ++j) {
      for (const bool moves_from : {true, false}) {
        const auto difference = [&](double step, Eigen::VectorXd& result) {
          dx[j] = step;
          Integrate(moves_from ? from : to, dx, moved);
          Difference(moves_from ? ConstVectorRef(moved) : from,
                     moves_from ? to : ConstVectorRef(moved), result);
          dx[j] = 0.0;
        };
        difference(kStep, plus);
        difference(-kStep, minus);
        (moves_from ? d_from : d_to).dense().col(j) =
            (plus - minus) / (2.0 * kStep);
      }
    }
  }

  void IntegrateJacobian(const ConstVectorRef& x,
                         MatrixRef jacobian) const override {
    if (tangent_size_ == 0) return;
    Convert(&ceres::Manifold::PlusJacobian, x, jacobian);
  }
  void DifferenceJacobian(const ConstVectorRef& x,
                          MatrixRef jacobian) const override {
    if (tangent_size_ == 0) return;
    Convert(&ceres::Manifold::MinusJacobian, x, jacobian);
  }

  std::optional<Index> FlatCoordinate(Index i) const override {
    return flat_[i];
  }
  bool is_euclidean() const override { return euclidean_; }
  // Whether no step moves coordinate i, as in ceres::SubsetManifold.
  bool IsConstant(Index i) const { return constant_[i] != 0; }

 private:
  void Convert(bool (ceres::Manifold::*method)(const double*, double*) const,
               const ConstVectorRef& x, MatrixRef jacobian) const {
    thread_local Scratch scratch;
    double* data = scratch.Get(point_size_ * tangent_size_);
    auto out = jacobian.dense();
    if ((manifold_.get()->*method)(x.data(), data)) {
      out = Eigen::Map<const RowMajor>(data, out.rows(), out.cols());
    } else {
      out.setConstant(std::numeric_limits<double>::quiet_NaN());
    }
  }

  // Finds the coordinates that one step coordinate moves by exactly its value,
  // and those that nothing moves. Ceres does not tell, so this tries steps. At
  // arbitrary points, no curved coordinate looks flat by accident. Large points
  // and steps reveal angles that are wrapped.
  void FindFlatCoordinates() {
    flat_.assign(point_size_, std::nullopt);
    constant_.assign(point_size_, 1);
    std::vector<unsigned char> possible(point_size_, 1);
    std::vector<Index> step_of(point_size_, -1);
    for (int trial = 0; trial < 4; ++trial) {
      const double scale = trial < 2 ? 1.0 : 10.0 * trial;
      const double tolerance = 1e-14 * scale;
      Eigen::VectorXd x(point_size_), moved(point_size_);
      for (Index i = 0; i < point_size_; ++i) {
        x[i] =
            scale * std::sin(1.0 + 2.3 * static_cast<double>(i) + 5.1 * trial);
      }
      Eigen::VectorXd dx = Eigen::VectorXd::Zero(tangent_size_);
      Eigen::VectorXd all(tangent_size_);
      std::vector<Index> moves(point_size_, -1);
      for (Index j = 0; j < tangent_size_; ++j) {
        all[j] = scale * std::cos(0.4 + 1.7 * static_cast<double>(j) + trial);
        dx[j] = scale * (0.3 + 0.2 * trial);
        Integrate(x, dx, moved);
        Index count = 0;
        Index last = 0;
        for (Index i = 0; i < point_size_; ++i) {
          if (moved[i] == x[i]) continue;
          constant_[i] = 0;
          ++count;
          last = i;
        }
        const bool flat =
            count == 1 && std::abs(moved[last] - x[last] - dx[j]) < tolerance;
        for (Index i = 0; i < point_size_; ++i) {
          if (moved[i] == x[i]) continue;
          if (flat && moves[i] < 0) {
            moves[i] = j;
          } else {
            possible[i] = 0;
          }
        }
        dx[j] = 0.0;
      }
      // Coordinates that look flat under single steps may not be: for a planar
      // pose moved in its own frame, a rotation turns the translation.
      Integrate(x, all, moved);
      for (Index i = 0; i < point_size_; ++i) {
        if (!(moved[i] == x[i])) constant_[i] = 0;
        if (moves[i] >= 0 &&
            !(std::abs(moved[i] - x[i] - all[moves[i]]) < tolerance)) {
          possible[i] = 0;
        }
        if (trial > 0 && moves[i] != step_of[i]) possible[i] = 0;
        step_of[i] = moves[i];
      }
    }
    euclidean_ = point_size_ == tangent_size_;
    for (Index i = 0; i < point_size_; ++i) {
      if (possible[i] && step_of[i] >= 0) flat_[i] = step_of[i];
      euclidean_ = euclidean_ && flat_[i] == i;
    }
  }

  std::shared_ptr<const ceres::Manifold> manifold_;
  Index point_size_;
  Index tangent_size_;
  std::vector<std::optional<Index>> flat_;
  std::vector<unsigned char> constant_;
  bool euclidean_ = false;
};

class CeresLoss final : public LossFunction {
 public:
  explicit CeresLoss(std::shared_ptr<const ceres::LossFunction> loss)
      : loss_(std::move(loss)) {}
  LossValue Evaluate(double squared_norm) const override {
    double rho[3];
    loss_->Evaluate(squared_norm, rho);
    return {.value = rho[0], .first = rho[1], .second = rho[2]};
  }

 private:
  std::shared_ptr<const ceres::LossFunction> loss_;
};

// Puts points first, those that the same cameras see next to each other, and
// residual blocks in the order of their points. Whatever belongs to a point is
// then in one place, and a solve reads its memory from front to back. Changes
// nothing unless most variables are in blocks that no residual block links,
// as in a bundle adjustment.
void OrderForElimination(const ceres::Problem& problem,
                         const std::vector<ceres::ResidualBlockId>& residuals,
                         std::vector<double*>* parameters,
                         std::vector<int>* order) {
  const int num_blocks = static_cast<int>(parameters->size());
  absl::flat_hash_map<const double*, int> index;
  for (int b = 0; b < num_blocks; ++b) index[(*parameters)[b]] = b;
  // Blocks that can move, for each residual block, and the reverse.
  std::vector<std::vector<int>> blocks_of(residuals.size());
  std::vector<std::vector<int>> residuals_of(num_blocks);
  std::vector<double*> used;
  for (size_t r = 0; r < residuals.size(); ++r) {
    problem.GetParameterBlocksForResidualBlock(residuals[r], &used);
    for (const double* values : used) {
      if (problem.IsParameterBlockConstant(values)) continue;
      blocks_of[r].push_back(index.at(values));
      residuals_of[index.at(values)].push_back(static_cast<int>(r));
    }
  }
  std::vector<int> by_degree(num_blocks);
  std::iota(by_degree.begin(), by_degree.end(), 0);
  std::ranges::stable_sort(by_degree, {},
                           [&](int b) { return residuals_of[b].size(); });
  std::vector<int> point_of(residuals.size(), -1);
  std::vector<int> points;
  double all = 0.0, eliminated = 0.0;
  for (int b : by_degree) {
    const double size =
        problem.IsParameterBlockConstant((*parameters)[b])
            ? 0.0
            : problem.ParameterBlockTangentSize((*parameters)[b]);
    all += size;
    if (residuals_of[b].empty() ||
        std::ranges::any_of(residuals_of[b],
                            [&](int r) { return point_of[r] >= 0; })) {
      continue;
    }
    for (int r : residuals_of[b]) point_of[r] = b;
    points.push_back(b);
    eliminated += size;
  }
  constexpr double kMinShare = 0.6;
  if (!(eliminated > kMinShare * all)) return;

  std::vector<std::vector<int>> seen_by(num_blocks);
  for (int p : points) {
    for (int r : residuals_of[p]) {
      for (int b : blocks_of[r]) {
        if (b != p) seen_by[p].push_back(b);
      }
    }
    std::ranges::sort(seen_by[p]);
  }
  std::ranges::sort(points);
  std::ranges::stable_sort(
      points, {}, [&](int p) -> const std::vector<int>& { return seen_by[p]; });
  std::vector<int> place(num_blocks, num_blocks);  // Others stay behind.
  for (size_t k = 0; k < points.size(); ++k) {
    place[points[k]] = static_cast<int>(k);
  }
  std::ranges::stable_sort(*order, {}, [&](int r) {
    return point_of[r] < 0 ? num_blocks : place[point_of[r]];
  });
  std::ranges::stable_sort(*parameters, {}, [&](const double* values) {
    return place[index.at(values)];
  });
}

}  // namespace

std::shared_ptr<const BlockTerm> FromCeres(
    std::shared_ptr<const ceres::CostFunction> function) {
  if (function == nullptr) return nullptr;  // NlpBuilder reports it.
  return std::make_shared<CeresTerm>(std::move(function));
}
std::shared_ptr<const BlockTerm> FromCeres(const ceres::CostFunction* function,
                                           ceres::Ownership ownership) {
  if (function == nullptr) return nullptr;
  return FromCeres(Hold(function, ownership));
}

std::shared_ptr<const Manifold> FromCeres(
    std::shared_ptr<const ceres::Manifold> manifold) {
  if (manifold == nullptr) return nullptr;
  auto result = std::make_shared<CeresManifold>(std::move(manifold));
  if (result->is_euclidean()) return Euclidean(result->point_size());
  return result;
}
std::shared_ptr<const Manifold> FromCeres(const ceres::Manifold* manifold,
                                          ceres::Ownership ownership) {
  if (manifold == nullptr) return nullptr;
  return FromCeres(Hold(manifold, ownership));
}

Loss FromCeres(std::shared_ptr<const ceres::LossFunction> loss) {
  if (loss == nullptr) return LeastSquares{};
  return CustomLoss{.function = std::make_shared<CeresLoss>(std::move(loss))};
}
Loss FromCeres(const ceres::LossFunction* loss, ceres::Ownership ownership) {
  if (loss == nullptr) return LeastSquares{};
  return FromCeres(Hold(loss, ownership));
}

absl::StatusOr<CeresImport> CeresImport::Add(const ceres::Problem& problem,
                                             NlpBuilder* builder) {
  if (problem.options().evaluation_callback != nullptr) {
    return absl::InvalidArgumentError(
        "The problem has an evaluation_callback, which nothing would call. "
        "Compute what it prepares inside the cost functions");
  }
  if (builder->num_variables() > 0) {
    return absl::InvalidArgumentError(
        "The builder already has variables. Add a ceres::Problem first");
  }
  CeresImport import;
  constexpr double kUnbounded = std::numeric_limits<double>::max();
  // Problems with many blocks usually share a few manifolds and losses.
  absl::flat_hash_map<const ceres::Manifold*, std::shared_ptr<const Manifold>>
      manifolds;
  absl::flat_hash_map<const ceres::LossFunction*, Loss> losses;

  std::vector<ceres::ResidualBlockId> residuals;
  problem.GetResidualBlocks(&residuals);
  std::vector<int> order(residuals.size());  // Of the residual blocks.
  std::iota(order.begin(), order.end(), 0);
  std::vector<double*> used;

  // Ceres lists parameter blocks by address, which changes from run to run. The
  // order of the variables changes roundoff, so take the order in which the
  // residuals mention them. Blocks without residuals follow by size and value.
  std::vector<double*> parameters;
  absl::flat_hash_set<const double*> seen;
  const auto add_new = [&](const std::vector<double*>& blocks) {
    for (double* values : blocks) {
      if (seen.insert(values).second) parameters.push_back(values);
    }
  };
  for (ceres::ResidualBlockId residual : residuals) {
    problem.GetParameterBlocksForResidualBlock(residual, &used);
    add_new(used);
  }
  problem.GetParameterBlocks(&used);
  std::stable_sort(used.begin(), used.end(), [&](double* a, double* b) {
    const int size_a = problem.ParameterBlockSize(a);
    const int size_b = problem.ParameterBlockSize(b);
    return size_a != size_b
               ? size_a < size_b
               : std::lexicographical_compare(a, a + size_a, b, b + size_b);
  });
  add_new(used);
  OrderForElimination(problem, residuals, &parameters, &order);
  for (double* values : parameters) {
    const Index size = problem.ParameterBlockSize(values);
    const bool constant = problem.IsParameterBlockConstant(values);
    std::shared_ptr<const Manifold> manifold;
    if (constant) {
      manifold = Constant(size);
    } else if (const ceres::Manifold* m = problem.GetManifold(values);
               m != nullptr) {
      std::shared_ptr<const Manifold>& known = manifolds[m];
      if (known == nullptr) known = FromCeres(m, ceres::DO_NOT_TAKE_OWNERSHIP);
      manifold = known;
    } else {
      manifold = Euclidean(size);
    }
    Eigen::VectorXd lower = Eigen::VectorXd::Constant(size, -kInfinity);
    Eigen::VectorXd upper = -lower;
    bool bounded = false;
    const auto* from_ceres = dynamic_cast<const CeresManifold*>(manifold.get());
    for (int i = 0; i < size; ++i) {
      const double low = problem.GetParameterLowerBound(values, i);
      const double high = problem.GetParameterUpperBound(values, i);
      if (!(low > -kUnbounded) && !(high < kUnbounded)) continue;
      // No step moves such an entry, so its bounds either hold or never will.
      if (constant || (from_ceres != nullptr && from_ceres->IsConstant(i))) {
        if (values[i] >= low && values[i] <= high) continue;
        return absl::InvalidArgumentError(absl::StrCat(
            "Parameter block ", import.blocks_.size(), " holds entry ", i,
            " constant at ", values[i], ", outside its bounds"));
      }
      if (low > -kUnbounded) lower[i] = low;
      if (high < kUnbounded) upper[i] = high;
      bounded = true;
      if (!manifold->FlatCoordinate(i).has_value()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Parameter block ", import.blocks_.size(), " has a bound on entry ",
            i, ", which its manifold does not move on its own"));
      }
    }
    import.ids_[values] =
        bounded
            ? builder->AddVariables(manifold, {.lower = lower, .upper = upper})
            : builder->AddVariables(manifold);
    import.blocks_.push_back({values, size, constant});
    import.num_points_ += size;
  }

  for (int r : order) {
    problem.GetParameterBlocksForResidualBlock(residuals[r], &used);
    std::vector<BlockId> ids;
    for (const double* values : used) ids.push_back(import.ids_.at(values));
    const ceres::LossFunction* loss =
        problem.GetLossFunctionForResidualBlock(residuals[r]);
    const auto [entry, added] = losses.try_emplace(loss);
    if (added) entry->second = FromCeres(loss, ceres::DO_NOT_TAKE_OWNERSHIP);
    builder->AddResidual(
        absl::StrCat("residual ", r),
        FromCeres(problem.GetCostFunctionForResidualBlock(residuals[r]),
                  ceres::DO_NOT_TAKE_OWNERSHIP),
        entry->second, std::move(ids));
  }
  return import;
}

Eigen::VectorXd CeresImport::Load() const {
  Eigen::VectorXd x(num_points_);
  Index next = 0;
  for (const Block& block : blocks_) {
    std::copy_n(block.values, block.size, x.data() + next);
    next += block.size;
  }
  return x;
}

void CeresImport::Store(const ConstVectorRef& x) const {
  Index next = 0;
  for (const Block& block : blocks_) {
    if (!block.constant) {
      std::copy_n(x.data() + next, block.size, block.values);
    }
    next += block.size;
  }
}

}  // namespace slop
