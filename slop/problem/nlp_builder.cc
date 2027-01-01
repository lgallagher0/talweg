#include "slop/problem/nlp_builder.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "slop/core/thread_pool.h"
#include "slop/problem/coordinates.h"

namespace slop {
namespace {

constexpr DerivativeSource kAnalytic = DerivativeSource::kAnalytic;
constexpr DerivativeSource kDifference = DerivativeSource::kFiniteDifference;

// Functions of the whole of x. Dense.
class FunctionNlp final : public Nlp {
 public:
  struct Group {
    Index size;
    NlpBuilder::VectorFunction function;
    NlpBuilder::JacobianFunction jacobian;  // Null for finite differences.
  };
  struct Functions {
    NlpBuilder::ScalarFunction objective;
    NlpBuilder::VectorFunction gradient;
    std::vector<Group> residuals;
    std::vector<Group> constraints;
    NlpBuilder::HessianFunction hessian;
  };

  FunctionNlp(NlpStructure structure, Functions functions, absl::Status status)
      : structure_(std::move(structure)),
        functions_(std::move(functions)),
        status_(std::move(status)) {}

  const NlpStructure& structure() const override { return structure_; }
  absl::Status Validate() const override { return status_; }
  std::unique_ptr<Nlp> Clone() const override {
    return std::make_unique<FunctionNlp>(*this);
  }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    if (functions_.objective == nullptr) return 0.0;
    if (gradient != nullptr && functions_.gradient != nullptr) {
      functions_.gradient(x, *gradient);
    }
    return functions_.objective(x);
  }
  void Residuals(const ConstVectorRef& x, VectorRef values,
                 MatrixRef* jacobian) override {
    Evaluate(functions_.residuals, x, values, jacobian);
  }
  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    Evaluate(functions_.constraints, x, values, jacobian);
  }
  void LagrangianHessian(const ConstVectorRef& x, double objective_scale,
                         const ConstVectorRef& multipliers,
                         MatrixRef hessian) override {
    functions_.hessian(x, objective_scale, multipliers, hessian);
  }

 private:
  static void Evaluate(const std::vector<Group>& groups,
                       const ConstVectorRef& x, VectorRef values,
                       MatrixRef* jacobian) {
    Index row = 0;
    for (const Group& group : groups) {
      group.function(x, values.segment(row, group.size));
      if (jacobian != nullptr && group.jacobian != nullptr) {
        group.jacobian(x,
                       jacobian->Block(row, 0, group.size, jacobian->cols()));
      }
      row += group.size;
    }
  }

  NlpStructure structure_;
  Functions functions_;
  absl::Status status_;
};

struct Block {
  std::shared_ptr<const Manifold> manifold;
  Bounds bounds;
  Index point = 0;
  Index step = 0;
};

// A term and its place in the problem.
struct PlacedTerm {
  std::shared_ptr<const BlockTerm> term;
  std::vector<Index> blocks;
  Index num_steps = 0;
  Index row = 0;  // First of its values. Not for objectives.
  // Where its dense Jacobian starts in the values of the sparse one.
  Index jacobian = 0;
  // The same for the lower triangle of its Hessian, column by column.
  Index hessian = 0;
  CoordinateMap map;
};

// Terms on blocks of variables. Sparse.
class BlockNlp final : public Nlp {
 public:
  using Terms = std::vector<PlacedTerm>;

  BlockNlp(NlpStructure structure, std::vector<Block> blocks, Terms objectives,
           Terms residuals, Terms constraints, absl::Status status)
      : structure_(std::move(structure)),
        blocks_(std::move(blocks)),
        objectives_(std::move(objectives)),
        residuals_(std::move(residuals)),
        constraints_(std::move(constraints)),
        status_(std::move(status)) {
    Index max_rows = 1;
    Index max_steps = 0;
    Index gradient_size = 0;
    for (const Terms* terms : {&objectives_, &residuals_, &constraints_}) {
      for (const PlacedTerm& term : *terms) {
        if (term.term != nullptr) {
          max_rows = std::max(max_rows, term.term->size());
        }
        max_steps = std::max(max_steps, term.num_steps);
      }
    }
    for (const PlacedTerm& term : objectives_) gradient_size += term.num_steps;
    gradients_ = Eigen::VectorXd::Zero(gradient_size);
    values_ = Eigen::VectorXd::Zero(max_rows);
    hessian_ = Eigen::MatrixXd::Zero(max_steps, max_steps);
  }

  const NlpStructure& structure() const override { return structure_; }
  absl::Status Validate() const override { return status_; }
  std::unique_ptr<Nlp> Clone() const override {
    auto clone = std::make_unique<BlockNlp>(*this);
    clone->pool_ = nullptr;
    return clone;
  }
  void UseThreads(ThreadPool* pool) override {
    pool_ = pool;
    // Until they are measured. Enough for a small term, so that loops over many
    // of them run in parallel from the start.
    constexpr double kSeconds[2] = {5e-8, 2e-7};
    for (int k : {0, 1}) {
      const double residuals = kSeconds[k] * residuals_.size();
      const double constraints = kSeconds[k] * constraints_.size();
      residual_work_[k] = {.seconds = residuals, .before = residuals};
      constraint_work_[k] = {.seconds = constraints, .before = constraints};
    }
  }

  double Objective(const ConstVectorRef& x, VectorRef* gradient) override {
    if (gradient != nullptr) gradient->setZero();
    double sum = 0.0;
    for (PlacedTerm& term : objectives_) {
      double value = 0.0;
      Eigen::Map<Eigen::VectorXd> values(&value, 1);
      if (gradient == nullptr) {
        Evaluate(term, x, values, nullptr);
      } else {
        double* data = gradients_.data() + term.jacobian;
        MatrixRef row(data, 1, term.num_steps, 1);
        Evaluate(term, x, values, &row);
        for (Index b : term.blocks) {
          const Index n = blocks_[b].manifold->tangent_size();
          gradient->segment(blocks_[b].step, n) +=
              Eigen::Map<const Eigen::VectorXd>(data, n);
          data += n;
        }
      }
      sum += value;
    }
    return sum;
  }
  void Residuals(const ConstVectorRef& x, VectorRef values,
                 MatrixRef* jacobian) override {
    EvaluateAll(residuals_, x, values, jacobian,
                &residual_work_[jacobian != nullptr]);
  }
  void Constraints(const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian) override {
    EvaluateAll(constraints_, x, values, jacobian,
                &constraint_work_[jacobian != nullptr]);
  }

  void LagrangianHessian(const ConstVectorRef& x, double objective_scale,
                         const ConstVectorRef& multipliers,
                         MatrixRef hessian) override {
    const absl::Span<double> values = hessian.values();
    std::fill(values.begin(), values.end(), 0.0);
    const Eigen::Matrix<double, 1, 1> scale(objective_scale);
    for (PlacedTerm& term : objectives_) AddHessian(term, x, scale, values);
    Index row = 0;
    for (PlacedTerm& term : constraints_) {
      AddHessian(term, x, multipliers.segment(row, term.term->size()), values);
      row += term.term->size();
    }
  }

  void ResidualHessian(const ConstVectorRef& x, const ConstVectorRef& weights,
                       MatrixRef hessian) override {
    const absl::Span<double> values = hessian.values();
    std::fill(values.begin(), values.end(), 0.0);
    Index row = 0;
    for (PlacedTerm& term : residuals_) {
      AddHessian(term, x, weights.segment(row, term.term->size()), values);
      row += term.term->size();
    }
  }

 private:
  using BlockValues = absl::InlinedVector<ConstVectorRef, 8>;

  BlockValues Blocks(const PlacedTerm& term, const ConstVectorRef& x) const {
    BlockValues values;
    for (Index b : term.blocks) {
      values.emplace_back(
          x.segment(blocks_[b].point, blocks_[b].manifold->point_size()));
    }
    return values;
  }

  // Loads the point into the term's map and returns the blocks.
  static void UpdateMap(PlacedTerm& term, const BlockValues& blocks) {
    for (size_t b = 0; b < blocks.size(); ++b) {
      term.map.SetPoint(static_cast<Index>(b), blocks[b]);
    }
  }

  void Evaluate(PlacedTerm& placed, const ConstVectorRef& x, VectorRef values,
                MatrixRef* jacobian) {
    const BlockTerm& term = *placed.term;
    const BlockValues blocks = Blocks(placed, x);
    if (jacobian == nullptr || !term.has_jacobian()) {
      term.Evaluate(blocks, values, nullptr);
    } else if (placed.map.needed()) {
      UpdateMap(placed, blocks);
      MatrixRef by_coordinate = placed.map.Jacobian(term.size());
      term.Evaluate(blocks, values, &by_coordinate);
      placed.map.ConvertJacobian(term.size(), *jacobian);
    } else {
      term.Evaluate(blocks, values, jacobian);
    }
  }

  // Each term writes its own values and its own map.
  void EvaluateAll(Terms& terms, const ConstVectorRef& x, VectorRef values,
                   MatrixRef* jacobian, LoopWork* work) {
    double* entries = jacobian == nullptr ? nullptr : jacobian->values().data();
    const auto evaluate = [&](Index k) {
      PlacedTerm& term = terms[k];
      const Index size = term.term->size();
      if (entries == nullptr) {
        Evaluate(term, x, values.segment(term.row, size), nullptr);
      } else {
        // The pattern lists each term as a dense block.
        MatrixRef block(entries + term.jacobian, size, term.num_steps, size);
        Evaluate(term, x, values.segment(term.row, size), &block);
      }
    };
    const Index count = static_cast<Index>(terms.size());
    if (pool_ != nullptr) {
      pool_->For(count, work, evaluate);
    } else {
      for (Index k = 0; k < count; ++k) evaluate(k);
    }
  }

  void AddHessian(PlacedTerm& placed, const ConstVectorRef& x,
                  const ConstVectorRef& weights, absl::Span<double> values) {
    const BlockTerm& term = *placed.term;
    if (!term.has_hessian() || (weights.array() == 0.0).all()) return;
    const Index n = placed.num_steps;
    const BlockValues blocks = Blocks(placed, x);
    const MatrixRef local = MatrixRef(hessian_).Block(0, 0, n, n);
    local.dense().setZero();
    if (placed.map.needed()) {
      UpdateMap(placed, blocks);
      MatrixRef jacobian = placed.map.Jacobian(term.size());
      term.Evaluate(blocks, values_.head(term.size()), &jacobian);
      term.AddHessian(blocks, weights, placed.map.Hessian());
      placed.map.AddHessian(weights, local);
    } else {
      term.AddHessian(blocks, weights, local);
    }
    double* out = values.data() + placed.hessian;
    for (Index j = 0; j < n; ++j) {
      for (Index i = j; i < n; ++i) *out++ += hessian_(i, j);
    }
  }

  NlpStructure structure_;
  std::vector<Block> blocks_;
  Terms objectives_;
  Terms residuals_;
  Terms constraints_;
  absl::Status status_;

  Eigen::VectorXd gradients_;  // Of each objective term, one after the other.
  Eigen::VectorXd values_;
  Eigen::MatrixXd hessian_;

  ThreadPool* pool_ = nullptr;
  // Without and with derivatives.
  LoopWork residual_work_[2];
  LoopWork constraint_work_[2];
};

}  // namespace

struct NlpBuilder::Data {
  struct FunctionGroup {
    std::string name;
    Index size;
    VectorFunction function;
    std::variant<JacobianFunction, FiniteDifference> jacobian;
    Loss loss;
    Bounds bounds;
    std::optional<Penalty> soft;
  };
  struct TermGroup {
    std::string name;
    Term term;
    std::vector<BlockId> blocks;
    Loss loss;
    Bounds bounds;
    std::optional<Penalty> soft;
  };

  // Records the first mistake.
  template <typename... Args>
  void Fail(const Args&... message) {
    if (status.ok()) {
      status = absl::InvalidArgumentError(absl::StrCat(message...));
    }
  }
  // Null if the term has a negative size.
  Term Checked(const std::string& name, Term term) {
    if (term == nullptr || term->size() >= 0) return term;
    Fail(name, " has a negative size");
    return nullptr;
  }
  void UseFunctions(const char* method) {
    if (!num_variables.has_value()) {
      Fail(method,
           " with functions of all variables needs their number, given to the "
           "constructor of NlpBuilder");
    }
  }
  void UseBlocks(const char* method) {
    if (num_variables.has_value()) {
      Fail(method,
           " with blocks of variables does not go with a number of variables; "
           "construct NlpBuilder without one");
    }
  }

  std::optional<Index> num_variables;  // Empty when using blocks.
  absl::Status status;

  Bounds bounds;
  ScalarFunction objective;
  VectorFunction gradient;
  bool gradient_by_differences = false;
  std::vector<FunctionGroup> residual_functions;
  std::vector<FunctionGroup> constraint_functions;
  HessianFunction hessian;
  bool hessian_by_differences = false;

  std::vector<Block> blocks;
  Index blocks_size = 0;  // Entries of x.
  std::vector<TermGroup> objective_terms;
  std::vector<TermGroup> residual_terms;
  std::vector<TermGroup> constraint_terms;

  std::unique_ptr<Nlp> BuildFunctions();
  std::unique_ptr<Nlp> BuildBlocks();
  void Expand(const std::string& what, const Bounds& bounds, Index size,
              Eigen::VectorXd* lower, Eigen::VectorXd* upper) {
    if (!bounds.lower.Fits(size) || !bounds.upper.Fits(size)) {
      Fail(what, ": bounds must be one number or have size ", size);
      return;
    }
    *lower = bounds.lower.Expand(size);
    *upper = bounds.upper.Expand(size);
  }
};

NlpBuilder::NlpBuilder() : data_(std::make_unique<Data>()) {}

NlpBuilder::NlpBuilder(Index num_variables) : data_(std::make_unique<Data>()) {
  data_->num_variables = std::max<Index>(num_variables, 0);
  if (num_variables < 0) data_->Fail("The number of variables is negative");
}

NlpBuilder::NlpBuilder(NlpBuilder&&) noexcept = default;
NlpBuilder& NlpBuilder::operator=(NlpBuilder&&) noexcept = default;
NlpBuilder::~NlpBuilder() = default;

Index NlpBuilder::num_variables() const {
  return data_->num_variables.value_or(data_->blocks_size);
}

void NlpBuilder::SetBounds(Bounds bounds) {
  if (!data_->num_variables.has_value()) {
    data_->Fail("SetBounds does not go with blocks; give AddVariables bounds");
  }
  data_->bounds = std::move(bounds);
}

void NlpBuilder::SetObjective(ScalarFunction f, VectorFunction gradient) {
  data_->UseFunctions("SetObjective");
  if (f == nullptr || gradient == nullptr) {
    data_->Fail("The objective or its gradient is null");
  }
  data_->objective = std::move(f);
  data_->gradient = std::move(gradient);
  data_->gradient_by_differences = false;
}

void NlpBuilder::SetObjective(ScalarFunction f, FiniteDifference) {
  data_->UseFunctions("SetObjective");
  if (f == nullptr) data_->Fail("The objective is null");
  data_->objective = std::move(f);
  data_->gradient = nullptr;
  data_->gradient_by_differences = true;
}

void NlpBuilder::AddResidual(
    std::string name, Index size, VectorFunction r,
    std::variant<JacobianFunction, FiniteDifference> jacobian, Loss loss) {
  data_->UseFunctions("AddResidual");
  data_->residual_functions.push_back({.name = std::move(name),
                                       .size = size,
                                       .function = std::move(r),
                                       .jacobian = std::move(jacobian),
                                       .loss = std::move(loss),
                                       .bounds = {},
                                       .soft = {}});
}

void NlpBuilder::AddConstraint(
    std::string name, Index size, VectorFunction c,
    std::variant<JacobianFunction, FiniteDifference> jacobian, Bounds bounds,
    std::optional<Penalty> soft) {
  data_->UseFunctions("AddConstraint");
  data_->constraint_functions.push_back({.name = std::move(name),
                                         .size = size,
                                         .function = std::move(c),
                                         .jacobian = std::move(jacobian),
                                         .loss = {},
                                         .bounds = std::move(bounds),
                                         .soft = soft});
}

void NlpBuilder::SetHessian(HessianFunction hessian) {
  data_->UseFunctions("SetHessian");
  if (hessian == nullptr) data_->Fail("The Hessian is null");
  data_->hessian = std::move(hessian);
  data_->hessian_by_differences = false;
}

void NlpBuilder::SetHessian(FiniteDifference) {
  data_->UseFunctions("SetHessian");
  data_->hessian = nullptr;
  data_->hessian_by_differences = true;
}

BlockId NlpBuilder::AddVariables(Index size, Bounds bounds) {
  if (size < 0) data_->Fail("A block of variables has a negative size");
  return AddVariables(Euclidean(std::max<Index>(size, 0)), std::move(bounds));
}

BlockId NlpBuilder::AddVariables(std::shared_ptr<const Manifold> manifold,
                                 Bounds bounds) {
  data_->UseBlocks("AddVariables");
  if (manifold == nullptr) {
    data_->Fail("The manifold of a block of variables is null");
    manifold = Euclidean(0);
  }
  const BlockId block{.index = static_cast<Index>(data_->blocks.size()),
                      .start = data_->blocks_size,
                      .size = manifold->point_size()};
  data_->blocks_size += block.size;
  data_->blocks.push_back(
      {.manifold = std::move(manifold), .bounds = std::move(bounds)});
  return block;
}

void NlpBuilder::AddObjective(std::string name, Term f,
                              std::vector<BlockId> blocks) {
  data_->UseBlocks("AddObjective");
  data_->objective_terms.push_back({.name = name,
                                    .term = data_->Checked(name, std::move(f)),
                                    .blocks = std::move(blocks),
                                    .loss = {},
                                    .bounds = {},
                                    .soft = {}});
}

void NlpBuilder::AddResidual(std::string name, Term r, Loss loss,
                             std::vector<BlockId> blocks) {
  data_->UseBlocks("AddResidual");
  data_->residual_terms.push_back({.name = name,
                                   .term = data_->Checked(name, std::move(r)),
                                   .blocks = std::move(blocks),
                                   .loss = std::move(loss),
                                   .bounds = {},
                                   .soft = {}});
}

void NlpBuilder::AddConstraint(std::string name, Term c, Bounds bounds,
                               std::vector<BlockId> blocks,
                               std::optional<Penalty> soft) {
  data_->UseBlocks("AddConstraint");
  data_->constraint_terms.push_back({.name = name,
                                     .term = data_->Checked(name, std::move(c)),
                                     .blocks = std::move(blocks),
                                     .loss = {},
                                     .bounds = std::move(bounds),
                                     .soft = soft});
}

std::unique_ptr<Nlp> NlpBuilder::Build() const {
  Data data = *data_;
  return data.num_variables.has_value() ? data.BuildFunctions()
                                        : data.BuildBlocks();
}

std::unique_ptr<Nlp> NlpBuilder::Data::BuildFunctions() {
  NlpStructure s;
  FunctionNlp::Functions functions;
  s.num_variables = *num_variables;
  Expand("Variables", bounds, s.num_variables, &s.x_lower, &s.x_upper);
  functions.objective = objective;
  functions.gradient = gradient;
  if (gradient_by_differences) s.gradient = kDifference;
  const auto place = [&](const FunctionGroup& group, const char* kind) {
    if (group.function == nullptr) {
      Fail(kind, " ", group.name, " is null");
    }
    if (group.size < 0) Fail(kind, " ", group.name, " has a negative size");
    const auto* jacobian = std::get_if<JacobianFunction>(&group.jacobian);
    if (jacobian != nullptr && *jacobian == nullptr) {
      Fail(kind, " ", group.name,
           ": the Jacobian is null; pass FiniteDifference{} to have it "
           "approximated");
    }
    return FunctionNlp::Group{
        .size = std::max<Index>(group.size, 0),
        .function = group.function,
        .jacobian = jacobian == nullptr ? nullptr : *jacobian};
  };
  for (const FunctionGroup& group : residual_functions) {
    functions.residuals.push_back(place(group, "Residual"));
    s.residuals.push_back({.name = group.name,
                           .size = functions.residuals.back().size,
                           .loss = group.loss});
    if (std::holds_alternative<FiniteDifference>(group.jacobian)) {
      s.residuals.back().jacobian = kDifference;
    }
  }
  for (const FunctionGroup& group : constraint_functions) {
    functions.constraints.push_back(place(group, "Constraint"));
    ConstraintGroup& added = s.constraints.emplace_back();
    added.name = group.name;
    added.soft = group.soft;
    Expand(absl::StrCat("Constraint ", group.name), group.bounds,
           functions.constraints.back().size, &added.lower, &added.upper);
    if (std::holds_alternative<FiniteDifference>(group.jacobian)) {
      added.jacobian = kDifference;
    }
  }
  functions.hessian = hessian;
  if (hessian != nullptr) s.hessian = kAnalytic;
  if (hessian_by_differences) s.hessian = kDifference;
  return std::make_unique<FunctionNlp>(std::move(s), std::move(functions),
                                       std::move(status));
}

std::unique_ptr<Nlp> NlpBuilder::Data::BuildBlocks() {
  NlpStructure s;
  Index num_steps = 0;
  bool euclidean = true;
  std::vector<std::shared_ptr<const Manifold>> manifolds;
  for (Block& block : blocks) {
    block.point = s.num_variables;
    block.step = num_steps;
    s.num_variables += block.manifold->point_size();
    num_steps += block.manifold->tangent_size();
    euclidean = euclidean && block.manifold->is_euclidean();
    manifolds.push_back(block.manifold);
  }
  s.x_lower.setConstant(s.num_variables, -kInfinity);
  s.x_upper.setConstant(s.num_variables, kInfinity);
  for (size_t b = 0; b < blocks.size(); ++b) {
    const Block& block = blocks[b];
    const Index size = block.manifold->point_size();
    Eigen::VectorXd lower, upper;
    Expand(absl::StrCat("Block ", b), block.bounds, size, &lower, &upper);
    if (lower.size() != size) continue;
    s.x_lower.segment(block.point, size) = lower;
    s.x_upper.segment(block.point, size) = upper;
  }
  if (!euclidean) s.manifold = Product(std::move(manifolds));

  SparseLayout layout;
  Index gradient_size = 0;
  // Checks a term and finds its place. `jacobian` is null for objectives.
  const auto place = [&](const TermGroup& group, const char* kind, Index row,
                         SparsityPattern* jacobian, SparsityPattern* hessian) {
    PlacedTerm placed;
    placed.term = group.term;
    placed.row = row;
    if (group.term == nullptr) Fail(kind, " ", group.name, " is null");
    std::vector<Index> cols;
    std::vector<std::shared_ptr<const Manifold>> parts;
    for (BlockId id : group.blocks) {
      if (id.index < 0 || id.index >= static_cast<Index>(blocks.size())) {
        Fail(kind, " ", group.name, " uses block ", id.index,
             ", which does not exist");
        continue;
      }
      if (id.start != blocks[id.index].point ||
          id.size != blocks[id.index].manifold->point_size()) {
        Fail(kind, " ", group.name, " uses a block of another NlpBuilder");
        continue;
      }
      if (std::find(placed.blocks.begin(), placed.blocks.end(), id.index) !=
          placed.blocks.end()) {
        Fail(kind, " ", group.name, " uses block ", id.index, " twice");
      }
      placed.blocks.push_back(id.index);
      const Block& block = blocks[id.index];
      parts.push_back(block.manifold);
      for (Index j = 0; j < block.manifold->tangent_size(); ++j) {
        cols.push_back(block.step + j);
      }
    }
    placed.num_steps = static_cast<Index>(cols.size());
    if (group.term == nullptr) return placed;
    if (!group.term->Accepts(static_cast<Index>(group.blocks.size()))) {
      Fail(kind, " ", group.name, " was given ", group.blocks.size(),
           " blocks, which its function does not accept");
    } else {
      std::vector<Index> sizes;
      for (const auto& part : parts) sizes.push_back(part->point_size());
      if (!group.term->AcceptsSizes(sizes)) {
        Fail(kind, " ", group.name, " was given blocks of sizes ",
             absl::StrJoin(sizes, ", "),
             ", which its function does not accept");
      }
    }
    if (group.term->uses_coordinates()) {
      placed.map = CoordinateMap(std::move(parts), group.term->size());
    }
    if (jacobian == nullptr) {
      placed.jacobian = gradient_size;
      gradient_size += placed.num_steps;
    } else {
      placed.jacobian = static_cast<Index>(jacobian->nonzeros.size());
      for (Index col : cols) {
        for (Index i = 0; i < group.term->size(); ++i) {
          jacobian->nonzeros.emplace_back(row + i, col);
        }
      }
    }
    if (hessian != nullptr) {
      placed.hessian = static_cast<Index>(hessian->nonzeros.size());
      for (size_t b = 0; b < cols.size(); ++b) {
        for (size_t a = b; a < cols.size(); ++a) {
          hessian->nonzeros.emplace_back(std::max(cols[a], cols[b]),
                                         std::min(cols[a], cols[b]));
        }
      }
    }
    return placed;
  };

  s.hessian = kAnalytic;
  BlockNlp::Terms objectives, residuals, constraints;
  for (const TermGroup& group : objective_terms) {
    objectives.push_back(
        place(group, "Objective", 0, nullptr, &layout.hessian));
    if (group.term == nullptr) continue;
    if (group.term->size() != 1) {
      Fail("Objective ", group.name, " must have size 1, not ",
           group.term->size(), "; use AddResidual for a sum of squares");
    }
    if (!group.term->has_jacobian()) s.gradient = kDifference;
    if (!group.term->has_hessian()) s.objective_hessian = kDifference;
  }
  Index row = 0;
  for (const TermGroup& group : residual_terms) {
    const bool hessian = group.term != nullptr && group.term->has_hessian();
    residuals.push_back(place(group, "Residual", row, &layout.residual_jacobian,
                              hessian ? &layout.residual_hessian : nullptr));
    ResidualGroup& added = s.residuals.emplace_back();
    added.name = group.name;
    added.loss = group.loss;
    if (group.term == nullptr) continue;
    added.size = group.term->size();
    row += added.size;
    if (!group.term->has_jacobian()) added.jacobian = kDifference;
    if (hessian) added.hessian = kAnalytic;
  }
  row = 0;
  for (const TermGroup& group : constraint_terms) {
    constraints.push_back(
        place(group, "Constraint", row, &layout.jacobian, &layout.hessian));
    ConstraintGroup& added = s.constraints.emplace_back();
    added.name = group.name;
    added.soft = group.soft;
    if (group.term == nullptr) continue;
    Expand(absl::StrCat("Constraint ", group.name), group.bounds,
           group.term->size(), &added.lower, &added.upper);
    row += group.term->size();
    if (!group.term->has_jacobian()) added.jacobian = kDifference;
    if (!group.term->has_hessian()) added.hessian = kDifference;
  }
  s.layout = std::move(layout);
  return std::make_unique<BlockNlp>(std::move(s), std::move(blocks),
                                    std::move(objectives), std::move(residuals),
                                    std::move(constraints), std::move(status));
}

}  // namespace slop
