#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"
#include "slop/problem/bounds.h"
#include "slop/problem/loss.h"
#include "slop/problem/manifold.h"
#include "slop/problem/nlp.h"
#include "slop/problem/terms.h"

namespace slop {

// Names a block of variables, and finds it in x: point.In(result.solution.x).
struct BlockId {
  Index index = 0;
  Index start = 0;  // In x.
  Index size = 0;

  auto In(const Eigen::VectorXd& x) const { return x.segment(start, size); }
  auto In(Eigen::VectorXd& x) const { return x.segment(start, size); }
};

// Assembles an Nlp from separate functions. There are two styles:
//
// - Functions of the whole of x, with a dense layout. The number of variables
//   is given to the constructor.
// - Terms on blocks of variables, added with AddVariables. Blocks give the
//   sparsity pattern, and the layout is sparse.
//
// Terms on blocks supply all second derivatives, by finite differences if a
// term has none, except that residuals then use Gauss-Newton. Functions of x
// only have a Hessian after SetHessian, and their residuals have none. If one
// objective term has no gradient, the whole objective is differenced.
//
// Mistakes are reported by the built problem's Validate(), and so by
// Solver::Create.
class NlpBuilder {
 public:
  using ScalarFunction = std::function<double(const ConstVectorRef& x)>;
  using VectorFunction =
      std::function<void(const ConstVectorRef& x, VectorRef out)>;
  using JacobianFunction =
      std::function<void(const ConstVectorRef& x, MatrixRef jacobian)>;
  // As Nlp::LagrangianHessian: it starts at zero, and leaves out residuals.
  using HessianFunction =
      std::function<void(const ConstVectorRef& x, double objective_scale,
                         const ConstVectorRef& multipliers, MatrixRef hessian)>;
  using Term = std::shared_ptr<const BlockTerm>;

  NlpBuilder();
  explicit NlpBuilder(Index num_variables);
  NlpBuilder(NlpBuilder&&) noexcept;
  NlpBuilder& operator=(NlpBuilder&&) noexcept;
  ~NlpBuilder();

  // Entries of x so far.
  Index num_variables() const;

  void SetBounds(Bounds bounds);
  void SetBounds(const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
    SetBounds(Bounds{lower, upper});
  }

  // ---- Functions of the whole of x ----

  void SetObjective(ScalarFunction f, VectorFunction gradient);
  void SetObjective(ScalarFunction f, FiniteDifference);
  void AddResidual(std::string name, Index size, VectorFunction r,
                   std::variant<JacobianFunction, FiniteDifference> jacobian,
                   Loss loss = LeastSquares{});
  void AddConstraint(std::string name, Index size, VectorFunction c,
                     std::variant<JacobianFunction, FiniteDifference> jacobian,
                     Bounds bounds, std::optional<Penalty> soft = std::nullopt);
  void SetHessian(HessianFunction hessian);
  void SetHessian(FiniteDifference);

  // ---- Terms on blocks ----

  // One number counts for every entry of the block. Entries of a quaternion
  // cannot have bounds: use one number per entry, infinite ones there.
  BlockId AddVariables(Index size, Bounds bounds = {});
  BlockId AddVariables(std::shared_ptr<const Manifold> manifold,
                       Bounds bounds = {});
  // A term of size 1.
  void AddObjective(std::string name, Term f, std::vector<BlockId> blocks);
  void AddResidual(std::string name, Term r, Loss loss,
                   std::vector<BlockId> blocks);
  void AddConstraint(std::string name, Term c, Bounds bounds,
                     std::vector<BlockId> blocks,
                     std::optional<Penalty> soft = std::nullopt);

  std::unique_ptr<Nlp> Build() const;

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

}  // namespace slop
