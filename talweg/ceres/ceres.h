// Uses the parts of a Ceres problem unchanged, so that constraints can be added
// to it. Optional: only this folder needs Ceres.
//
//   NlpBuilder builder;
//   auto manifold = FromCeres(new ceres::QuaternionManifold);
//   BlockId pose = builder.AddVariables(manifold);
//   Loss loss = FromCeres(new ceres::HuberLoss(1.0));
//   builder.AddResidual("seen", FromCeres(cost_function), loss, {pose, point});
//
// or, for a whole ceres::Problem, see CeresImport below.
//
// Both libraries minimize 1/2 sum_i rho_i(|r_i|^2), so final costs agree.
//
// A block keeps the coordinates that its cost functions expect. In particular
// ceres::QuaternionManifold stores (w, x, y, z), while
// ceres::EigenQuaternionManifold and talweg's UnitQuaternion store
// (x, y, z, w). Their steps differ too: a step d of the Ceres manifolds turns
// by 2 |d| in the world frame, and one of UnitQuaternion by |d| in the body
// frame.

#pragma once

#include <memory>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "ceres/cost_function.h"
#include "ceres/loss_function.h"
#include "ceres/manifold.h"
#include "ceres/problem.h"
#include "talweg/problem/loss.h"
#include "talweg/problem/manifold.h"
#include "talweg/problem/nlp_builder.h"
#include "talweg/problem/terms.h"

namespace talweg {

// Raw pointers are owned from then on unless told otherwise, as in Ceres. All
// of these objects are called from several threads if evaluation is parallel,
// also as in Ceres.

// A cost function that returns false makes the point undefined, and the solver
// shortens its step.
std::shared_ptr<const BlockTerm> FromCeres(
    std::shared_ptr<const ceres::CostFunction> function);
std::shared_ptr<const BlockTerm> FromCeres(
    const ceres::CostFunction* function,
    ceres::Ownership ownership = ceres::TAKE_OWNERSHIP);

std::shared_ptr<const Manifold> FromCeres(
    std::shared_ptr<const ceres::Manifold> manifold);
std::shared_ptr<const Manifold> FromCeres(
    const ceres::Manifold* manifold,
    ceres::Ownership ownership = ceres::TAKE_OWNERSHIP);

// A null pointer means least squares, as in Ceres.
Loss FromCeres(std::shared_ptr<const ceres::LossFunction> loss);
Loss FromCeres(const ceres::LossFunction* loss,
               ceres::Ownership ownership = ceres::TAKE_OWNERSHIP);

// Adds everything in a ceres::Problem to a builder: parameter blocks with their
// manifolds, bounds and constant blocks, and residual blocks with their losses.
//
//   auto import = CeresImport::Add(problem, &builder);
//   builder.AddConstraint("clearance", distance, {.lower = 0.02},
//                         {import->block(pose)});
//   auto solver = Solver::Create(builder.Build(), config);
//   import->Store(solver->Solve(import->Load()).solution.x);
//
// `problem` keeps owning its parts, and must outlive the built problem.
class CeresImport {
 public:
  // Variables get the order in which the residual blocks mention them, so that
  // repeated runs agree to the last bit. In a bundle adjustment, points come
  // before cameras, sorted by the cameras that see them, and residual blocks
  // follow the points, which saves cache misses. Parameter blocks without
  // residuals come last, by size and then by value. If two of these are equal,
  // their order is that of their addresses, since Ceres does not tell any
  // other.
  //
  // The builder must have no variables yet; add more blocks afterwards. Fails
  // on bounds for a block whose manifold is not flat, which Ceres clamps.
  static absl::StatusOr<CeresImport> Add(const ceres::Problem& problem,
                                         NlpBuilder* builder);

  // The block of a parameter block that is in the problem.
  BlockId block(const double* values) const { return ids_.at(values); }
  // Coordinates that came from Ceres. Variables added later follow them.
  Index num_points() const { return num_points_; }

  // Reads the parameter blocks into a point, and writes them back.
  Eigen::VectorXd Load() const;
  void Store(const ConstVectorRef& x) const;

 private:
  struct Block {
    double* values;
    Index size;
    bool constant;
  };
  std::vector<Block> blocks_;
  absl::flat_hash_map<const double*, BlockId> ids_;
  Index num_points_ = 0;
};

}  // namespace talweg
