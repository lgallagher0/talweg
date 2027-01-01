#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "absl/functional/function_ref.h"
#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"

namespace slop {

// Adds steps to points that are not plain vectors, such as orientations. Must
// be safe to call from several threads.
class Manifold {
 public:
  virtual ~Manifold() = default;
  virtual Index point_size() const = 0;
  virtual Index tangent_size() const = 0;

  // result = x (+) dx. `result` may be the same memory as `x`.
  virtual void Integrate(const ConstVectorRef& x, const ConstVectorRef& dx,
                         VectorRef result) const = 0;

  // The dx for which from (+) dx = to.
  virtual void Difference(const ConstVectorRef& from, const ConstVectorRef& to,
                          VectorRef dx) const = 0;

  // Derivatives of Difference with respect to steps at `from` and at `to`.
  virtual void DifferenceJacobians(const ConstVectorRef& from,
                                   const ConstVectorRef& to, MatrixRef d_from,
                                   MatrixRef d_to) const = 0;

  // Derivatives of D_to Difference(from, to) * velocity with respect to
  // steps at each point, keeping velocity fixed. Used for continuous-time
  // integration. The default uses centered differences.
  virtual void DifferenceRateJacobians(const ConstVectorRef& from,
                                       const ConstVectorRef& to,
                                       const ConstVectorRef& velocity,
                                       MatrixRef d_from, MatrixRef d_to) const;

  // Returns the step coordinate that moves only this point coordinate, one for
  // one. Returns nullopt if there is none, so the coordinate has no bounds.
  virtual std::optional<Index> FlatCoordinate(Index) const {
    return std::nullopt;
  }

  // The next three relate steps to changes of the point's coordinates. Only
  // terms differentiated by coordinate need them, such as Autodiff. The
  // defaults use differences, which is slow and allocates.

  // Derivative of x (+) dx with respect to dx at 0: point_size x tangent_size.
  virtual void IntegrateJacobian(const ConstVectorRef& x,
                                 MatrixRef jacobian) const;
  // Derivative of Difference(x, y) with respect to the coordinates of y at x:
  // tangent_size x point_size.
  virtual void DifferenceJacobian(const ConstVectorRef& x,
                                  MatrixRef jacobian) const;
  // Adds the lower triangle of sum_i weights[i] * Hessian((x (+) dx)_i), with
  // respect to dx at 0.
  virtual void AddIntegrateHessian(const ConstVectorRef& x,
                                   const ConstVectorRef& weights,
                                   MatrixRef hessian) const;

  // True only if (+) is ordinary addition. Lets the library skip the calls
  // above.
  virtual bool is_euclidean() const { return false; }

  // Visits manifolds that together make up this one and do not affect each
  // other, with the positions of their first coordinates in the point and in
  // the step. Every coordinate belongs to exactly one of them, so Euclidean
  // parts are visited too. They live as long as this manifold. Integration is
  // faster if it knows which parts are Euclidean.
  using VisitPart =
      absl::FunctionRef<void(const Manifold& part, Index point, Index step)>;
  virtual void ForEachPart(VisitPart visit) const { visit(*this, 0, 0); }
};

// Ordinary vectors.
std::shared_ptr<const Manifold> Euclidean(Index size);

// Points that cannot move: steps have size 0. For a block of variables that is
// given, such as the first pose of a map, whatever its own manifold is.
std::shared_ptr<const Manifold> Constant(Index size);

// Orientations as unit quaternions, stored (x, y, z, w) as in Eigen's coeffs().
// A step is a rotation vector in the body frame: q (+) d = q * exp(d). Use it
// for SO(3).
std::shared_ptr<const Manifold> UnitQuaternion();

// Points and steps of the parts, one after the other. A floating-base robot is
// Product({Euclidean(3), UnitQuaternion(), Euclidean(n)}).
std::shared_ptr<const Manifold> Product(
    std::vector<std::shared_ptr<const Manifold>> parts);

}  // namespace slop
