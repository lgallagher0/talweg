// Parts of finite differencing that all evaluators share. Internal.

#pragma once

#include <memory>
#include <vector>

#include "absl/types/span.h"
#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"
#include "slop/problem/manifold.h"

namespace slop {

// Steps for differencing exact values, relative to the size of a variable:
// roughly the cube root and the square root of the rounding error.
inline constexpr double kCentralStep = 6e-6;
inline constexpr double kOneSidedStep = 1.5e-8;
// For differencing something that was itself found by differencing, with an
// error of up to 1e-8 next to a bound.
inline constexpr double kNestedStep = 1e-4;

// How far to move each step coordinate forward and backward. One of them may be
// 0. A derivative is the change between the two points over plus + minus.
struct ProbeSteps {
  Eigen::VectorXd plus;
  Eigen::VectorXd minus;
};

// Moves points along single step coordinates, inside bounds.
class ProbeSpace {
 public:
  ProbeSpace() = default;
  // Points on `manifold`, which may be null, followed by `num_flat` ordinary
  // numbers.
  ProbeSpace(std::shared_ptr<const Manifold> manifold, Index num_flat);

  Index num_points() const { return manifold_points_ + num_flat_; }
  Index num_steps() const { return static_cast<Index>(point_of_step_.size()); }
  // -1 for coordinates that are not flat.
  const std::vector<Index>& point_of_step() const { return point_of_step_; }

  // By step coordinate. Set these before choosing steps.
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  // Typical sizes of the variables, for when they are near zero.
  Eigen::VectorXd scale;

  // Uses `central` in both directions where there is room for it. Elsewhere, or
  // with central = 0, uses `one_sided` in one direction: forward if there is
  // room, otherwise to the side with more room. Steps are relative to the size
  // of the variable. No probe crosses a bound. From just outside of one, probes
  // go inwards. Where the violation is larger than a probe, bounds are ignored.
  // So are equal bounds, and others without room for a probe, while multipliers
  // and gains need the derivatives.
  void ChooseSteps(const Eigen::VectorXd& z, double central, double one_sided,
                   ProbeSteps* steps) const;

  // For a coordinate whose difference was undefined, as next to the edge of a
  // function's domain. Sets its steps to go one way only, first forward and
  // then backward, until difference() returns that it is defined. Returns
  // whether it ever did. ChooseSteps then goes that way at once, as long as the
  // coordinate is within one probe of here.
  template <typename F>
  bool TryEachSide(const Eigen::VectorXd& z, Index j, double one_sided,
                   ProbeSteps* steps, const F& difference) {
    const double plus = steps->plus[j];
    const double minus = steps->minus[j];
    for (const bool forward : {true, false}) {
      const double other = forward ? minus : plus;
      if (other == 0.0) continue;  // This side has just failed.
      if (!ChooseSide(z, j, forward, one_sided, steps) || !difference()) {
        continue;
      }
      if (const Index i = point_of_step_[j]; i >= 0) {
        edges_[j] = {.at = z[i], .away = forward ? 1 : -1};
      }
      return true;
    }
    return false;
  }
  // For a new solve, in which the functions may be others.
  void ForgetEdges() { edges_.assign(num_steps(), Edge()); }

  // Sets `out`, which must equal `z` before, to z (+) sign * steps in the given
  // coordinates. `dx` is workspace of size num_steps, and all zero before and
  // after.
  void Move(const Eigen::VectorXd& z, absl::Span<const Index> cols, double sign,
            const Eigen::VectorXd& steps, Eigen::VectorXd& dx,
            Eigen::VectorXd& out) const;
  // Makes `out` equal `z` again.
  void Restore(const Eigen::VectorXd& z, absl::Span<const Index> cols,
               Eigen::VectorXd& out) const;

 private:
  struct Room {
    double size;  // Of the variable.
    double above;
    double below;
  };
  // Where only one way led to a defined difference, and which.
  struct Edge {
    double at = 0.0;
    int away = 0;  // 0 for no edge.
  };
  Room FindRoom(const Eigen::VectorXd& z, Index j, double largest_step) const;
  // One step as large as `one_sided` or the bounds allow. Returns false, and
  // sets both steps to 0, if that is too small for a difference.
  bool ChooseSide(const Eigen::VectorXd& z, Index j, bool forward,
                  double one_sided, ProbeSteps* steps) const;

  std::shared_ptr<const Manifold> manifold_;  // Null if Euclidean.
  Index manifold_points_ = 0;
  Index manifold_steps_ = 0;
  Index num_flat_ = 0;
  std::vector<Index> point_of_step_;
  std::vector<Edge> edges_;  // By step coordinate.
};

// Columns that can be moved at the same time.
using ColumnGroups = std::vector<std::vector<Index>>;

// One column in each group.
ColumnGroups SingleColumns(Index cols);

// The nonzeros of a matrix, leaving out the rows for which `used` is 0.
struct PatternRows {
  const SparseIndex* index;
  const std::vector<unsigned char>* used;
};

// Groups columns so that no two in a group share a row, in any of the patterns.
// Leaves out empty columns.
ColumnGroups ColorColumns(Index cols, absl::Span<const PatternRows> patterns);

// How to find a symmetric matrix from its products with sums of columns.
struct SymmetricProbes {
  struct Entry {
    Index position;  // In the values of the matrix.
    Index row;       // Of the product.
    Index col;       // The column in the group that this row belongs to.
    double weight;
  };
  ColumnGroups groups;
  std::vector<std::vector<Entry>> entries;  // By group.
};

// For the lower triangle in `index`. Entries listed twice are written once.
// If `average`, each entry is the mean of the two in a matrix that is only
// symmetric up to first-order terms, as differences on a manifold are. That
// takes more groups.
SymmetricProbes ColorSymmetric(const SparseIndex& index, bool average);
// For a dense, column-major matrix.
SymmetricProbes DenseSymmetric(Index size);

}  // namespace slop
