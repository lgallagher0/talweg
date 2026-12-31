// Realistic least-squares problems written for Ceres, from known truth plus
// noise. Also used by the bundle benchmark.

#pragma once

#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Core"
#include "ceres/problem.h"
#include "talweg/ceres/ceres.h"
#include "talweg/problem/nlp_builder.h"

namespace talweg {

// Owns its parameters. Solving with Ceres changes them; Restore() undoes that.
struct SyntheticProblem {
  std::string name;
  std::unique_ptr<ceres::Problem> problem;
  // One vector per parameter block. A deque, so that addresses stay valid.
  std::deque<Eigen::VectorXd> cameras;  // Or poses.
  std::deque<Eigen::VectorXd> points;   // Or the orientations of 3D poses.
  std::vector<double> start;
  std::vector<Eigen::VectorXd> true_cameras;  // Only positions of poses.
  std::vector<Eigen::VectorXd> true_points;   // Empty for pose graphs.

  void SaveStart();
  void Restore();
};

enum class RobustLoss { kNone, kHuber, kCauchy };

// Reprojection errors in pixels with the 9-parameter camera of the BAL
// datasets: angle-axis rotation, translation, focal length and two radial
// distortion coefficients. The camera looks along -z.
struct BundleOptions {
  int num_cameras = 20;
  int num_points = 500;
  // A car driving along a street of points, where each camera sees a part.
  // Otherwise cameras stand in a circle around the points and see most.
  bool street = true;
  double noise = 0.5;          // Pixels.
  double outlier_share = 0.0;  // Of observations, off by up to 100 pixels.
  double start_error = 1.0;    // Scales the errors of the starting point.
  RobustLoss loss = RobustLoss::kNone;
  unsigned seed = 1;
};
SyntheticProblem MakeBundle(const BundleOptions& options);

// A robot in a grid of corridors (2D) or on the surface of a sphere (3D). Loops
// are closed where it comes back to a place. 2D poses are (x, y, angle), and 3D
// ones a position in `cameras` and an orientation (x, y, z, w) in `points`. The
// first pose is constant, and the start is found by adding up odometry.
struct PoseGraphOptions {
  int num_poses = 500;
  bool three_d = false;
  double noise = 1.0;          // Scales the errors of all measurements.
  double outlier_share = 0.0;  // Of loop closures.
  RobustLoss loss = RobustLoss::kNone;
  unsigned seed = 1;
};
SyntheticProblem MakePoseGraph(const PoseGraphOptions& options);

// Constraints that Ceres cannot express.
enum class ConstraintKind {
  kTrue,  // They hold for the truth, as if measured very well.
  // They contradict the measurements, by up to several meters, and bend the
  // scene. Hard: Gauss-Newton leaves out the curvature of constraints, which
  // counts here since their multipliers are large.
  kBent,
};

// Adds to a bundle adjustment
// - distances between pairs of points, as with a scale bar (equalities)
// - the difference in height of every other pair of cameras (equalities)
// - the least distance of points from a camera (inequalities)
void AddBundleConstraints(const SyntheticProblem& bundle,
                          const CeresImport& import, ConstraintKind kind,
                          int num_distances, int num_clearances,
                          NlpBuilder* builder);

// Adds to a pose graph, for every 20th pose
// - the distance to the pose 10 steps later (equalities)
// - a cable to the pose 7 steps later (inequalities)
void AddPoseGraphConstraints(const SyntheticProblem& graph,
                             const CeresImport& import, ConstraintKind kind,
                             NlpBuilder* builder);

}  // namespace talweg
