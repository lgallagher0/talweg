#include "talweg/ceres/synthetic_test_util.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>

#include "Eigen/Geometry"
#include "absl/strings/str_format.h"
#include "ceres/autodiff_cost_function.h"
#include "ceres/loss_function.h"
#include "ceres/manifold.h"
#include "ceres/rotation.h"
#include "talweg/core/random_test_util.h"
#include "talweg/problem/autodiff.h"

namespace talweg {
namespace {

constexpr double kPi = 3.14159265358979323846;

class Random {
 public:
  explicit Random(unsigned seed) : generator_(SeededRandom(seed)) {}
  double Uniform(double low, double high) {
    return UniformReal(low, high)(generator_);
  }
  double Normal(double deviation) {
    return deviation * talweg::Normal()(generator_);
  }
  Eigen::Vector3d Normal3(double deviation) {
    const double x = Normal(deviation), y = Normal(deviation);
    return {x, y, Normal(deviation)};
  }

 private:
  std::mt19937 generator_;
};

ceres::LossFunction* MakeLoss(RobustLoss loss, double scale) {
  switch (loss) {
    case RobustLoss::kNone:
      return nullptr;
    case RobustLoss::kHuber:
      return new ceres::HuberLoss(scale);
    case RobustLoss::kCauchy:
      return new ceres::CauchyLoss(scale);
  }
  return nullptr;
}

template <typename T>
void Project(const T* camera, const T* point, T* pixel) {
  T p[3];
  ceres::AngleAxisRotatePoint(camera, point, p);
  for (int i = 0; i < 3; ++i) p[i] += camera[3 + i];
  const T x = -p[0] / p[2];
  const T y = -p[1] / p[2];
  const T r2 = x * x + y * y;
  const T distortion = 1.0 + r2 * (camera[7] + camera[8] * r2);
  pixel[0] = camera[6] * distortion * x;
  pixel[1] = camera[6] * distortion * y;
}

struct ReprojectionError {
  double u, v;
  template <typename T>
  bool operator()(const T* camera, const T* point, T* residual) const {
    Project(camera, point, residual);
    residual[0] -= u;
    residual[1] -= v;
    return true;
  }
};

// A camera at `center` that looks along `forward`, with z up.
Eigen::VectorXd LookAlong(const Eigen::Vector3d& center,
                          const Eigen::Vector3d& forward, Random& random) {
  Eigen::Matrix3d r;  // World to camera.
  const Eigen::Vector3d back = -forward.normalized();
  const Eigen::Vector3d right = Eigen::Vector3d::UnitZ().cross(back);
  r.row(0) = right.normalized();
  r.row(1) = back.cross(right.normalized());
  r.row(2) = back;
  const Eigen::AngleAxisd rotation(r);
  Eigen::VectorXd camera(9);
  camera.head(3) = rotation.angle() * rotation.axis();
  camera.segment(3, 3) = -r * center;
  camera[6] = random.Uniform(480.0, 560.0);
  camera[7] = random.Uniform(-0.05, 0.05);
  camera[8] = random.Uniform(-0.01, 0.01);
  return camera;
}

struct PoseError2 {
  Eigen::Vector3d measured;
  Eigen::Vector3d weight;
  template <typename T>
  bool operator()(const T* a, const T* b, T* residual) const {
    const T c = cos(a[2]), s = sin(a[2]);
    const T dx = b[0] - a[0], dy = b[1] - a[1];
    residual[0] = weight[0] * (c * dx + s * dy - measured[0]);
    residual[1] = weight[1] * (-s * dx + c * dy - measured[1]);
    const T angle = b[2] - a[2] - measured[2];
    residual[2] = weight[2] * atan2(sin(angle), cos(angle));
    return true;
  }
};

struct PoseError3 {
  Eigen::Vector3d p;
  Eigen::Quaterniond q;
  double weight_p, weight_q;
  template <typename T>
  bool operator()(const T* p_a, const T* q_a, const T* p_b, const T* q_b,
                  T* residual) const {
    const Eigen::Map<const Eigen::Matrix<T, 3, 1>> pa(p_a), pb(p_b);
    const Eigen::Map<const Eigen::Quaternion<T>> qa(q_a), qb(q_b);
    Eigen::Map<Eigen::Matrix<T, 6, 1>> r(residual);
    r.template head<3>() = weight_p * (qa.conjugate() * (pb - pa) - p);
    const Eigen::Quaternion<T> error =
        q.template cast<T>() * (qa.conjugate() * qb).conjugate();
    r.template tail<3>() = 2.0 * weight_q * error.vec();
    return true;
  }
};

}  // namespace

void SyntheticProblem::SaveStart() {
  start.clear();
  for (const auto* blocks : {&cameras, &points}) {
    for (const auto& b : *blocks) start.insert(start.end(), b.begin(), b.end());
  }
}

void SyntheticProblem::Restore() {
  const double* next = start.data();
  for (auto* blocks : {&cameras, &points}) {
    for (auto& b : *blocks) {
      std::copy_n(next, b.size(), b.data());
      next += b.size();
    }
  }
}

SyntheticProblem MakeBundle(const BundleOptions& options) {
  Random random(options.seed);
  SyntheticProblem result;
  result.name = absl::StrFormat(
      "%s-%d-%d%s", options.street ? "street" : "ring", options.num_cameras,
      options.num_points, options.outlier_share > 0.0 ? "-outliers" : "");
  // Cameras are a meter apart on the street.
  const double length = options.num_cameras;
  for (int c = 0; c < options.num_cameras; ++c) {
    if (options.street) {
      const Eigen::Vector3d center{c + random.Normal(0.1), random.Normal(0.2),
                                   1.5 + random.Normal(0.05)};
      // To the left, ahead and to the right. Without those that look ahead, no
      // camera sees both sides, and each could move by itself.
      const double heading = random.Normal(0.1) + 0.6 * (1 - c % 3);
      result.cameras.push_back(LookAlong(
          center, {std::cos(heading), std::sin(heading), 0.0}, random));
    } else {
      const double angle = 2.0 * kPi * c / options.num_cameras;
      const Eigen::Vector3d center(12.0 * std::cos(angle),
                                   12.0 * std::sin(angle),
                                   random.Uniform(-3.0, 3.0));
      result.cameras.push_back(
          LookAlong(center, -center + random.Normal3(0.5), random));
    }
  }

  result.problem = std::make_unique<ceres::Problem>();
  // Ceres deletes a loss that several blocks share only once.
  ceres::LossFunction* loss = MakeLoss(options.loss, 2.0);
  struct Observation {
    int camera;
    Eigen::Vector2d pixel;
  };
  std::vector<std::vector<Observation>> seen;
  while (static_cast<int>(result.points.size()) < options.num_points) {
    Eigen::VectorXd point(3);
    if (options.street) {
      const double side = random.Uniform(0.0, 1.0) < 0.5 ? -1.0 : 1.0;
      point << random.Uniform(0.0, length + 8.0),
          side * random.Uniform(4.0, 10.0), random.Uniform(-0.5, 6.0);
    } else {
      point = random.Normal3(2.0);
    }
    std::vector<Observation> observations;
    for (int c = 0; c < options.num_cameras; ++c) {
      const Eigen::VectorXd& camera = result.cameras[c];
      double local[3];
      ceres::AngleAxisRotatePoint(camera.data(), point.data(), local);
      const double depth = -(local[2] + camera[5]);
      if (depth < 2.0 || depth > 20.0) continue;
      // Far outside the lens, the distortion would fold points back into view.
      const double off_axis =
          std::hypot(local[0] + camera[3], local[1] + camera[4]);
      if (off_axis > depth) continue;
      Eigen::Vector2d pixel;
      Project(camera.data(), point.data(), pixel.data());
      if (pixel.cwiseAbs().maxCoeff() > 400.0) continue;
      if (random.Uniform(0.0, 1.0) < 0.25) continue;  // Missed or hidden.
      pixel += Eigen::Vector2d{random.Normal(options.noise),
                               random.Normal(options.noise)};
      if (random.Uniform(0.0, 1.0) < options.outlier_share) {
        pixel += Eigen::Vector2d{random.Uniform(-100.0, 100.0),
                                 random.Uniform(-100.0, 100.0)};
      }
      observations.push_back({c, pixel});
    }
    if (observations.size() < 3) continue;
    result.points.push_back(point);
    seen.push_back(std::move(observations));
  }
  result.true_cameras = {result.cameras.begin(), result.cameras.end()};
  result.true_points = {result.points.begin(), result.points.end()};
  const double error = options.start_error;
  for (Eigen::VectorXd& camera : result.cameras) {
    camera.head(3) += random.Normal3(0.005 * error);
    camera.segment(3, 3) += random.Normal3(0.05 * error);
    camera[6] *= 1.0 + random.Normal(0.01 * error);
    camera[7] = 0.0;
    camera[8] = 0.0;
  }
  for (Eigen::VectorXd& point : result.points) {
    point += random.Normal3(0.1 * error);
  }
  for (size_t p = 0; p < seen.size(); ++p) {
    for (const Observation& o : seen[p]) {
      result.problem->AddResidualBlock(
          new ceres::AutoDiffCostFunction<ReprojectionError, 2, 9, 3>(
              new ReprojectionError{o.pixel[0], o.pixel[1]}),
          loss, result.cameras[o.camera].data(), result.points[p].data());
    }
  }
  result.SaveStart();
  return result;
}

SyntheticProblem MakePoseGraph(const PoseGraphOptions& options) {
  Random random(options.seed);
  SyntheticProblem result;
  result.name = absl::StrFormat("%s-%d%s", options.three_d ? "sphere" : "grid",
                                options.num_poses,
                                options.outlier_share > 0.0 ? "-outliers" : "");
  using Pose = Eigen::Isometry3d;
  std::vector<Pose> truth;
  const int n = options.num_poses;
  if (options.three_d) {
    // A spiral from pole to pole. Turns are about 1 m apart, and poses 0.8 m.
    const double turns = std::sqrt(n / 2.0);
    for (int k = 0; k < n; ++k) {
      const double t = (k + 0.5) / n;
      const double tilt = std::acos(1.0 - 2.0 * t);
      const double angle = 2.0 * kPi * turns * t;
      const Eigen::Vector3d up(std::sin(tilt) * std::cos(angle),
                               std::sin(tilt) * std::sin(angle),
                               std::cos(tilt));
      const Eigen::Vector3d along =
          Eigen::Vector3d(-std::sin(angle), std::cos(angle), 0.0);
      Pose pose = Pose::Identity();
      pose.linear().col(0) = along;
      pose.linear().col(1) = up.cross(along);
      pose.linear().col(2) = up;
      pose.translation() = turns / 3.0 * up;
      truth.push_back(pose);
    }
  } else {
    // Corridors every 5 m, with a turn or not at each corner.
    const int corridors = std::max(2, static_cast<int>(std::sqrt(n / 20.0)));
    Eigen::Vector2i at(0, 0), heading(1, 0);
    while (static_cast<int>(truth.size()) < n) {
      for (int step = 0; step < 5 && static_cast<int>(truth.size()) < n;
           ++step) {
        Pose pose = Pose::Identity();
        pose.translation().head(2) =
            5.0 * at.cast<double>() + step * heading.cast<double>();
        pose.linear() = Eigen::AngleAxisd(std::atan2(heading[1], heading[0]),
                                          Eigen::Vector3d::UnitZ())
                            .toRotationMatrix();
        truth.push_back(pose);
      }
      at += heading;
      std::vector<Eigen::Vector2i> ways;
      for (const Eigen::Vector2i& way :
           {heading, Eigen::Vector2i(-heading[1], heading[0]),
            Eigen::Vector2i(heading[1], -heading[0])}) {
        const Eigen::Vector2i next = at + way;
        if (next.minCoeff() >= 0 && next.maxCoeff() <= corridors) {
          ways.push_back(way);
        }
      }
      heading = ways[static_cast<size_t>(random.Uniform(0.0, 1.0) *
                                         static_cast<double>(ways.size())) %
                     ways.size()];
    }
  }

  // Loops: some pairs that are close, but not in time. Cells find them fast.
  std::vector<std::pair<int, int>> loops;
  std::map<std::vector<int>, std::vector<int>> cells;
  const auto cell = [](const Eigen::Vector3d& p) {
    return std::vector<int>{static_cast<int>(std::floor(p[0] / 2.0)),
                            static_cast<int>(std::floor(p[1] / 2.0)),
                            static_cast<int>(std::floor(p[2] / 2.0))};
  };
  for (int k = 0; k < n; ++k) {
    const Eigen::Vector3d p = truth[k].translation();
    std::vector<int> near;
    for (int d = 0; d < 27; ++d) {
      const Eigen::Vector3d offset(d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1);
      for (int other : cells[cell(p + 2.0 * offset)]) {
        if (k - other > 10 && (truth[other].translation() - p).norm() < 1.5) {
          near.push_back(other);
        }
      }
    }
    std::sort(near.begin(), near.end());
    near.erase(std::unique(near.begin(), near.end()), near.end());
    for (int other : near) {
      if (random.Uniform(0.0, 1.0) < 0.5) loops.emplace_back(other, k);
    }
    cells[cell(p)].push_back(k);
  }

  const double sigma_p = 0.05 * options.noise;
  const double sigma_q = 0.01 * options.noise;
  const auto measure = [&](int a, int b, bool outlier) {
    Pose relative = truth[a].inverse() * truth[b];
    Eigen::Vector3d turn = random.Normal3(sigma_q);
    Eigen::Vector3d shift = random.Normal3(sigma_p);
    if (outlier) shift += random.Normal3(3.0);
    if (!options.three_d) {
      turn[0] = turn[1] = 0.0;
      shift[2] = 0.0;
    }
    relative.linear() = relative.linear() *
                        Eigen::AngleAxisd(turn.norm(), turn.stableNormalized())
                            .toRotationMatrix();
    relative.translation() += shift;
    return relative;
  };

  result.problem = std::make_unique<ceres::Problem>();
  const auto add_pose = [&](const Pose& pose) {
    if (options.three_d) {
      result.cameras.emplace_back(pose.translation());
      result.points.emplace_back(
          Eigen::Quaterniond(pose.linear()).normalized().coeffs());
    } else {
      Eigen::VectorXd p(3);
      p << pose.translation().head(2),
          std::atan2(pose.linear()(1, 0), pose.linear()(0, 0));
      result.cameras.push_back(p);
    }
  };
  ceres::Manifold* manifold =
      options.three_d ? new ceres::EigenQuaternionManifold : nullptr;
  const auto add_edge = [&](int a, int b, const Pose& m,
                            ceres::LossFunction* loss) {
    if (options.three_d) {
      result.problem->AddResidualBlock(
          new ceres::AutoDiffCostFunction<PoseError3, 6, 3, 4, 3, 4>(
              new PoseError3{m.translation(), Eigen::Quaterniond(m.linear()),
                             1.0 / 0.05, 1.0 / 0.01}),
          loss, result.cameras[a].data(), result.points[a].data(),
          result.cameras[b].data(), result.points[b].data());
      result.problem->SetManifold(result.points[a].data(), manifold);
      result.problem->SetManifold(result.points[b].data(), manifold);
      return;
    }
    const Eigen::Vector3d measured(
        m.translation()[0], m.translation()[1],
        std::atan2(m.linear()(1, 0), m.linear()(0, 0)));
    result.problem->AddResidualBlock(
        new ceres::AutoDiffCostFunction<PoseError2, 3, 3, 3>(new PoseError2{
            measured, Eigen::Vector3d(1.0 / 0.05, 1.0 / 0.05, 1.0 / 0.01)}),
        loss, result.cameras[a].data(), result.cameras[b].data());
  };

  for (const Pose& pose : truth) {
    result.true_cameras.push_back(pose.translation());
  }
  Pose estimate = truth[0];
  std::vector<Pose> odometry;
  add_pose(estimate);
  for (int k = 1; k < n; ++k) {
    odometry.push_back(measure(k - 1, k, false));
    estimate = estimate * odometry.back();
    add_pose(estimate);
  }
  for (int k = 1; k < n; ++k) add_edge(k - 1, k, odometry[k - 1], nullptr);
  if (!loops.empty()) {
    ceres::LossFunction* loss = MakeLoss(options.loss, 2.0);
    for (const auto& [a, b] : loops) {
      const bool outlier = random.Uniform(0.0, 1.0) < options.outlier_share;
      add_edge(a, b, measure(a, b, outlier), loss);
    }
  }
  result.problem->SetParameterBlockConstant(result.cameras[0].data());
  if (options.three_d) {
    result.problem->SetParameterBlockConstant(result.points[0].data());
  }
  result.SaveStart();
  return result;
}

void AddBundleConstraints(const SyntheticProblem& bundle,
                          const CeresImport& import, ConstraintKind kind,
                          int num_distances, int num_clearances,
                          NlpBuilder* builder) {
  // center = -R' t
  const auto center = [](const auto& camera, auto* out) {
    using T = std::decay_t<decltype(out[0])>;
    const T inverse[3] = {-camera[0], -camera[1], -camera[2]};
    const T shift[3] = {-camera[3], -camera[4], -camera[5]};
    ceres::AngleAxisRotatePoint(inverse, shift, out);
  };
  const auto distance = [](auto&& a, auto&& b, auto&& out) {
    out[0] = (a - b).norm();
  };
  const auto level = [center](auto&& a, auto&& b, auto&& out) {
    using T = std::decay_t<decltype(out[0])>;
    T p[3], q[3];
    center(a, p);
    center(b, q);
    out[0] = p[2] - q[2];
  };
  const auto clearance = [center](auto&& camera, auto&& point, auto&& out) {
    using T = std::decay_t<decltype(out[0])>;
    T p[3];
    center(camera, p);
    out[0] = p[0] * 0.0;
    for (int i = 0; i < 3; ++i) out[0] += (p[i] - point[i]) * (p[i] - point[i]);
    out[0] = sqrt(out[0]);
  };
  const int num_points = static_cast<int>(bundle.points.size());
  const auto id = [&](const Eigen::VectorXd& block) {
    return import.block(block.data());
  };
  const bool bent = kind == ConstraintKind::kBent;
  // Neighbors in the list, so that some points are in two pairs.
  for (int k = 0; k < num_distances; ++k) {
    const int i = k % num_points;
    const int j = (k + 1) % num_points;
    const Eigen::VectorXd& a = bundle.points[i];
    const Eigen::VectorXd& b = bundle.points[j];
    const double rounded = std::round(5.0 * (a - b).norm()) / 5.0;
    builder->AddConstraint(
        "distance", Autodiff(1, distance),
        Equal(bent ? std::max(0.2, rounded)
                   : (bundle.true_points[i] - bundle.true_points[j]).norm()),
        {id(a), id(b)});
  }
  for (size_t c = 1; c < bundle.cameras.size(); c += 2) {
    double difference = 0.0;
    if (!bent) {
      level(bundle.true_cameras[c - 1], bundle.true_cameras[c], &difference);
    }
    builder->AddConstraint("level", Autodiff(1, level), Equal(difference),
                           {id(bundle.cameras[c - 1]), id(bundle.cameras[c])});
  }
  std::vector<ceres::ResidualBlockId> residuals;
  bundle.problem->GetResidualBlocks(&residuals);
  std::vector<double*> blocks;
  const double* last = nullptr;
  for (size_t r = 0; r < residuals.size() && num_clearances > 0; ++r) {
    bundle.problem->GetParameterBlocksForResidualBlock(residuals[r], &blocks);
    if (blocks[1] == last) continue;
    last = blocks[1];
    --num_clearances;
    double closest = 5.0;
    if (!bent) {
      const auto index = [&](const auto& all, const double* block) {
        return std::find_if(all.begin(), all.end(),
                            [&](const auto& b) { return b.data() == block; }) -
               all.begin();
      };
      double distance_now = 0.0;
      clearance(bundle.true_cameras[index(bundle.cameras, blocks[0])],
                bundle.true_points[index(bundle.points, blocks[1])],
                &distance_now);
      closest = std::min(closest, distance_now);
    }
    builder->AddConstraint("clearance", Autodiff(1, clearance),
                           {.lower = closest},
                           {import.block(blocks[0]), import.block(blocks[1])});
  }
}

void AddPoseGraphConstraints(const SyntheticProblem& graph,
                             const CeresImport& import, ConstraintKind kind,
                             NlpBuilder* builder) {
  const int dim = graph.points.empty() ? 2 : 3;
  const auto distance = [dim](auto&& a, auto&& b, auto&& out) {
    using T = std::decay_t<decltype(out[0])>;
    T sum(0.0);
    for (int i = 0; i < dim; ++i) sum += (a[i] - b[i]) * (a[i] - b[i]);
    out[0] = sqrt(sum);
  };
  const auto add = [&](const char* name, size_t a, size_t b, bool cable) {
    if (b >= graph.cameras.size()) return;
    const Eigen::VectorXd& p = graph.cameras[a];
    const Eigen::VectorXd& q = graph.cameras[b];
    const double now = (p - q).head(dim).norm();
    const double truth = (graph.true_cameras[a] - graph.true_cameras[b]).norm();
    // The distance has no derivative at zero.
    if (std::min(now, truth) < 0.5) return;
    const bool bent = kind == ConstraintKind::kBent;
    const double longest = bent ? 0.98 * now : truth;
    const double exact = bent ? std::round(4.0 * now) / 4.0 : truth;
    builder->AddConstraint(name, Autodiff(1, distance),
                           cable ? Bounds{.upper = longest} : Equal(exact),
                           {import.block(p.data()), import.block(q.data())});
  };
  for (size_t k = 1; k < graph.cameras.size(); k += 20) {
    add("distance", k, k + 10, false);
    add("cable", k + 3, k + 10, true);
  }
}

}  // namespace talweg
