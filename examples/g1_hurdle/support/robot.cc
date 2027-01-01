#include "robot.h"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

#include "boost/property_tree/json_parser.hpp"
#include "pinocchio/algorithm/center-of-mass.hpp"
#include "urdf.h"

namespace g1 {
namespace {

namespace pin = pinocchio;

// The pairs of g1_scene in bench/ocp/problems/collision.py: arms against the
// body and each other, and leg against leg.
std::vector<std::pair<std::string, std::string>> PairNames() {
  std::vector<std::pair<std::string, std::string>> pairs;
  for (const std::string side : {"left_", "right_"}) {
    for (const std::string part : {"forearm", "hand"}) {
      for (const char* other :
           {"torso_0", "torso_1", "pelvis", "left_thigh_0", "right_thigh_0"}) {
        pairs.emplace_back(side + part, other);
      }
    }
    pairs.emplace_back(side + "hand", side + "hip");
    pairs.emplace_back(side + "upper_arm",
                       side == "right_" ? "torso_0" : "torso_1");
  }
  for (const std::string a : {"upper_arm", "forearm", "hand"}) {
    for (const std::string b : {"upper_arm", "forearm", "hand"}) {
      pairs.emplace_back("left_" + a, "right_" + b);
    }
  }
  for (const std::string a : {"thigh_0", "shin", "foot", "thigh_1"}) {
    pairs.emplace_back("left_" + a, "right_" + a);
  }
  return pairs;
}

}  // namespace

std::shared_ptr<const slop::Manifold> States() {
  static const auto states =
      slop::Product({slop::Euclidean(3), slop::UnitQuaternion(),
                     slop::Euclidean(kJoints + kNv + 1)});
  return states;
}

Robot::Robot() {
  std::set<std::string> wrists;
  for (const std::string side : {"left", "right"}) {
    for (const std::string axis : {"roll", "pitch", "yaw"}) {
      wrists.insert(side + "_wrist_" + axis + "_joint");
    }
  }
  model = ReadUrdf(G1_URDF, wrists);
  weight = pin::computeTotalMass(model) * model.gravity981.norm();

  // The rotors of the motors, as the joints feel them, which the file leaves
  // out. Without them a foot in the air is so light that 1 Nm rolls it at about
  // 300 rad/s after 100 ms. Each size of motor has its own; pairs count twice.
  const std::map<double, double> rotors = {
      {25.0, 0.0036}, {35.0, 0.0072}, {88.0, 0.0102}, {139.0, 0.0251}};
  for (int i = kNv - kJoints; i < kNv; ++i) {
    model.armature[i] = rotors.at(model.upperEffortLimit[i]);
  }

  torque_limit = model.upperEffortLimit.tail(kJoints);
  Eigen::VectorXd upper = Eigen::VectorXd::Constant(kPoint, slop::kInfinity);
  Eigen::VectorXd lower = -upper;
  lower.segment(7, kJoints) = model.lowerPositionLimit.tail(kJoints);
  upper.segment(7, kJoints) = model.upperPositionLimit.tail(kJoints);
  upper.segment(kNq + 6, kJoints) = model.upperVelocityLimit.tail(kJoints);
  lower.segment(kNq + 6, kJoints) = -upper.segment(kNq + 6, kJoints);
  state_bounds = {.lower = lower, .upper = upper};

  ankle = {model.getJointId("left_ankle_roll_joint"),
           model.getJointId("right_ankle_roll_joint")};
  sole = pin::SE3(Eigen::Matrix3d::Identity(),
                  Eigen::Vector3d(0.035, 0.0, -0.035));

  boost::property_tree::ptree file;
  boost::property_tree::read_json(G1_CAPSULES, file);
  std::map<std::string, Capsule> capsules;
  for (const auto& [name, c] : file.get_child("g1.capsules")) {
    const pin::Frame& link =
        model.frames[model.getFrameId(c.get<std::string>("link"), pin::BODY)];
    const auto point = [&](const char* key) -> BodyPoint {
      Eigen::Vector3d p;
      int i = 0;
      for (const auto& entry : c.get_child(key)) {
        p[i++] = entry.second.get_value<double>();
      }
      return {link.parentJoint, link.placement.act(p)};
    };
    capsules[name] = {point("start"), point("end"), c.get<double>("radius")};
  }
  for (const auto& [a, b] : PairNames()) {
    pairs.emplace_back(capsules.at(a), capsules.at(b));
  }

  // The round top of the hurdle, fixed to the world. It is where both recorded
  // feet are highest, and 0.15 m high.
  const double x = 2.754, radius = 0.05, z = 0.15 - radius;
  const Capsule bar = {{0, {x, -1.0, z}}, {0, {x, 1.0, z}}, radius};
  for (const std::string side : {"left_", "right_"}) {
    for (const char* part : {"thigh_0", "shin", "foot"}) {
      pairs.emplace_back(capsules.at(side + part), bar);
    }
  }
}

std::vector<BodyPoint> Robot::Corners(const Feet& feet, int count) const {
  const double l = kHalfLength, w = kHalfWidth;
  const Eigen::Vector3d corners[] = {
      {l, w, 0.0}, {l, -w, 0.0}, {-l, w, 0.0}, {-l, -w, 0.0}};
  std::vector<BodyPoint> points;
  for (Side side : feet) {
    for (int i = 0; i < count; ++i) {
      points.push_back({ankle[side], sole.act(corners[i])});
    }
  }
  return points;
}

std::pair<double, double> Closest(const Segment& a, const Segment& b) {
  using Eigen::Vector3d;
  const Vector3d da = a.end - a.start, db = b.end - b.start,
                 r = a.start - b.start;
  const double aa = da.squaredNorm(), bb = db.squaredNorm(), ab = da.dot(db);
  const double ar = da.dot(r), br = db.dot(r), det = aa * bb - ab * ab;
  const auto clamp = [](double s) { return std::clamp(s, 0.0, 1.0); };
  double s = det > 1e-12 * aa * bb ? clamp((ab * br - ar * bb) / det) : 0.0;
  const double t = (ab * s + br) / bb;
  if (t < 0.0) s = clamp(-ar / aa);
  if (t > 1.0) s = clamp((ab - ar) / aa);
  return {s, clamp(t)};
}

}  // namespace g1
