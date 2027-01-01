#include "urdf.h"

#include <map>
#include <sstream>
#include <vector>

#include "boost/property_tree/xml_parser.hpp"

namespace g1 {
namespace {

namespace pin = pinocchio;
using Node = boost::property_tree::ptree;

Eigen::Vector3d Vector(const Node& node, const std::string& key) {
  std::istringstream text(node.get<std::string>(key, "0 0 0"));
  Eigen::Vector3d v;
  text >> v[0] >> v[1] >> v[2];
  return v;
}

pin::SE3 Origin(const Node& node) {
  return pin::SE3(pin::rpy::rpyToMatrix(Vector(node, "origin.<xmlattr>.rpy")),
                  Vector(node, "origin.<xmlattr>.xyz"));
}

pin::JointModel Hinge(const Eigen::Vector3d& axis) {
  if (axis == Eigen::Vector3d::UnitX()) return pin::JointModelRX();
  if (axis == Eigen::Vector3d::UnitY()) return pin::JointModelRY();
  if (axis == Eigen::Vector3d::UnitZ()) return pin::JointModelRZ();
  return pin::JointModelRevoluteUnaligned(axis.normalized());
}

class Reader {
 public:
  Reader(const Node& robot, const std::set<std::string>& locked)
      : locked_(locked) {
    for (const auto& [kind, node] : robot) {
      if (kind == "link")
        links_[node.get<std::string>("<xmlattr>.name")] = &node;
      if (kind == "joint" && node.get_child_optional("parent")) {
        children_[node.get<std::string>("parent.<xmlattr>.link")].push_back(
            &node);
      }
    }
  }

  // Adds a link at `place` on a joint, and all that hangs on it.
  void Add(const std::string& link, pin::JointIndex joint,
           const pin::SE3& place) {
    model.addBodyFrame(link, joint, place);
    if (const auto inertial = links_.at(link)->get_child_optional("inertial")) {
      const auto moment = [&](const char* key) {
        return inertial->get<double>(std::string("inertia.<xmlattr>.") + key);
      };
      Eigen::Matrix3d inertia;
      inertia << moment("ixx"), moment("ixy"), moment("ixz"),  //
          moment("ixy"), moment("iyy"), moment("iyz"),         //
          moment("ixz"), moment("iyz"), moment("izz");
      const pin::SE3 origin = Origin(*inertial);
      const Eigen::Matrix3d turned =
          origin.rotation() * inertia * origin.rotation().transpose();
      model.appendBodyToJoint(
          joint,
          pin::Inertia(inertial->get<double>("mass.<xmlattr>.value"),
                       origin.translation(), pin::Symmetric3(turned)),
          place);
    }
    for (const Node* child : children_[link]) {
      const std::string name = child->get<std::string>("<xmlattr>.name");
      const std::string to = child->get<std::string>("child.<xmlattr>.link");
      const pin::SE3 at = place * Origin(*child);
      if (child->get<std::string>("<xmlattr>.type") == "fixed" ||
          locked_.contains(name)) {
        Add(to, joint, at);
        continue;
      }
      const auto limit = [&](const char* key) {
        return Eigen::VectorXd::Constant(
            1, child->get<double>(std::string("limit.<xmlattr>.") + key));
      };
      const pin::JointIndex hinge = model.addJoint(
          joint, Hinge(Vector(*child, "axis.<xmlattr>.xyz")), at, name,
          limit("effort"), limit("velocity"), limit("lower"), limit("upper"));
      model.addJointFrame(hinge);
      Add(to, hinge, pin::SE3::Identity());
    }
  }

  pin::Model model;

 private:
  const std::set<std::string>& locked_;
  std::map<std::string, const Node*> links_;
  std::map<std::string, std::vector<const Node*>> children_;
};

}  // namespace

pin::Model ReadUrdf(const std::string& path,
                    const std::set<std::string>& locked) {
  Node file;
  boost::property_tree::read_xml(path, file);
  Reader reader(file.get_child("robot"), locked);
  // Two joints, not one JointModelComposite: Pinocchio's derivatives are wrong
  // for that one.
  pin::JointIndex root = 0;
  for (const auto& [joint, name] :
       {std::pair<pin::JointModel, const char*>(pin::JointModelTranslation(),
                                                "position"),
        {pin::JointModelSpherical(), "rotation"}}) {
    root = reader.model.addJoint(root, joint, pin::SE3::Identity(), name);
    reader.model.addJointFrame(root);
  }
  reader.Add("pelvis", root, pin::SE3::Identity());
  return reader.model;
}

}  // namespace g1
