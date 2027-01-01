// The motion that the robot should follow, from jump.txt.

#pragma once

#include <string>
#include <vector>

#include "robot.h"

namespace g1 {

// A stretch of time in which the same feet are on the ground.
struct Contact {
  Feet feet;
  double start, end;
};

class Reference {
 public:
  explicit Reference(const std::string& path);

  // The state at a time within the motion, and if asked for its rate of change.
  // Linear between the rows of the file.
  Eigen::VectorXd At(double time, Eigen::VectorXd* rate = nullptr) const;
  const std::vector<Contact>& contacts() const { return contacts_; }

 private:
  std::vector<Eigen::VectorXd> states_;  // At equal steps of time.
  std::vector<Contact> contacts_;
};

}  // namespace g1
