#include "reference.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace g1 {

Reference::Reference(const std::string& path) {
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);) {
    if (line.starts_with('#')) continue;
    std::istringstream words(line);
    double time;
    bool left, right;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(kPoint);
    words >> time >> left >> right;
    for (double& q : x.head(kNq)) words >> q;
    if (!words) throw std::runtime_error("not a pose in " + path);
    x.segment<4>(3).normalize();
    x[kPoint - 1] = time;

    Feet feet;
    if (left) feet.push_back(kLeft);
    if (right) feet.push_back(kRight);
    if (!contacts_.empty()) contacts_.back().end = time;
    if (contacts_.empty() || contacts_.back().feet != feet) {
      contacts_.push_back({feet, time, time});
    }
    states_.push_back(x);
  }
  if (states_.size() < 2) throw std::runtime_error("no motion in " + path);
  // The last row only ends the contact before it.
  if (contacts_.back().start == contacts_.back().end) contacts_.pop_back();

  // Velocities, from the rows before and after.
  const std::vector<Eigen::VectorXd> rows = states_;
  for (size_t k = 0; k < rows.size(); ++k) {
    const Eigen::VectorXd& before = rows[k == 0 ? 0 : k - 1];
    const Eigen::VectorXd& after = rows[std::min(k + 1, rows.size() - 1)];
    Eigen::VectorXd step(kTangent);
    States()->Difference(before, after, step);
    states_[k].segment(kNq, kNv) = step.head(kNv) / step[kTangent - 1];
  }
}

Eigen::VectorXd Reference::At(double time, Eigen::VectorXd* rate) const {
  const double start = states_[0][kPoint - 1];
  const double length = states_[1][kPoint - 1] - start;
  const double s = (time - start) / length;
  const Index k =
      std::clamp<Index>(static_cast<Index>(s), 0, states_.size() - 2);
  Eigen::VectorXd x(kPoint), step(kTangent);
  States()->Difference(states_[k], states_[k + 1], step);
  States()->Integrate(states_[k], (s - k) * step, x);
  if (rate != nullptr) *rate = step / length;
  return x;
}

}  // namespace g1
