// Reads the links and hinges of a URDF file. Pinocchio can do that too, but
// only with its compiled library and the headers of urdfdom.

#pragma once

#include <set>
#include <string>

#include "pinocchio/multibody.hpp"

namespace g1 {

// The root link moves freely, with the velocities of slop's
// Product({Euclidean(3), UnitQuaternion(), ...}): of its position in the
// world's axes, and of its rotation in its own. `locked` hinges stay at 0.
// Every link becomes a frame.
pinocchio::Model ReadUrdf(const std::string& path,
                          const std::set<std::string>& locked);

}  // namespace g1
