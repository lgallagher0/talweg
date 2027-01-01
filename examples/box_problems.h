#pragma once

#include "slop/slop.h"

namespace box_examples {

// The cart from mpc.cc. Vary the force limit to control saturation.
inline slop::OcpProblem Cart(double limit) {
  auto rate = [](auto&& x, auto&& u, auto&& y) {
    y[0] = x[1];
    y[1] = u[0] - 0.2 * x[1] * x[1];
  };
  auto error = [](auto&& x, auto&&, auto&& y) {
    y[0] = x[0] - 1.;
    y[1] = 0.3 * x[1];
  };
  slop::StageBuilder move(slop::Euclidean(2), 1), end(slop::Euclidean(2), 0);
  move.SetDynamics(slop::Integrate(slop::Autodiff(2, rate), 0.1));
  move.AddResidual("error", slop::Autodiff(2, error));
  move.AddResidual("effort", slop::Autodiff(1, [](auto&&, auto&& u, auto&& y) {
                     y[0] = 0.1 * u[0];
                   }));
  move.SetControlBounds({.lower = -limit, .upper = limit});
  end.AddResidual("error", slop::Autodiff(2, error),
                  slop::LeastSquares{.weight = 10.});
  slop::OcpProblem p(Eigen::Vector2d::Zero());
  p.AddStages(*move.Build(), 20);
  p.AddStages(*end.Build(), 1);
  return p;
}

// Lane change while slowing down. State is lateral displacement, heading,
// speed. Controls are yaw rate and longitudinal acceleration. Optional
// comfort limits couple yaw rate to speed and limit lateral overshoot.
inline slop::OcpProblem Lane(bool mixed) {
  auto dynamics = [](auto&& x, auto&& u, auto&& y) {
    using std::sin;
    y[0] = x[0] + 0.1 * x[2] * sin(x[1]);
    y[1] = x[1] + 0.1 * u[0];
    y[2] = x[2] + 0.1 * u[1];
  };
  auto track = [](auto&& x, auto&&, auto&& y) {
    y[0] = x[0] - 3.5;
    y[1] = 2.0 * x[1];
    y[2] = 0.4 * (x[2] - 8.);
  };
  slop::StageBuilder move(slop::Euclidean(3), 2), end(slop::Euclidean(3), 0);
  move.SetDynamics(slop::Autodiff(3, dynamics));
  move.AddResidual("error", slop::Autodiff(3, track));
  move.AddResidual("effort", slop::Autodiff(2, [](auto&&, auto&& u, auto&& y) {
                     y[0] = 0.6 * u[0];
                     y[1] = 0.1 * u[1];
                   }));
  Eigen::Vector2d limit(0.3, 3.);
  move.SetControlBounds({.lower = -limit, .upper = limit});
  if (mixed) {
    move.SetStateBounds(
        {.upper = Eigen::Vector3d(3.55, slop::kInfinity, slop::kInfinity)});
    move.AddConstraint("lateral acceleration",
                       slop::Autodiff(1, [](auto&& x, auto&& u,
                                            auto&& y) { y[0] = x[2] * u[0]; }),
                       {.lower = -3., .upper = 3.});
  }
  end.AddResidual("error", slop::Autodiff(3, track),
                  slop::LeastSquares{.weight = 10.});
  slop::OcpProblem p(Eigen::Vector3d(0., 0., 14.));
  p.AddStages(*move.Build(), 40);
  p.AddStages(*end.Build(), 1);
  return p;
}
// Four independent wheel brakes on a split-friction surface. Controls are
// nonnegative contributions to deceleration in m/s². The left wheels have
// less authority. Differential braking also changes the yaw rate.
inline slop::OcpProblem Brakes() {
  auto advance = [](auto&& x, auto&& u, auto&& y) {
    auto left = u[0] + u[2], right = u[1] + u[3];
    y[0] = x[0] - 0.1 * (left + right);
    y[1] = 0.85 * x[1] + 0.05 * (left - right);
  };
  auto track = [](auto&& x, auto&&, auto&& y) {
    y[0] = x[0] - 5.;
    y[1] = 8. * x[1];
  };
  slop::StageBuilder run(slop::Euclidean(2), 4), end(slop::Euclidean(2), 0);
  run.SetDynamics(slop::Autodiff(2, advance));
  run.SetControlBounds(
      {.lower = 0., .upper = Eigen::Vector4d(1., 2., 0.6, 1.4)});
  run.AddResidual("speed and yaw", slop::Autodiff(2, track));
  run.AddResidual("braking", slop::Autodiff(4, [](auto&&, auto&& u, auto&& y) {
                    for (int i = 0; i < 4; ++i) y[i] = 0.2 * u[i];
                  }));
  end.AddResidual("speed and yaw", slop::Autodiff(2, track),
                  slop::LeastSquares{.weight = 10.});
  slop::OcpProblem p(Eigen::Vector2d(14., 0.));
  p.AddStages(*run.Build(), 35);
  p.AddStages(*end.Build(), 1);
  return p;
}
}  // namespace box_examples
