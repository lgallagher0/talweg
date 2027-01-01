// What the DDP family plugs into the solver.

#pragma once

#include <memory>

#include "slop/solver/config.h"
#include "slop/solver/strategies.h"

namespace slop {

// Applies a step by simulating forward with the feedback gains. With
// k_k = du_k - K_k dx_k - Kp_k dp from the step, and e_k = x_k(new) (-) x_k:
//
//   u_k(new)     = u_k + alpha k_k + K_k e_k + Kp_k alpha dp
//   x_{k+1}(new) = f_k(x_k(new), u_k(new)) (+) -(1 - alpha) gap_k
//
// where gap_k = f_k(x_k, u_k) (-) x_{k+1} are the current dynamics rows. For
// alpha -> 0 this is the linear step, so the merit function's slope and
// StepModel hold for it too. Without gaps it is the rollout of iLQR and DDP,
// and with them that of FDDP (Mastalli et al., 2020). With box_controls,
// u_k(new) is clamped to the control bounds before the dynamics use it.
//
// Multipliers take the linear step. A later state with equal bounds is a
// penalized constraint if equalities and inequalities both use an augmented
// Lagrangian. Otherwise it stays where it is, and the difference from the
// simulated state is a gap.
std::unique_ptr<StepApplier> MakeRollout(const NonlinearRollout& options);

}  // namespace slop
