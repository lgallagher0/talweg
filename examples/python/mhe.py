"""Moving horizon estimation of a drifting sensor bias, as in ../mhe.cc."""

import math

import slop

INTERVALS = 4
READINGS = [1.2, 0.7, 1.3, 1.6, 0.9, 1.8, 2.1, 1.7, 2.4]

# Residuals read these values at each solve.
window = [0.0] * (INTERVALS + 1)
prior = 0.0
problem = slop.OcpProblem([0.0])
problem.FreeInitialState()
for k in range(INTERVALS + 1):
  stage = slop.StageBuilder(slop.Euclidean(1), int(k < INTERVALS))
  if k == 0:
    stage.AddResidual("arrival", slop.Function(
        1, lambda x: x - prior, lambda x: [1.0]))
  stage.AddResidual("reading", slop.Function(
      1, lambda x, i=k: x - window[i], lambda x: [1.0]))
  if k < INTERVALS:
    # The unknown process disturbance occupies the control slot.
    stage.SetDynamics(slop.Function(
        1, lambda x, w: x + w, lambda x, w: [1.0, 1.0]))
    stage.AddResidual("process", slop.Function(
        1, lambda x, w: math.sqrt(2) * w, lambda x, w: [0.0, math.sqrt(2)]))
  problem.AddStage(stage.Build())

solver = slop.Solver.Create(problem, slop.presets.InteriorPoint())
guess = solver.MakeTrajectory()
print("sample  reading  smoothed_start  current")
filtered = prior
for t, reading in enumerate(READINGS):
  # Independent check using all readings. Prior and sensor variances are 1.
  # Observing halves the variance, then process noise adds 1/2 back.
  filtered = (filtered + reading) / 2
  if t < INTERVALS:
    continue
  window[:] = READINGS[t - INTERVALS:t + 1]
  result = solver.Solve(guess)
  assert result.status == slop.SolveStatus.Converged
  current = result.solution.state(INTERVALS)[0]
  print(f"{t:6d} {reading:8.2f} {result.solution.state(0)[0]:15.5f} {current:8.5f}")
  assert abs(current - filtered) < 1e-6

  # Fold only the departing reading into the prior for the next window.
  prior = (prior + window[0]) / 2
  guess = result.solution
  guess.ShiftHorizon()
