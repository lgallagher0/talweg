"""Solving, results, observers, and Python's lock."""

import _thread
import gc
import threading
import time
import unittest

import casadi as ca
import numpy as np
import slop


def valley(n=2, config=None):
  """A solver for Rosenbrock's function in n variables, which takes long for a
  large n and L-BFGS."""
  x = ca.SX.sym("x", n)
  f = ca.sumsqr(10 * (x[1:] - x[:-1]**2)) + ca.sumsqr(1 - x[:-1])
  builder = slop.NlpBuilder()
  builder.AddObjective("valley", slop.Casadi(ca.Function("valley", [x], [f])),
                       [builder.AddVariables(n)])
  return slop.Solver.Create(builder.Build(), config or slop.presets.Newton())


def endless():
  config = slop.presets.Newton()
  config.curvature = slop.LBfgs(memory=1)
  config.max_iterations = 10**9
  config.max_seconds = 30.0
  config.tolerances = slop.Tolerances(1e-300, 1e-300, 1e-300)
  return valley(2000, config), -np.ones(2000)


def cart(num_steps=10):
  x, u = ca.SX.sym("x", 2), ca.SX.sym("u")
  step = ca.Function("step", [x, u], [ca.vertcat(x[0] + 0.1 * x[1],
                                                 x[1] + 0.1 * u)])
  stage = slop.StageBuilder(slop.Euclidean(2), 1)
  stage.SetDynamics(slop.Casadi(step))
  stage.AddResidual("x", slop.Casadi(ca.Function("x", [x], [x])))
  stage.AddResidual("u", slop.Casadi(ca.Function("u", [x, u], [0.1 * u])))
  stage.SetControlBounds(slop.Bounds(-5.0, 5.0))
  last = slop.StageBuilder(slop.Euclidean(2), 0)
  last.AddResidual("x", slop.Casadi(ca.Function("x", [x], [10 * x])))
  problem = slop.OcpProblem([1.0, 0.0])
  problem.AddStages(stage.Build(), num_steps)
  problem.AddStage(last.Build())
  return problem


class ResultTest(unittest.TestCase):

  def test_launch_velocity(self):
    problem = cart()
    problem.FreeInitialState([1])
    solver = slop.Solver.Create(problem, slop.presets.InteriorPoint())
    guess = solver.MakeTrajectory()
    np.testing.assert_array_equal(guess.state(0), [1.0, 0.0])
    result = solver.Solve(guess)
    self.assertEqual(result.status, slop.SolveStatus.Converged)
    position, speed = result.solution.state(0)
    self.assertAlmostEqual(position, 1.0)
    self.assertLess(speed, -0.1)
    self.assertEqual(len(result.solution.initial_multipliers()), 1)

  def test_leaves_out_gains(self):
    config = slop.presets.InteriorPoint()
    self.assertTrue(config.feedback_gains)
    config.feedback_gains = False
    solver = slop.Solver.Create(cart(), config)
    result = solver.Solve(solver.MakeTrajectory())
    self.assertEqual(result.status, slop.SolveStatus.Converged)
    self.assertEqual(len(result.gains), 0)

  def test_reads_everything(self):
    solver = slop.Solver.Create(cart(), slop.presets.InteriorPoint())
    result = solver.Solve(solver.MakeTrajectory())
    self.assertEqual(result.status, slop.SolveStatus.Converged)
    solution = result.solution
    self.assertEqual(solution.num_stages(), 11)
    for k in range(10):
      x, u = solution.state(k), solution.control(k)
      np.testing.assert_allclose(
          solution.state(k + 1), [x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]],
          atol=1e-6)
      self.assertEqual(result.gains[k].shape, (1, 2))
      self.assertEqual(solution.dynamics_multipliers(k).shape, (2,))
    self.assertEqual(solution.control(10).shape, (0,))
    self.assertEqual(solution.lambda_.shape, (22,))
    self.assertIsInstance(result.config.subproblem, slop.Riccati)
    self.assertLess(result.residuals.primal, 1e-6)
    self.assertGreater(result.stats.evaluations.jacobian, 0)
    self.assertGreater(result.stats.seconds.total(), 0.0)
    self.assertIn("converged after", repr(result))
    with self.assertRaises(IndexError):
      solution.state(11)

  def test_views_outlive_everything(self):
    solver = slop.Solver.Create(cart(), slop.presets.InteriorPoint())
    result = solver.Solve(solver.MakeTrajectory())
    state = result.solution.state(3)
    before = state.copy()
    result.solution.ShiftHorizon()
    np.testing.assert_array_equal(result.solution.state(2), before)
    np.testing.assert_array_equal(state, before)
    result.solution.x = np.zeros(result.solution.x.size)
    del result, solver
    gc.collect()
    junk = [np.random.rand(32) for _ in range(1000)]
    np.testing.assert_array_equal(state, before)
    del junk

  def test_views_write(self):
    guess = cart().MakeTrajectory()
    guess.state(2)[:] = 7, 8
    guess.control(2)[0] = 9
    np.testing.assert_array_equal(guess.x[6:9], [7, 8, 9])
    with self.assertRaisesRegex(ValueError, "x has 32 entries, not 3"):
      guess.x = [1, 2, 3]
    with self.assertRaisesRegex(ValueError, "no multipliers"):
      guess.dynamics_multipliers(0)

  def test_control_loop(self):
    solver = slop.Solver.Create(cart(), slop.presets.InteriorPoint())
    cold = solver.Solve(solver.MakeTrajectory())
    solver.SetInitialState([1.01, 0.0])
    warm = solver.Solve(cold.solution)
    self.assertEqual(warm.status, slop.SolveStatus.Converged)
    self.assertLess(warm.stats.iterations, cold.stats.iterations)
    # To first order, the gains know the answer.
    before = cold.solution.x.copy()
    np.testing.assert_allclose(solver.Feedback(cold, 0, [1.01, 0.0]),
                               warm.solution.control(0), atol=1e-3)
    np.testing.assert_array_equal(cold.solution.x, before)
    with self.assertRaisesRegex(ValueError, "no stage 11"):
      solver.Feedback(cold, 11, [0, 0])
    guess = warm.solution
    solver.ShiftHorizon(guess=guess)
    self.assertEqual(solver.Solve(guess).status, slop.SolveStatus.Converged)

  def test_one_problem_for_several_methods(self):
    problem = cart()
    objectives = [
        slop.Solver.Create(problem, preset()).Solve(problem.MakeTrajectory())
        .objective for preset in (slop.presets.InteriorPoint,
                                  slop.presets.ProximalAl, slop.presets.FilterSqp)
    ]
    np.testing.assert_allclose(objectives, objectives[0], rtol=1e-5)

  def test_refuses(self):
    config = slop.presets.InteriorPoint()
    config.threads = 4
    with self.assertRaisesRegex(ValueError, "threads: .*Set threads = 1"):
      slop.Solver.Create(cart(), config)
    self.assertEqual([i.field for i in slop.CheckConfig(cart(), config)],
                     ["threads"])
    with self.assertRaisesRegex(ValueError, "Riccati|OcpProblem"):
      valley(config=slop.presets.Ddp())
    with self.assertRaisesRegex(ValueError, "size 2, not 3"):
      slop.Solver.Create(cart(), slop.presets.InteriorPoint()).SetInitialState(
          [1, 2, 3])
    result = valley().Solve([1.0])
    self.assertEqual(result.status, slop.SolveStatus.NumericalFailure)
    self.assertNotEqual(result.message, "")


class ObserverTest(unittest.TestCase):

  def test_history(self):

    class History(slop.Observer):

      def interest(self):
        return slop.Interest.Iterations | slop.Interest.Trials

      def OnStart(self, view):
        self.size, self.views, self.trials = view.num_variables, [], 0

      def OnTrial(self, view):
        self.trials += 1

      def OnIteration(self, view):
        self.views.append(view)
        if len(self.views) == 4:
          return slop.Action.Stop

      def OnFinish(self, result):
        self.result = result

    history, trace = History(), slop.TraceRecorder()
    solver = valley()
    solver.AddObserver(history)
    solver.AddObserver(trace)
    result = solver.Solve([-1.2, 1.0])
    self.assertEqual(result.status, slop.SolveStatus.Stopped)
    self.assertEqual(history.result.status, result.status)
    self.assertEqual(history.size, 2)
    self.assertGreaterEqual(history.trials, 3)
    self.assertEqual([v.iteration for v in history.views], [0, 1, 2, 3])
    np.testing.assert_array_equal(history.views[0].x, [-1.2, 1.0])
    np.testing.assert_array_equal(history.views[3].x, result.solution.x)
    self.assertEqual([row.view.objective for row in trace.rows()],
                     [v.objective for v in history.views])
    self.assertEqual(len(trace.ToCsv().splitlines()), 5)
    solver.RemoveObserver(history)
    self.assertEqual(solver.Solve([-1.2, 1.0]).status, slop.SolveStatus.Converged)

  def test_exceptions(self):

    class Broken(slop.Observer):

      def OnIteration(self, view):
        if view.iteration == 2:
          raise KeyError("here")

    observer, solver = Broken(), valley()
    solver.AddObserver(observer)
    with self.assertRaisesRegex(KeyError, "here"):
      solver.Solve([-1.2, 1.0])
    solver.RemoveObserver(observer)
    self.assertEqual(solver.Solve([-1.2, 1.0]).status, slop.SolveStatus.Converged)

  def test_only_actions_stop(self):

    class Yes(slop.Observer):

      def OnIteration(self, view):
        return True

    solver = valley()
    solver.AddObserver(Yes())
    with self.assertRaisesRegex(TypeError, "Action or None, not True"):
      solver.Solve([-1.2, 1.0])

  def test_printer(self):
    lines = []
    solver = valley()
    solver.AddObserver(slop.ProgressPrinter(lines.append, every=1000))
    solver.Solve([-1.2, 1.0])
    self.assertIn("converged", "\n".join(lines))


class LockTest(unittest.TestCase):

  def test_ctrl_c(self):
    solver, guess = endless()
    timer = threading.Timer(0.3, _thread.interrupt_main)
    start = time.monotonic()
    timer.start()
    with self.assertRaises(KeyboardInterrupt):
      solver.Solve(guess)
    self.assertLess(time.monotonic() - start, 10.0)
    # The solver is as good as new.
    solver.SetLimits(3)
    self.assertEqual(solver.Solve(guess).stats.iterations, 3)

  def test_other_threads(self):
    """They run during a solve, but cannot use the same solver."""
    solver, guess = endless()
    seen = []

    def other():
      time.sleep(0.2)
      try:
        solver.Solve(guess)
      except RuntimeError as error:
        seen.append(str(error))
      _thread.interrupt_main()

    thread = threading.Thread(target=other)
    thread.start()
    with self.assertRaises(KeyboardInterrupt):
      solver.Solve(guess)
    thread.join()
    self.assertRegex(seen[0], "this solver is running")

  def test_functions_cannot_use_the_solver(self):
    builder = slop.NlpBuilder()
    solvers = []
    builder.AddObjective(
        "f", slop.Function(1, lambda x: solvers[0].Solve(x).objective),
        [builder.AddVariables(1)])
    solvers.append(slop.Solver.Create(builder.Build(), slop.presets.Newton()))
    with self.assertRaisesRegex(RuntimeError, "this solver is running"):
      solvers[0].Solve([1.0])


if __name__ == "__main__":
  unittest.main()
