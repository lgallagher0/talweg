"""Terms from CasADi and from plain Python."""

import unittest

import casadi as ca
import numpy as np
import talweg as tw


def solve_ocp(rate, cost, final, config=None):
  """A unit mass reaches 1 in a free time p[0]."""
  stage = tw.StageBuilder(tw.Euclidean(2), 1, num_parameters=1)
  stage.SetDynamics(tw.Integrate(rate, tw.StepLength.Parameter(0, 0.1)))
  stage.AddCost("cost", cost)
  stage.SetControlBounds(tw.Bounds(-2.0, [3.0]))
  last = tw.StageBuilder(tw.Euclidean(2), 0, 1)
  last.AddConstraint("final", final, tw.Equal([1.0, 0.0]))
  problem = tw.OcpProblem([0, 0])
  problem.AddStages(stage.Build(), 10)
  problem.AddStage(last.Build())
  problem.SetParameterBounds(tw.Bounds(lower=0.1))
  guess = problem.MakeTrajectory()
  guess.parameters()[:] = 1.0
  for k in range(11):
    guess.state(k)[:] = 0.1 * k, 0.3
  errors = tw.CheckDerivatives(problem, guess)
  solver = tw.Solver.Create(problem, config or tw.presets.InteriorPoint())
  return solver.Solve(guess), errors


class FunctionsTest(unittest.TestCase):

  def test_casadi_and_python_agree(self):
    results = []
    for symbol in (ca.SX.sym, ca.MX.sym):
      x, u, p = symbol("x", 2), symbol("u"), symbol("p")
      results.append(solve_ocp(
          tw.Casadi(ca.Function("rate", [x, u], [ca.vertcat(x[1], u)])),
          tw.Casadi(ca.Function("cost", [x, u, p], [0.1 * p * (1 + u**2)])),
          tw.Casadi(ca.Function("final", [x], [x]))))
    rate = tw.Function(2, lambda x, u: [x[1], u[0]],
                       lambda x, u: [[0, 1, 0], [0, 0, 1]],
                       lambda x, u, w: np.zeros((3, 3)))
    final = tw.Function(2, lambda x: x, lambda x: np.eye(2))
    results.append(solve_ocp(
        rate,
        tw.Function(
            1, lambda x, u, p: 0.1 * p * (1 + u**2),
            lambda x, u, p: [0, 0, 0.2 * p[0] * u[0], 0.1 * (1 + u[0]**2)],
            lambda x, u, p, w: 0.2 * w[0] * np.array(
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, p[0], 0], [0, 0, u[0], 0]])
        ), final))
    # Finite differences.
    results.append(solve_ocp(
        rate, tw.Function(1, lambda x, u, p: 0.1 * p * (1 + u**2)), final))
    for result, errors in results:
      self.assertEqual(errors, [])
      self.assertEqual(result.status, tw.SolveStatus.Converged)
      np.testing.assert_allclose(result.solution.x, results[0][0].solution.x,
                                 atol=1e-4)
    # Exact derivatives give the same iterations.
    self.assertEqual(results[0][0].stats.iterations,
                     results[2][0].stats.iterations)

  def test_wrong_derivative(self):
    builder = tw.NlpBuilder()
    x, y = builder.AddVariables(1), builder.AddVariables(2)
    builder.AddObjective(
        "f", tw.Function(1, lambda x, y: x * y[1], lambda x, y: [y[1], 0, 1]),
        [x, y])
    errors = tw.CheckDerivatives(builder.Build(), [3, 4, 5])
    self.assertEqual([(e.variable, e.analytic, round(e.numeric)) for e in errors
                      if e.function == "objective"], [("x[2]", 1.0, 3.0)])
    self.assertIn("finite differences", str(errors[0]))

  def test_manifold(self):
    # The orientation closest to two, in coordinates of quaternions.
    q = ca.SX.sym("q", 4)
    a, b = np.array([0, 0, 0, 1.0]), np.array([0, 0, 0.6, 0.8])
    builder = tw.NlpBuilder()
    block = builder.AddVariables(tw.UnitQuaternion())
    f = ca.Function("f", [q], [-ca.dot(q, a)**2 - ca.dot(q, b)**2])
    builder.AddObjective("f", tw.Casadi(f), [block])
    problem = builder.Build()
    self.assertEqual(tw.CheckDerivatives(problem, [0.6, 0, 0, 0.8]), [])
    result = tw.Solver.Create(problem, tw.presets.InteriorPoint()).Solve(a)
    np.testing.assert_allclose(result.solution.x,
                               (a + b) / np.linalg.norm(a + b), atol=1e-5)
    manifold = tw.UnitQuaternion()
    np.testing.assert_allclose(
        manifold.Integrate(a, manifold.Difference(a, b)), b)

  def test_undefined_shortens_the_step(self):
    x = ca.SX.sym("x")
    functions = [
        tw.Casadi(ca.Function("f", [x], [x - ca.log(x)])),
        tw.Function(1, lambda x: x - np.log(x) if x[0] > 0 else np.nan,
                    lambda x: 1 - 1 / x),
    ]
    for f in functions:
      builder = tw.NlpBuilder()
      builder.AddObjective("f", f, [builder.AddVariables(1)])
      solver = tw.Solver.Create(builder.Build(), tw.presets.Newton())
      result = solver.Solve([4.0])
      self.assertEqual(result.status, tw.SolveStatus.Converged)
      self.assertAlmostEqual(result.solution.x[0], 1.0, places=5)

  def test_mistakes_in_functions(self):
    x = ca.SX.sym("x", 3)
    with self.assertRaisesRegex(ValueError, "one output"):
      tw.Casadi(ca.Function("f", [x], [x, x]))
    with self.assertRaises(TypeError):
      tw.Casadi(lambda x: x)
    good = tw.Casadi(ca.Function("good", [ca.SX.sym("x", 2)], [0]))
    wrong = tw.Casadi(ca.Function("wrong", [x], [x[0]]))
    stage = tw.StageBuilder(tw.Euclidean(2), 1)
    stage.AddCost("good", good)
    stage.Build().Validate()
    stage.AddCost("cost", wrong)
    with self.assertRaisesRegex(
        ValueError, "input 0 of wrong has 3 entries, but gets 2"):
      stage.Build().Validate()
    stage = tw.StageBuilder(tw.Euclidean(2), 1)
    stage.AddCost("cost", tw.Function(1, lambda x, u, p, q: 0.0))
    with self.assertRaisesRegex(ValueError, "takes more inputs"):
      stage.Build().Validate()

  def test_exceptions_name_the_term(self):
    def broken(x):
      return 1 / 0

    def solve(term):
      builder = tw.NlpBuilder()
      builder.AddObjective("my cost", term, [builder.AddVariables(2)])
      tw.Solver.Create(builder.Build(), tw.presets.Newton()).Solve([1, 2])

    with self.assertRaises(ZeroDivisionError) as caught:
      solve(tw.Function(1, broken))
    self.assertEqual(caught.exception.__notes__,
                     ['in the term "my cost", function broken'])
    with self.assertRaisesRegex(ValueError, r"shape \(3\), but needs \(1, 2\)"):
      solve(tw.Function(1, lambda x: x[0], lambda x: [1, 2, 3]))
    with self.assertRaisesRegex(TypeError, "returned None"):
      solve(tw.Function(1, lambda x: None))

    stage = tw.StageBuilder(tw.Euclidean(1), 1)
    stage.SetDynamics(tw.Integrate(tw.Function(1, broken), 0.1))
    problem = tw.OcpProblem([0.0])
    problem.AddStages(stage.Build(), 3)
    problem.AddStage(tw.StageBuilder(tw.Euclidean(1), 0).Build())
    solver = tw.Solver.Create(problem, tw.presets.InteriorPoint())
    with self.assertRaises(ZeroDivisionError) as caught:
      solver.Solve(solver.MakeTrajectory())
    self.assertEqual(caught.exception.__notes__,
                     ['in the term "rate", function broken, stage 0'])


if __name__ == "__main__":
  unittest.main()
