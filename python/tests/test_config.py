"""Configs: every setting of C++ is there, and options behave like Python."""

import copy
import pathlib
import pickle
import re
import unittest

import talweg as tw

ROOT = pathlib.Path(__file__).resolve().parents[2]


class ConfigTest(unittest.TestCase):

  def test_every_setting_of_every_option(self):
    # The text comes from C++ and lists all settings that are in use.
    options = {
        field: [c for c in vars(tw).values() if isinstance(c, type)
                and self.accepts(field, c)]
        for field in ("curvature", "mechanism", "acceptance", "relaxation",
                      "step", "subproblem", "equalities", "dynamics",
                      "inequalities", "convexification", "scaling")
    }
    for field, classes in options.items():
      self.assertGreaterEqual(len(classes), 2, field)
      for option in classes:
        config = tw.SolverConfig(**{field: option()})
        for line in tw.ToText(config).splitlines():
          key, _, text = line.partition(": ")
          value = config
          for name in key.rstrip(":").split("."):
            value = getattr(value, name)
          if isinstance(value, bool):
            self.assertEqual(text, str(value).lower())
          elif isinstance(value, (int, float)):
            self.assertEqual(float(text), value)
        self.assertEqual(tw.ConfigFromText(str(config)), config)

  @staticmethod
  def accepts(field, option):
    try:
      setattr(tw.SolverConfig(), field, option())
    except TypeError:
      return False
    return True

  def test_every_preset(self):
    header = (ROOT / "talweg/solver/presets.h").read_text()
    names = set(re.findall(r"^SolverConfig (\w+)\(\);", header, re.M))
    self.assertGreater(len(names), 5)
    self.assertEqual(names,
                     {n for n in vars(tw.presets) if not n.startswith("_")})

  def test_change_parts(self):
    config = tw.presets.InteriorPoint()
    config.tolerances.primal = 1e-8
    config.inequalities.mu0 = 0.01
    self.assertIn("tolerances.primal: 1e-08", str(config))
    self.assertIn("inequalities.mu0: 0.01", str(config))
    # An option that was replaced stays usable, and is no longer part of it.
    old = config.inequalities
    config.inequalities = tw.Exact()
    old.mu0 = 0.5
    self.assertEqual(config.inequalities, tw.Exact())
    # Assigning copies, as in C++.
    barrier = tw.Barrier(mu0=0.2)
    config.inequalities = barrier
    barrier.mu0 = 0.3
    self.assertEqual(config.inequalities.mu0, 0.2)

  def test_mistakes(self):
    config = tw.SolverConfig()
    with self.assertRaises(AttributeError):
      config.tolerance = 1.0
    with self.assertRaises(TypeError):
      config.curvature = tw.Barrier()
    with self.assertRaisesRegex(TypeError, "Barrier has no setting mu"):
      tw.Barrier(mu=1.0)
    with self.assertRaisesRegex(TypeError, "mu0 has to be float"):
      tw.Barrier(mu0="big")
    with self.assertRaisesRegex(ValueError, "max_iteration"):
      tw.ConfigFromText("max_iteration: 3")
    scaling = tw.UserScaling(constraints={"a": 2.0}, variables=[1.0, 2.0])
    with self.assertRaises(TypeError):  # It would change a copy.
      scaling.constraints["a"] = 3.0

  def test_copies(self):
    config = tw.presets.Ddp()
    for other in (copy.copy(config), copy.deepcopy(config),
                  pickle.loads(pickle.dumps(config))):
      self.assertEqual(other, config)
      other.max_iterations = 7
      other.convexification.initial = 1.0
      self.assertNotEqual(other, config)
      self.assertEqual(config, tw.presets.Ddp())


if __name__ == "__main__":
  unittest.main()
