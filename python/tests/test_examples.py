"""The examples print what those in C++ print, and the package is documented."""

import os
import pathlib
import pydoc
import re
import subprocess
import sys
import unittest

import talweg as tw

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUILD = pathlib.Path(os.environ["TALWEG_BUILD_DIR"])
EXAMPLES = sorted((ROOT / "examples/python").glob("*.py"))


def words(command):
  done = subprocess.run(command, text=True, capture_output=True, check=True)
  text = re.sub(r"in \S+ s$", "", done.stdout, flags=re.M)  # Times.
  return text.split()


def number(word):
  try:
    return float(word.strip("(),"))
  except ValueError:
    return None


class ExamplesTest(unittest.TestCase):

  def test_same_output(self):
    self.assertGreaterEqual(len(EXAMPLES), 3)
    for example in EXAMPLES:
      with self.subTest(example.stem):
        expected = words([BUILD / "examples" / f"example_{example.stem}"])
        actual = words([sys.executable, example])
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected):
          x, y = number(a), number(b)
          if x is None or y is None:
            self.assertEqual(a, b)
          else:  # Rounding shows only in residuals that are almost 0.
            self.assertLessEqual(abs(x - y), 1e-3 * abs(y) + 1e-8)

  def test_help(self):
    text = pydoc.plain(pydoc.render_doc(tw.Solver))
    self.assertIn("Solver.Create(problem", text)
    self.assertIn("warm start", text)

  def test_type_hints(self):
    stub = pathlib.Path(tw.__file__).with_name("_talweg") / "__init__.pyi"
    text = stub.read_text()
    compile(text, stub, "exec")
    self.assertIn("def Solve(self, guess: Trajectory) -> SolveResult", text)
    self.assertIn("mu0: float = 0.1", text)


if __name__ == "__main__":
  unittest.main()
