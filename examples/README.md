# Examples

Each program is complete, prints its result and is run by every `tools/tw check`.
`tools/tw run example_nlp` builds and runs the first one.

| Program | What it shows |
| --- | --- |
| [pendulum.cc](pendulum.cc) | Optimal control in continuous time. Its core is in the [README](../README.md) |
| [nlp.cc](nlp.cc) | A small nonlinear program with bounds and constraints, derivatives by automatic differentiation |
| [swing_up.cc](swing_up.cc) | Optimal control of a pendulum by three methods, with one line changed |
| [continuous_time.cc](continuous_time.cc) | The pendulum from an equation of motion, a cost per second and a limit at all times, on three grids |
| [mpc.cc](mpc.cc) | Model predictive control: measure, solve from the last plan, apply, shift |
| [robust_fit.cc](robust_fit.cc) | Least squares with a robust loss and a constraint |
| [observer.cc](observer.cc) | An observer of your own that collects data for a plot |
| [find_package](find_package) | `pendulum.cc` as a project of its own that uses an installed talweg |

[python](python) has `pendulum`, `nlp`, `robust_fit`, `continuous_time` and `mpc` in Python.
They print the same numbers, which `tools/tw test python -p python` checks.
