# Examples

Follow the [build instructions](../README.md#build) first. Run these commands
from the repository root. For Python, activate the environment and set
`PYTHONPATH` as shown in the build instructions.

```sh
cmake --build build/release --target example_nlp
./build/release/examples/example_nlp
python examples/python/nlp.py
```

Replace `nlp` with another example name to run it.

| Example | What to look for | Source |
| --- | --- | --- |
| `nlp` | A four-variable objective with a product constraint and a fixed squared norm | [C++](nlp.cc) · [Python](python/nlp.py) |
| `robust_fit` | The effect of a Huber loss on two outliers | [C++](robust_fit.cc) · [Python](python/robust_fit.py) |
| `pendulum` | A terminal angle and speed enforced after four seconds | [C++](pendulum.cc) · [Python](python/pendulum.py) |
| `continuous_time` | How the integration scheme and control grid affect a motion | [C++](continuous_time.cc) · [Python](python/continuous_time.py) |
| `box_ddp` | A lane change with hard yaw rate and acceleration limits, with and without AL comfort constraints | [C++](box_ddp.cc) · [Models](box_problems.h) |
| `mpc` | Replanning from a measured state while reusing the previous trajectory | [C++](mpc.cc) · [Python](python/mpc.py) |
| `mhe` | Estimating a drifting bias with a free start and an arrival cost | [C++](mhe.cc) · [Python](python/mhe.py) |
| `swing_up` | Three solvers applied to the same control problem | [C++](swing_up.cc) |
| `cart_pole` | A cart on a short rail swings up one link, then two, with a limit on the force | [C++](cart_pole.cc) |
| `observer` | Recording cost and distance to the solution at every iteration | [C++](observer.cc) |
| [`g1_hurdle`](g1_hurdle) | A humanoid jumps over a hurdle. Terms share one call of Pinocchio, and the motion is checked inside each control interval | [C++](g1_hurdle/problem.cc) |

### Humanoid over a hurdle

A Unitree G1 with 23 motors follows a recorded jump of two seconds.
[`problem.cc`](g1_hurdle/problem.cc) builds the problem from phases with
different feet on the ground. `AddMotion` builds one phase.

- `Phase::Share` computes the robot's dynamics once at each point. The rate,
  the grip of the feet and all distances read the result.
- `.steps = 4` computes and checks the motion every 10 ms or sooner, while the
  torques change every 40 ms or sooner.

The example needs the headers of Pinocchio 4. Without them it is skipped. See its
[CMake file](g1_hurdle/CMakeLists.txt) for the installation, then run

```sh
tools/tw build -p release example_g1_hurdle
build/release/examples/example_g1_hurdle        # 40 ms, 4 steps
build/release/examples/example_g1_hurdle 10 1   # 10 ms, 1 step
```

| Longest interval | Steps | Intervals | Iterations | Seconds | Result |
| --- | --- | --- | --- | --- | --- |
| 40 ms | 4 | 55 | 92 | 4.9 | Converged |
| 10 ms | 1 | 205 | 107 | 9.8 | Acceptable |
| 40 ms | 1 | 55 | 400 | 11.8 | Iteration limit |

Times are medians of three solves with four threads on an AMD EPYC 9R14.
With a separate `RobotPoint` for each term, the first row takes 6.7 s.
"Acceptable" means that the solver stopped short of its tolerances. In a
simulation with 1 ms steps, the feet keep their grip in the first plan. In the
second they lose it at the end of some intervals.

The poses in [`jump.txt`](g1_hurdle/support/jump.txt) are made from a recording
of the Ohio State University, under CC BY 3.0.

The [standalone CMake project](find_package) shows how to link an application
against an installed copy of slop.
