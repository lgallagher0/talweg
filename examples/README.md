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

The [standalone CMake project](find_package) shows how to link an application
against an installed copy of slop.
