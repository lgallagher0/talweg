# Getting started

We'll swing a pendulum upright in four seconds. The pendulum starts and ends at rest.
Motor torque must stay between −5 and 5.

Clone the repository and enter the checkout.

```sh
git clone https://github.com/lgallagher0/talweg.git slop
cd slop
```

## Install and run

```{include} ../README.md
:start-after: "## Build"
:end-before: "## Pendulum swing-up"
```

## Read the model

The state has two components, angle and angular velocity. At angle zero the
pendulum hangs straight down. At π radians it points up. Gravity contributes
`−9.81 sin(angle)` to the angular acceleration.

`````{tab-set}
````{tab-item} C++
:sync: cpp

```{literalinclude} ../examples/pendulum.cc
:language: cpp
```
````
````{tab-item} Python
:sync: python

```{literalinclude} ../examples/python/pendulum.py
:language: python
```
````
`````

`AddResidual` makes large torques expensive. `SetControlBounds` caps the
torque even when a stronger push would reduce the total cost. The terminal
stage fixes the angle at π and the angular velocity at zero.

The grid divides four seconds into 50 intervals. Each interval has one torque
and two Runge–Kutta steps. That gives 51 states including the endpoint, so
`state(25)` is the midpoint. Its first entry is the angle in radians.

## Check the result

`ProgressPrinter` reports the cost and constraint errors at each iteration.
On a reference run, the solver converged in 50 iterations with a cost of
12.63 and a midpoint angle of −1.368 radians. A lower cost early
in the run can mean that the trajectory still misses the target.

In C++, check `solver.ok()` before dereferencing the result of `Create`.
In Python, an invalid model or configuration raises `ValueError`. Once the
solver runs, inspect `result.status` and [the residuals](guide/methods.md#when-a-solve-ends).

```{raw} html
<a class="viewer" href="visuals/index.html#pendulum"><img src="_static/posters/pendulum.jpg" width="1280" height="720" alt="Pendulum positions over four seconds, ending upright"></a>
```

## Change the grid

Try 25 intervals with four steps each. The integrator still takes 100 steps,
but the motor can change torque only every 160 milliseconds. Compare the cost
and the midpoint angle. With an odd number of intervals, two seconds falls
between stored states, so use the states on either side to see the change.

For another comparison, run the [continuous-time example](https://github.com/lgallagher0/talweg/blob/main/examples/python/continuous_time.py).
It also places a bound on angular velocity.
