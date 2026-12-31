# Gallery

Seven motions planned by talweg, all with the preset `InteriorPoint`. A click on a picture
opens it in 3D, which loads up to 3 MB. Drag, or press the arrow keys, to turn the view.

| Motion | Iterations | Time |
| --- | --- | --- |
| [A jump forward](#a-jump-forward) | 27 | 0.17 s |
| [A step forward](#a-step-forward) | 12 | 0.18 s |
| [Flying between spheres](#flying-between-spheres) | 37 | 0.028 s |
| [One metre ahead on one leg](#one-metre-ahead-on-one-leg) | 2,226 in 8 solves | 1.4 s |
| [A pendulum with a weak motor](#a-pendulum-with-a-weak-motor) | 23 | 0.002 s |

Each answer passes a separate check of the optimality conditions at 1e-6. The times are
from one run on an Apple M4 that was also doing other work. `visuals/make.py` in the
[repository](https://github.com/lgallagher0/talweg/blob/main/visuals/make.py) solves the
problems again. *Reaching between bars* and *Two arms swap sides* were solved with an
earlier version of talweg, so they have no numbers here.

## Reaching between bars

```{raw} html
<a class="viewer" href="visuals/index.html#arm_shelf"><img src="_static/posters/arm_shelf.jpg" width="1280" height="720" loading="lazy" alt="A robot arm with its hand between two bars of a rack"></a>
```

A Panda arm takes its hand out of one compartment of a rack and into the one below, in
2.5 seconds and with limited torques. The guess leads straight through the bars, so the
solver has to find the way around them by itself. The slider "Iteration" shows how the
plan changes. The pale posts are decoration; the problem has only the bars.

## A jump forward

```{raw} html
<a class="viewer" href="visuals/index.html#go2_jump"><img src="_static/posters/go2_jump.jpg" width="1280" height="720" loading="lazy" alt="A robot with four legs in the middle of a jump"></a>
```

A Unitree Go2 jumps 25 cm ahead and turns a little. The model is that of the whole body,
and in the air no force can correct the motion: the legs have to give the body the right
speed and rotation before. The times of take-off and landing are given. The
arrows are the forces of the ground on the feet.

## A step forward

```{raw} html
<a class="viewer" href="visuals/index.html#g1_step"><img src="_static/posters/g1_step.jpg" width="1280" height="720" loading="lazy" alt="A humanoid robot with one foot in the air"></a>
```

A Unitree G1 with 23 joints moves its weight to the right foot, puts the left one down
25 cm ahead and comes to rest over both. Each stage is large, with the angles and speeds
of all joints as states, and the forces have to stay inside the friction cones and the
edges of the soles. Which foot stands when is given.

## Two arms swap sides

```{raw} html
<a class="viewer" href="visuals/index.html#arms_cross"><img src="_static/posters/arms_cross.jpg" width="1280" height="720" loading="lazy" alt="Two robot arms that reach past each other under a beam"></a>
```

Two UR5 arms face each other and exchange the places of their hands. A beam keeps them from
passing one above the other, and they have to stay 25 mm apart. The
guess goes through poses that are free of collisions, in which both arms draw back; the
solver makes one motion out of them that obeys the limits.

## Flying between spheres

```{raw} html
<a class="viewer" href="visuals/index.html#quadrotor"><img src="_static/posters/quadrotor.jpg" width="1280" height="720" loading="lazy" alt="The path of a quadrotor between six spheres, from above"></a>
```

A quadrotor flies 5 m through three rows of spheres and turns by 120 degrees, in 2.4
seconds. It can only push along its own axis, so it has to tilt to go sideways. The guess
is a straight line through the spheres. The ground is decoration.

## One metre ahead on one leg

```{raw} html
<a class="viewer" href="visuals/index.html#hopper"><img src="_static/posters/hopper.jpg" width="1280" height="720" loading="lazy" alt="A box on one leg, with the path of its foot"></a>
```

Nobody tells this robot when to touch the ground. That a force acts only where the foot
touches is a constraint too, a product that has to be zero, and talweg has no special
treatment for it. The product is allowed to be large at first and then less
and less, in eight solves that each start from the answer before. The first two stopped
without converging; the last one did converge.

## A pendulum with a weak motor

```{raw} html
<a class="viewer" href="visuals/index.html#pendulum"><img src="_static/posters/pendulum.jpg" width="1280" height="720" loading="lazy" alt="A pendulum standing upright at the end of its path"></a>
```

The program of [Getting started](getting_started.md#a-first-program). The motor has about
half the torque that it takes to hold the pendulum level. Time runs to the right.

## Models and licenses

The meshes of the Panda, Go2, G1 and UR5 belong to others. Their licenses, and what was
changed, are in [LICENCES.md](https://github.com/lgallagher0/talweg/blob/main/visuals/LICENCES.md).
The quadrotor, the hopper and the pendulum are our own drawings.
