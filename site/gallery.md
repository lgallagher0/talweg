# Motion gallery

Select a motion to play it in 3D. Drag to rotate the view, scroll to zoom,
or pause and move the time slider. Where an iteration slider appears, move
it left to inspect earlier trajectories. The rightmost position plays the
final motion.

## Pendulum swing-up

The motor has four seconds to bring the pendulum upright and stop it. The torque limit rules out a direct lift. Move the iteration slider to compare the initial guess with the final swing.

```{raw} html
<a class="viewer" href="visuals/index.html#pendulum"><img src="_static/posters/pendulum.jpg" width="1280" height="720" loading="lazy" alt="Pendulum swing-up"></a>
```

## Cart-pole swing-up

A force on the cart has four seconds to bring the pole upright and stop both. The joint has no motor, and the cart can move one meter to each side. Move the iteration slider to see how the plan changes from the initial guess.

```{raw} html
<a class="viewer" href="visuals/index.html#cart_pole"><img src="_static/posters/cart_pole.jpg" width="1280" height="720" loading="lazy" alt="Cart-pole swing-up"></a>
```

## Double pendulum swing-up

This is the same cart with a second link on the end of the first. One force has to bring both links upright. In this motion the force and the position of the cart both reach their limits.

```{raw} html
<a class="viewer" href="visuals/index.html#double_pendulum"><img src="_static/posters/double_pendulum.jpg" width="1280" height="720" loading="lazy" alt="Double pendulum swing-up"></a>
```

## Reaching into a shelf

The gripper must move from one opening to another. A straight path intersects a bar, so the arm first withdraws the gripper. The vertical posts provide visual context.

```{raw} html
<a class="viewer" href="visuals/index.html#arm_shelf"><img src="_static/posters/arm_shelf.jpg" width="1280" height="720" loading="lazy" alt="Reaching into a shelf"></a>
```

## Two arms changing places

The arms exchange positions under a beam. Each arm limits the space available to the other. The model requires at least 25 mm of separation.

```{raw} html
<a class="viewer" href="visuals/index.html#arms_cross"><img src="_static/posters/arms_cross.jpg" width="1280" height="720" loading="lazy" alt="Two arms changing places"></a>
```

## Quadrotor obstacle course

The quadrotor flies around six spheres and turns 120 degrees. Drag the view to see the vertical clearance. The floor serves as a visual reference.

```{raw} html
<a class="viewer" href="visuals/index.html#quadrotor"><img src="_static/posters/quadrotor.jpg" width="1280" height="720" loading="lazy" alt="Quadrotor obstacle course"></a>
```

## Go2 long jump

The quadruped jumps forward 25 cm with limits on joint torque. The model specifies when each foot is in contact. Watch the force arrows disappear during flight and return at landing.

```{raw} html
<a class="viewer" href="visuals/index.html#go2_jump"><img src="_static/posters/go2_jump.jpg" width="1280" height="720" loading="lazy" alt="Go2 long jump"></a>
```

## G1 walking step

Before the robot can lift one foot, it has to shift its weight. Watch the ground forces change as the supporting leg takes the load.

```{raw} html
<a class="viewer" href="visuals/index.html#g1_step"><img src="_static/posters/g1_step.jpg" width="1280" height="720" loading="lazy" alt="G1 walking step"></a>
```

## One-meter hop

The hopper travels one meter. In this model the timing of ground contact is part of the optimization. Follow the foot to see when it pushes off and lands.

```{raw} html
<a class="viewer" href="visuals/index.html#hopper"><img src="_static/posters/hopper.jpg" width="1280" height="720" loading="lazy" alt="One-meter hop"></a>
```

## Models and licenses

The [generation script](https://github.com/lgallagher0/talweg/blob/main/visuals/make.py)
solves the models and exports the trajectories. The browser plays the saved
states with three.js. The [model credits](https://github.com/lgallagher0/talweg/blob/main/visuals/LICENCES.md)
list the sources, mesh edits and licenses for each robot.
