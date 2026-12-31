# Mathematical formulations

A least squares problem gives the solver extra information about the
objective. An optimal control problem gives it extra information about
which variables are coupled. You can use both kinds of structure in the
same model, for example when tracking a reference trajectory subject to
joint limits.

## Nonlinear programs

A nonlinear program (NLP) chooses a vector $z \in \mathbb{R}^n$ to minimize
a scalar objective $f$ subject to bounds on the variables and on the outputs
of a vector function $c$.

```math
\begin{aligned}
\underset{z}{\operatorname{minimize}}\quad & f(z) \\
\text{subject to}\quad & c_{\min} \le c(z) \le c_{\max},\\
& z_{\min} \le z \le z_{\max}.
\end{aligned}
```

Inequalities hold component by component. Equal lower and upper bounds give
an equation. An infinite bound leaves that side unrestricted.

`NlpBuilder` associates each term with the variable blocks it reads.
The solver can use those dependencies to store a sparse Jacobian.

## Nonlinear least squares

The objective can combine a general scalar cost $f$ with any number of
residual blocks $r_i$. The bounds and constraints above still apply.

```math
 \min_z \quad f(z) + \frac12 \sum_{i=1}^{m}
 w_i\,\rho_i\!\left(\|r_i(z)\|_2^2\right).
```

Use `AddObjective` for $f$ and `AddResidual` for each $r_i$. For example,
a robot can minimize travel time while tracking a reference path. Travel
time is a scalar cost. The differences between actual and desired positions
are residuals.

With $f=0$ and $\rho_i(s)=s$, this is weighted nonlinear least squares.
A robust loss such as Huber reduces the influence of outliers. As in
[Ceres](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html),
each loss applies to the squared norm of one residual block.

### When to use Levenberg–Marquardt

Start with `LevenbergMarquardt` when residuals account for most of the
objective. The preset uses an augmented Lagrangian for nonlinear equality
and inequality constraints. In the [curve fit](guide/problems.md#least-squares),
for example, the residuals measure fit to noisy data while an equation
fixes the initial value of the curve.

For a mixed objective with unit weights and identity losses, stack the residuals into $r$
and let $J$ be the residual Jacobian. The objective Hessian is

```math
 \nabla^2 f(z) + J^\top J + \sum_j r_j(z)\,\nabla^2 r_j(z).
```

The Gauss–Newton approximation drops the last sum. slop retains the Hessian
of $f$ when supplied. Only the residuals contribute to the $J^\top J$ term
that LM uses to scale its damping. If the general cost dominates, start
with `InteriorPoint` or `FilterSqp`.

## Discrete-time optimal control

Consider $N$ control intervals. At knot $k$, the state is $x_k$ and the
control is $u_k$. A transition $F_k$ predicts the next state. A parameter
vector $p$ can hold unknowns common to every stage, such as a duration.
The equations below use Euclidean coordinates and a fixed initial state.
All solver presets also support [manifold-valued states](guide/problems.md#manifolds)
in discrete time.

```math
\begin{aligned}
\min_{x,u,p}\quad &
  \Phi(x_N,p)+\sum_{k=0}^{N-1}\ell_k(x_k,u_k,p)\\
\text{subject to}\quad &
  x_0=\bar x,\\
& x_{k+1}=F_k(x_k,u_k,p),\\
& a_k \le g_k(x_k,u_k,p)\le b_k,\\
& a_N \le g_N(x_N,p)\le b_N.
\end{aligned}
```

The transition and running constraints apply for $k=0,\ldots,N-1$.
States, controls and parameters can also have direct bounds.
[FreeInitialState](guide/problems.md#free-initial-state) removes some or all
rows of the initial equation. In [moving horizon estimation](guide/methods.md#moving-horizon-estimation)
a prior on the first state enters the objective instead.

| Part of the model | What it contributes | slop interface |
| --- | --- | --- |
| Initial condition | The measured or prescribed starting state | `OcpProblem` |
| Running stage $k$ | A cost, local constraints and the transition to $k+1$ | `StageBuilder` with `SetDynamics` |
| Terminal stage $N$ | A final cost and constraints such as zero velocity | `StageBuilder` with no outgoing dynamics |
| Shared parameters | Decisions that affect several stages | `SetParameterBounds` and `parameters()` |

Stacking the variables gives an NLP with
$z=(x_0,u_0,\ldots,x_{N-1},u_{N-1},x_N,p)$. Each dynamics equation
touches two neighboring states, one control and the shared parameters.
Its Jacobian has the following nonzero blocks, in that order.

```math
 \frac{\partial (F_k-x_{k+1})}
 {\partial (x_k,u_k,x_{k+1},p)}
 = \begin{bmatrix} F_{k,x} & F_{k,u} & -I & F_{k,p} \end{bmatrix}.
```

This local coupling is what makes a Riccati recursion possible. With fixed
stage and parameter dimensions, the work of one recursion grows linearly
with the horizon. See [How a solve works](guide/internals.md#riccati-recursion).

## Continuous-time optimal control

When a model gives a rate of change instead of a transition, start with
a differential equation and a running cost per unit time. Over a horizon
of length $T$, a typical problem is

```math
\begin{aligned}
\min_{x(\cdot),u(\cdot),p}\quad &
 \Phi(x(T),p)+\int_0^T L(x(t),u(t),p)\,dt\\
\text{subject to}\quad &
 x(0)=\bar x,\quad \dot x(t)=f_{\mathrm{dyn}}(x(t),u(t),p),\\
& a\le g(x(t),u(t),p)\le b,\\
& a_T\le g_T(x(T),p)\le b_T.
\end{aligned}
```

### Discretizing the running cost

`Phase::AddStages` creates one stage per control interval. The outer sum
below runs over intervals $k$. The inner sum approximates the integral
within one interval, where the control $u_k$ stays fixed.

```math
 \min_{x,u,p}\quad \Phi(x_N,p)
 +\sum_{k=0}^{N-1}
 \underbrace{\sum_{j=0}^{m} w_{k,j}\,L(x_{k,j},u_k,p)}
 _{\ell_k(x_k,u_k,p)}.
```

Here $x_{k,j}$ is the state after $j$ integration steps in interval $k$.
For the default RK4 grid with $m$ steps per interval, the weights $w_{k,j}$
include the step duration and give each endpoint half weight.

![Three control intervals with one integration step above and five below. Circles mark knot states and squares mark intermediate states.](guide/pictures/steps_inside_intervals.svg)

Both paths use three controls. In the lower diagram, follow the middle
interval from $x_1$ to $x_2$.

- **First circle.** The solver chooses the starting state $x_{1,0}=x_1$
  and the control $u_1$.
- **Four squares.** The integrator computes $x_{1,1}$ through $x_{1,4}$.
  Each contributes to the cost and gives another point to check clearance.
- **Next circle.** The dynamics constraint requires the integrated endpoint
  $x_{1,5}$ to match the next knot state $x_2$.

Increasing `steps` adds intermediate states without adding control variables.
Increasing `intervals` lets the control change more often. Use `points` to
choose a different sampling frequency for costs and path constraints.
Specify final conditions on the terminal stage.

See [Modeling problems](guide/problems.md#optimal-control) for the code and
[Choosing a solver](guide/methods.md) for the numerical methods.
