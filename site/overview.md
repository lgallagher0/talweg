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

In the [HS71 example](guide/problems.md#nonlinear-programs), $z$ has four
entries, each between 1 and 5. One constraint limits their product from
below. The other fixes their squared norm.

```math
\begin{aligned}
 f(z) &= z_0 z_3(z_0+z_1+z_2)+z_2,\\
 c(z) &= \begin{bmatrix}z_0z_1z_2z_3\\z^\top z\end{bmatrix},
 & c_{\min} &= \begin{bmatrix}25\\40\end{bmatrix},
 & c_{\max} &= \begin{bmatrix}+\infty\\40\end{bmatrix}.
\end{aligned}
```

`NlpBuilder` associates each term with the variable blocks it reads.
The solver can use those dependencies to store a sparse Jacobian.

## Nonlinear least squares

Keep the same constraints and write the objective in terms of residuals.
For measurements $y_i$ and model predictions $h_i(z)$, define
$r_i(z)=h_i(z)-y_i$. Each $r_i$ can be a vector.

```math
 f(z) = \frac12 \sum_{i=1}^{m} w_i\,\rho_i\!\left(\|r_i(z)\|_2^2\right).
```

Ordinary least squares uses $\rho_i(s)=s$. A robust loss such as Huber
reduces the influence of large errors. The loss applies to a whole residual
block, so it matters which measurements you group together.

For ordinary least squares with unit weights, stack the residuals into $r$
and write $J=\partial r/\partial z$. The objective Hessian is

```math
 \nabla^2 f(z)=J^\top J + \sum_j r_j(z)\,\nabla^2 r_j(z).
```

Gauss–Newton retains $J^\top J$. Supplying residuals through `AddResidual`
lets you choose this approximation without rewriting the objective. The
[curve fit](guide/problems.md#least-squares) estimates three coefficients
while enforcing the exact starting value of the curve.

## Discrete-time optimal control

Consider $N$ control intervals. At knot $k$, the state is $x_k$ and the
control is $u_k$. A transition $F_k$ predicts the next state. A parameter
vector $p$ can hold unknowns common to every stage, such as a duration.
For clarity the equations below use Euclidean states and a fixed initial state.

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
 x(0)=\bar x,\quad \dot x(t)=f(x(t),u(t),p),\\
& a\le g(x(t),u(t),p)\le b,\\
& a_T\le g_T(x(T),p)\le b_T.
\end{aligned}
```

`Phase` describes the rate, running cost and path constraints.
`Phase::AddStages` converts them to the discrete problem above using
multiple shooting. The optimizer chooses a state at each knot and a
control for each interval. A dynamics equality requires the integrated
state at the end of one interval to match the next knot.

### From an interval to a stage

Take an interval of length $h_k=t_{k+1}-t_k$. Hold $u_k$ constant and
split the interval into $m$ integration steps. Write $\Psi$ for one step of
the chosen integrator and $X_{k,j}$ for an intermediate state.

```math
\begin{aligned}
 X_{k,0} &= x_k,\\
 X_{k,j+1} &= \Psi_{h_k/m}(X_{k,j},u_k,p),\quad 0\le j<m,\\
 F_k(x_k,u_k,p) &= X_{k,m}.
\end{aligned}
```

The integrator computes the intermediate states from $x_k$ and $u_k$.
They introduce no extra shooting variables. Quadrature converts the
running cost to a stage cost. With sample points $X_{k,j}$ and weights
$w_{k,j}$ that include the time increments,

```math
 \ell_k(x_k,u_k,p) = \sum_j w_{k,j}L(X_{k,j},u_k,p)
 \approx \int_{t_k}^{t_{k+1}} L(x(t),u_k,p)\,dt.
```

The stage also checks path constraints at selected points. A trajectory can
satisfy the bounds at both ends of an interval and still cross an obstacle
in between.

![Intermediate samples reveal an obstacle between two shooting nodes.](guide/pictures/steps_inside_intervals.svg)

Increase `steps` for finer integration and, with default sampling, more
constraint checks. Increase `intervals` to give the optimizer more independent
control values. Use `points` to adjust sampling separately. The final
state needs its own terminal stage.

### Example with a fixed integration step

The [pendulum tutorial](getting_started.md) minimizes effort over four
seconds. Its state is angle and angular velocity, $x=(\theta,\omega)$.

```math
 \dot\theta=\omega,\quad \dot\omega=u-9.81\sin\theta,\quad
 L(x,u)=\tfrac12 u^2.
```

The initial state is $(0,0)$, the terminal state is $(\pi,0)$ and
$-5\le u\le5$. Since torque is constant over each interval, the stage
cost is exactly $h_k u_k^2/2$.

| Grid | Independent torques | Knot states | Time between control changes | Integration step |
| --- | ---: | ---: | ---: | ---: |
| 50 intervals, 2 steps each | 50 | 51 | 80 ms | 40 ms |
| 25 intervals, 4 steps each | 25 | 26 | 160 ms | 40 ms |

Both grids take 100 integration steps. The first lets the motor change torque
twice as often. It has $51\times2+50=152$ scalar decision variables and
$50\times2+2=102$ dynamics and initial-state equations. The terminal state
is fixed by bounds.

See [Modeling problems](guide/problems.md#optimal-control) for the code and
[Choosing a solver](guide/methods.md) for ways to change the algorithm.
