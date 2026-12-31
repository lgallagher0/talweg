# Choosing a problem type

Start with the quantities you can change. A curve fit might have three
unknown coefficients. A motion plan might have hundreds of unknown states
and controls, with equations linking each state to the next.

## Nonlinear programs

Use `NlpBuilder` when the unknowns form a vector or a set of parameter blocks.
For example, the [HS71 program](https://github.com/lgallagher0/talweg/blob/main/examples/nlp.cc)
chooses four numbers between 1 and 5. Their product must be at least 25 and
the sum of their squares must equal 40.

```math
\begin{aligned}
\min_x\quad & x_0 x_3 (x_0+x_1+x_2) + x_2 \\
\text{subject to}\quad & x_0 x_1 x_2 x_3 \ge 25, \\
& x^\top x = 40, \qquad 1 \le x_i \le 5.
\end{aligned}
```

`AddObjective` takes the scalar expression in the first line. Each remaining
line becomes a constraint or a variable bound. Start with `InteriorPoint`.

## Least squares

In a regression problem the natural quantity to compute is the error at each
measurement. For an exponential decay model, the error at time *t* is the
predicted value minus the measurement.

```math
r_i = a e^{-b t_i} + c - y_i, \qquad
\min_{a,b,c}\ \tfrac12 \sum_i \rho(r_i^2) \quad \text{subject to } a+c=1.
```

Use `AddResidual` for each error. With ordinary least squares, a reading
ten times as far from the curve contributes one hundred times as much to
the cost. The [robust fit](https://github.com/lgallagher0/talweg/blob/main/examples/python/robust_fit.py)
uses a Huber loss to limit the influence of large errors. Start with
`LevenbergMarquardt`.

## Optimal control

Use `OcpProblem` when the decision at one time changes what is possible at
the next. A stage contains the current state, the control, a cost and any
constraints. Dynamics predict the next state.

```math
\min_{x,u}\ \sum_{k=0}^{N-1} \ell_k(x_k,u_k) + \ell_N(x_N),
\qquad x_{k+1}=F_k(x_k,u_k).
```

Choose `Phase` for differential equations or `StageBuilder` for a discrete
transition. Give the final state its own stage. The [pendulum tutorial](getting_started.md)
uses both interfaces. Start with `InteriorPoint` for constrained motion or
`Ddp` to simulate the controls at each iteration.

See [Modeling problems](guide/problems.md) for the API and
[Choosing a solver](guide/methods.md) for the numerical methods.
