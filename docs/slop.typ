// Build with Typst 0.15.2: typst compile docs/slop.typ docs/slop.pdf
// plots.pdf has one plot per page, drawn from the results of the scripts in bench/.
#set document(title: "slop: Shared Library for Optimization Problems", author: "Liam Gallagher")
#set page(paper: "us-letter", margin: (x: 55.8pt, y: 61pt), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "en")
#set par(justify: true, leading: .45em, spacing: .62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show heading: set block(above: 10pt, below: 5pt)
#show link: set text(fill: rgb("#194468"))
#show figure.caption: set text(size: 9.5pt)
#show figure.caption: set par(justify: false)
#set figure(gap: 5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#let pair(left, right) = grid(columns: (1fr, 1fr), gutter: 18pt, left, right)
#let plot(n, caption) = figure(image("plots.pdf", page: n, width: 100%, alt: caption), caption: [#caption])
#let results(caption, ..entries) = figure(
  table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    inset: (x: 3pt, y: 3pt), stroke: none,
    table.hline(stroke: .7pt), ..entries, table.hline(stroke: .7pt)),
  caption: caption)
#show table: set text(size: 9pt)

#align(center)[
  #text(size: 19pt, weight: "bold")[slop: Shared Library for Optimization Problems]
  #v(4pt)
  #text(size: 12pt)[Liam Gallagher] \
  January 1, 2027
]
#v(5pt)
#pad(x: 20pt)[
  *Abstract.* slop is a C++20 library for nonlinear programming, least squares and optimal control. A single trajectory model supports interior-point methods, sequential quadratic programming and differential dynamic programming. All three can exploit the same stage structure through Riccati recursion and parallel evaluation of costs, constraints and dynamics. Users can change how a solver approximates curvature, handles constraints or accepts a step while keeping the rest of the algorithm fixed. We compare these choices on trajectory optimization and model predictive control problems.
]
#v(8pt)
#grid(columns: (1fr, 284pt), gutter: 12pt, [
= Composing a solver
*Related work.* slop builds on #link("https://arxiv.org/pdf/2406.13454")[Uno’s] approach to assembling solvers from interchangeable components \[1\]. For optimal control, slop draws on three approaches to exploiting the links between successive states.

Like #link("https://arxiv.org/pdf/2303.16746")[FATROP], slop uses Riccati recursion to solve the Newton system in an interior-point method. As in #link("https://arxiv.org/pdf/1910.13753")[acados], it can also use that recursion inside the quadratic subproblems of sequential quadratic programming (SQP).

Differential dynamic programming (DDP) computes feedback gains for a nonlinear rollout. Our ProximalAl preset follows #link("https://simple-robotics.github.io/publications/proxddp-tro-2025/")[ProxDDP] in applying an augmented Lagrangian to the dynamics. It takes a linear step.

*Changing a preset.* Each preset fills in the six sectors of Figure 1. To try iterative LQR (iLQR), change one DDP setting.

#text(size: 8.5pt)[
```cpp
auto config = slop::presets::Ddp();
config.curvature = slop::GaussNewton{};
```
]

Gauss–Newton drops second derivatives of the dynamics. With either curvature model, an FDDP-style rollout keeps the guessed states and closes dynamics gaps gradually.

Of the 65 control problems in the tuning set, DDP solved 61 and iLQR solved 49. Keeping exact curvature and replacing the rollout with a linear step gave 54 solves.
], [
#figure(image("pictures/wheel.svg",width:100%,alt:"The six settings of the DDP preset."), caption: [Green marks the six choices in the DDP preset. Switching to iLQR changes only the curvature sector, from exact Hessian to Gauss–Newton. Inspired by #link("https://github.com/cvanaret/Uno/blob/main/docs/figures/wheel.png")[Uno’s solver wheel] \[1\].])
])
#v(8pt)
#pair[
== Sharing work within a stage
A robot arm’s tracking cost and clearance constraints both need the positions of its links. With `StageBuilder::Share`, the user computes forward kinematics once per stage evaluation. Both functions read the cached result.

== Evaluating stages in parallel
Setting `config.threads` above one lets independent stages run concurrently. Each stage has its own cache. User callbacks must be safe to call in parallel. The backward Riccati pass runs on one thread. With 16 threads, the arm problem ran 2.2 times as fast and the humanoid 1.3 times as fast.
][
== Choosing the time grid
A robot can pass through an obstacle between control updates. slop can check clearance along the path while holding the control fixed. Section 3 shows how to choose where to check.

== Reusing a solution
In model predictive control and #link("https://github.com/lgallagher0/talweg/blob/745bf38/examples/mhe.cc")[moving horizon estimation], the time window advances with each new measurement. `ShiftHorizon` shifts the previous states, controls and multipliers to give the next solve a starting point. The solver can reuse its workspace while dimensions and sparsity stay fixed. Bounds may change.
]

#pagebreak()
#pair[
= Computing a step
Each iteration builds a local model. FilterSqp solves a quadratic program. DDP simulates the dynamics as it tries a step.

== Constraints
A Newton step in variables $x$ and multipliers $lambda$ solves
$ mat(H, J^top; J, -D) vec(Delta x, Delta lambda) = -vec(nabla_x L, h). $
Here $H$ models curvature, $J$ is the constraint Jacobian, $L$ is the Lagrangian and $h$ contains the constraint residuals.

Each constraint contributes one diagonal entry to $D$. An exact constraint contributes zero. An augmented Lagrangian penalty $rho$ contributes $1/rho$. A barrier with slack $s$ and bound multiplier $z$ contributes $s/z$. When both apply to a row, the entries add. The merit function likewise combines the objective, barrier and penalty terms.

== Matrix structure
*General nonlinear programs.* slop supports dense and sparse $L D L^top$ factorization. The LDL solver defaults to dense factors for dense layouts and small problems. For larger sparse problems it uses MUMPS.

*Optimal control and moving horizon estimation.* In both problems, dynamics couple adjacent stages. Riccati recursion works backward through these stages. At each stage it eliminates dependent controls and passes any remaining constraints to the preceding stage.

*Bundle adjustment and other block-sparse problems.* The Schur solver identifies small, mutually independent blocks from the derivative pattern. In bundle adjustment it eliminates 3D points and solves the smaller system for camera parameters. If a constraint links two points, slop retains enough variables to avoid eliminating them together.

][
= Optimal control transcription
In multiple shooting, the optimizer chooses boundary states and a constant control for each interval. The predicted end state must match the next interval’s initial state.

Supply a discrete transition with `StageBuilder`, or use `Phase` to integrate a rate or acceleration. Each phase has its own duration and interval spacing.

== Controls, integration and sampling
#figure(image("pictures/steps_inside_intervals.svg",width:100%,alt:"Two paths with the same three control intervals. Only the lower path checks clearance inside each interval."),caption:[Both paths use three controls. Checks at the circles miss the obstacle. The squares mark additional checks at states computed by the integrator.])

Increase `intervals` to let the control change more often. Increase `steps` to refine the simulation with the control held fixed. By default (`points = 0`), slop checks constraints at every step. To sample costs and constraints less often, set `points` to a positive divisor of `steps`.

== Integration schemes
The default is RK4. Alternatives include Euler, semi-implicit Euler for mechanical systems and fifth-order Radau IIA for stiff dynamics. Radau solves for three collocation states inside each step. These add no optimization variables. By default, slop also samples costs and constraints there.
]
#v(2pt)
#pair[
#plot(1, "Single-thread time ratios. Above 1, slop was faster. Ticks show problems and dots show geometric means.")

][
= Benchmark comparisons
We timed solvers and counted solutions and objective evaluations on AMD EPYC 9R14 (x86-64) on AWS.

IPOPT and FATROP ran against slop’s InteriorPoint preset. Aligator ran against InteriorPoint and ProximalAl on the same suite. Ceres ran against LevenbergMarquardt.

For constrained problems we paired solutions whose objectives differed by at most $10^(-4) max(1, abs(f))$, where $f$ is the reference objective. For Ceres we measured time to a common cost (Section 11.3).

The first three rows use tuning problems. On small nonlinear programs IPOPT took 8.39 times as long on average. On large programs the ratio fell to 1.00, with individual ratios from 0.2 to 7.

For constrained problems, the numbers in parentheses count pairs with matching costs. On the robot suite, slop matched IPOPT on nine problems and FATROP on ten.
]

#pagebreak()
#pair[
= Nonlinear programs
We used 429 small problems and 123 larger ones from CUTEst, plus 29 power grids from PGLib-OPF. We chose slop’s defaults on one subset and set the rest aside.

#results([Problems solved, held-back sets.],
  [Solver], [Small], [Large], [Grid], table.hline(stroke: .35pt),
  [InteriorPoint], [190/206], [43/54], [14/14],
  [FilterSqp], [199/206], [36/54], [6/14],
  [IPOPT], [192/206], [43/54], [13/14])

The time limits were 20 seconds for small problems, 60 for large ones and 600 for power flow.

#plot(2, "Solve times on small and large tuning problems. Each curve shows the fraction of problems solved within a given time. Each panel has only the problems that all its solvers solved. We did not time FilterSqp and Uno on large problems.")

We also compared objective evaluations \[4\] on the 206 small test problems. Uno tied for the fewest or won on 63%, FilterSqp on 62%, InteriorPoint on 30% and IPOPT on 26%.

FunnelSqp solved 200 of the 206, the most of any preset. FilterSqp struggled on larger problems, where it spent most of its time solving quadratic programs from scratch.

== Time and memory
On small tuning problems that all four solvers solved, the median was 0.25 ms with InteriorPoint and 2.5 ms with IPOPT. Fixed costs explain much of the gap and account for a smaller share of the time on large problems.

On power grids, slop used up to 2.2 times as much memory as IPOPT. InteriorPoint solved all 15 timed cases. IPOPT solved 14 and reached the time limit on the largest grid (78,484 buses).
][
= Optimal control
Both slop’s InteriorPoint and FATROP exploit the stage structure. IPOPT \[2\] treats the same equations as a general sparse system.

Where final costs agreed, FATROP took 1.25 times as long as InteriorPoint (76 problems) and IPOPT took 2.39 times as long (81 problems). These are geometric means.

Of the 25 control problems set aside for testing, InteriorPoint solved 24, IPOPT 23 and FATROP 23.

#plot(3, "Cold starts on AMD EPYC 9R14 (x86-64). FATROP finished sooner on 10 of 76 control problems and 3 of 10 robot problems where the final costs agreed.")

#plot(4, "Time per iteration on a pendulum, excluding user functions. At 8,000 stages, slop took 8.7 ms, IPOPT 26 ms and FATROP 40 ms.")

FATROP and acados use BLASFEO for dense linear algebra. slop uses its own dense kernels for the Riccati recursion. On dense stages with 8 to 60 states, FATROP \[3\] factored and solved the linear system 1.5 to 2 times as fast as slop. We used Clang 18 for this comparison only. On the robot problems the two took about the same time per iteration. InteriorPoint needed fewer iterations on average.

== When the answers differ
On 45 problems adapted from Aligator’s benchmarks, Aligator solved 43. On those 43, it found a lower cost than InteriorPoint 23 times and a higher cost 8 times. The remaining 12 cases give the InteriorPoint ratio in Figure 3. With ProximalAl, costs matched on 26 cases.

Changing the preset helped on the 16 throwing problems. ProximalAl matched Aligator’s cost on all 16 and finished sooner on 9. InteriorPoint matched it on 5.
]

#pagebreak()
#plot(5, "Warm starts on AMD EPYC 9R14 (x86-64). Each curve shows the fraction of samples solved within a given time. We omit the first sample of each sequence.")

#pair[
= Model predictive control
At each sample, a controller solves a slightly different problem. We recorded three sequences with disturbances and replayed the same states for every solver. For a warm start, slop can reuse the previous trajectory, multipliers and barrier parameter.

#results([InteriorPoint with warm starts on AMD EPYC 9R14. Times omit the first sample of each sequence.],
  [Sequence], [Samples], [Median], [Slowest], table.hline(stroke: .35pt),
  [Arm], [40], [2.44 ms], [3.55 ms],
  [Quadrotor], [60], [0.45 ms], [2.37 ms],
  [Quadruped], [52], [16.8 ms], [75.7 ms])

InteriorPoint solved all 152 problems and had the lowest median time on each sequence. On the arm, acados came close at 2.59 ms. We tuned FATROP’s starting parameters for each sequence, but its C interface could only reuse states and controls.

== One iteration per sample
With this limit, acados was faster. On the quadruped it took 8.8 ms per sample against 31 ms for FilterSqp. The median error in the first control was 7% for acados and 32% for FilterSqp.

In closed-loop flight with new disturbances, the mean quadrotor cost over 60 series was 6.02 at convergence and 6.05 with three iterations per sample. One iteration raised it to 31.4.

== Collision and contact
A trajectory can satisfy every constraint at the sampled times and still hit a shelf between samples. In 24 runs with a robot arm, InteriorPoint met the optimality tolerance 18 times. Only one of those paths cleared the shelf. DDP cleared it on all 24 runs.

The hopper must move one meter and come to rest. Complementarity constraints model contact and friction. For example, the product of normal force and ground clearance must be zero.

With progressively tighter bounds on the complementarity products, DDP and ProximalAl each reached the goal on all 15 runs, InteriorPoint and IPOPT on 13 and FilterSqp on 11. With a penalty on the same products, only IPOPT reached the goal, on 4 of 15 runs.
][
= Solver settings
InteriorPoint was also sensitive to the curvature choice in Section 1. On the same tuning set, it solved all 65 control problems with exact curvature and 43 with Gauss–Newton. The next example compares how four presets converge when all four succeed.

#plot(8, "Four presets on a 100-stage quadrotor problem. The right panel shows how long constraint violations persist after the objective settles.")

All four reached a cost of 0.2079 from the same guess. FilterSqp took 14 iterations, DDP 38, ProximalAl 39 and InteriorPoint 44. In DDP and ProximalAl, violations fell in stages as multipliers and penalties changed.

#plot(7, "Speedup of InteriorPoint on AMD EPYC 9R14 (x86-64) as more threads evaluate the stages. The Riccati recursion runs on one thread.")

Stage evaluation took 79% of the arm’s time and 33% of the humanoid’s. With 16 threads, the full solves ran 2.2 and 1.3 times as fast. Iteration counts and objectives stayed the same.
]

#pagebreak()
#pair[
= Differential dynamic programming
A backward Riccati pass gives a feedforward step $k_t$ and a feedback gain $K_t$ at each stage. For a step length $alpha$, the forward pass applies
$ u'_t = u_t + alpha k_t + K_t (x'_t - x_t) $
and simulates the nonlinear dynamics. Feedback corrects for the difference between the simulated state $x'_t$ and the nominal state $x_t$. In MPC, a controller can solve ahead and use the returned gains to adjust the command when the measurement arrives.

*DDP and iLQR.* DDP uses second derivatives of the dynamics. The Gauss–Newton approximation in iLQR requires only their Jacobians. Both support hard control limits and feasibility-driven rollouts.

*Feasibility-driven DDP.* A planned path may clear an obstacle even if simulating the initial controls leads to a collision. An FDDP-style rollout \[5\] keeps the planned states as the initial guess. A step of length $alpha$ leaves a fraction $1-alpha$ of each gap between a predicted state and the next nominal state.

*Augmented Lagrangian.* The DDP preset uses multipliers and penalties for state and control bounds, path constraints and terminal conditions. The ProximalAl preset follows #link("https://doi.org/10.1109/TRO.2025.3554437")[ProxDDP] in applying the same treatment to the dynamics. It updates states and controls together in a linear step.

*Box-DDP.* In the #link("https://github.com/lgallagher0/talweg/blob/c2bea36/examples/box_problems.h#L71-L99")[four-wheel braking example], the left wheels have less grip than the right. When a brake saturates, the backward pass can adjust the other three to slow the vehicle while limiting yaw.

Box-DDP solves a box-constrained quadratic program at each stage. For three or more controls, slop uses projected Newton as in Tassa et al. \[6\]. The same factorization gives the feedback gains for the free controls. The rollout clips the controls after feedback, so actuator limits hold even if the solver stops early. Other constraints still use the augmented Lagrangian.

= Constrained least squares
#link("https://ceres-solver.readthedocs.io/latest/modeling_faqs.html")[Ceres] supports bounds on individual parameters. slop’s Levenberg–Marquardt solver also handles nonlinear equalities and inequalities with an augmented Lagrangian. In bundle adjustment we can fix the distance between two landmarks while estimating both positions.
][
= Experimental protocol
We split small problems into tuning and test sets by a hash of the problem name. For larger problems we split by family or system. Of the 90 small and medium control problems, we used 65 for tuning and 25 for testing.

== Accuracy
For constrained problems, an independent checker recomputed feasibility, stationarity and complementarity in the original units. Each had to pass a tolerance of $10^(-6)$. As in IPOPT, we divided the last two errors by $max(1, "mean" abs(lambda) / 100)$. We accepted infeasibility reports only on problems known to be infeasible.

We set IPOPT’s tolerances to match and disabled bound relaxation. With its defaults, IPOPT reported convergence on 13 of the 14 held-back grids but missed our test on every one. FATROP 1.1.8 uses a fixed bound relaxation of $10^(-8)$.

== Hardware and timing
We counted first attempts, including timeouts.

We ran all solvers on AWS c7a.4xlarge instances with AMD EPYC 9R14 processors (x86-64), Ubuntu 24.04, GCC 13.3 and OpenBLAS 0.3.26. Each pair ran on the same host. We used one thread unless stated.

For control problems we took the best of five runs against FATROP and three against IPOPT. Power flow ran once. We used medians for Aligator and Ceres.

== Least squares timings
slop and Ceres used the same cost functions on the 16 bundle adjustment and pose graph problems in Figure 3. We compiled slop for the test CPU and used Ubuntu’s Ceres 2.2.0 package.

On one thread, Ceres finished first on 11 of 16 problems. Since the stopping tests differ, we also measured time to a common cost, excluding setup. At a relative tolerance of $10^(-9)$ around the best cost either solver found, the geometric mean of the time ratios (Ceres/slop) was 1.02.

#heading(level: 2, numbering: none)[Software and data]
#text(size: 9.5pt)[
#link("https://github.com/lgallagher0/talweg")[Source code] · #link("https://github.com/lgallagher0/talweg/blob/main/docs/methods.md#ddp-variants")[DDP variants] · #link("https://github.com/lgallagher0/talweg/blob/main/docs/benchmarks.md")[Protocol and summary data] · #link("https://github.com/lgallagher0/talweg/blob/c305440874148a9975d42970fbb0fa3c69d6fb87/docs/slop.pdf")[Earlier version with full derivations].
]
]


#v(11pt)
#block(above: 2pt, below: 3pt)[#text(size: 11pt, weight: "bold")[Selected references]]
#show: body => text(size: 8.6pt, body)
#set par(justify: false, leading: .34em, spacing: 4pt)
#pair[
\[1\] C. Vanaret and S. Leyffer. #link("https://doi.org/10.1007/s12532-026-00310-9")[Implementing a unified solver for nonlinearly constrained optimization]. _Math. Program. Comput._ (2026).

\[2\] A. Wächter and L. T. Biegler. #link("https://doi.org/10.1007/s10107-004-0559-y")[On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming]. _Math. Program._ 106, 25–57 (2006).

\[3\] L. Vanroye, A. Sathya, J. De Schutter and W. Decré. #link("https://doi.org/10.1109/IROS55552.2023.10342336")[FATROP: A fast constrained optimal control problem solver for robot trajectory optimization and control]. _IROS_, 10036–10043 (2023).
][
\[4\] E. D. Dolan and J. J. Moré. #link("https://doi.org/10.1007/s101070100263")[Benchmarking optimization software with performance profiles]. _Math. Program._ 91, 201–213 (2002).

\[5\] C. Mastalli et al. #link("https://doi.org/10.1109/ICRA40945.2020.9196673")[Crocoddyl: An efficient and versatile framework for multi-contact optimal control]. _ICRA_, 2536–2542 (2020).

\[6\] Y. Tassa, N. Mansard and E. Todorov. #link("https://roboti.us/lab/papers/TassaICRA14.pdf")[Control-limited differential dynamic programming]. _ICRA_, 1168–1175 (2014).
]
