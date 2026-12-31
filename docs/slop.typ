// Build with Typst 0.15.2: typst compile docs/slop.typ docs/slop.pdf
// To recover the plots or export them as SVG, see pictures/paper.py.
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
  December 31, 2026
]
#v(5pt)
#pad(x: 20pt)[
  *Abstract.* slop is a C++20 library for nonlinear programming, least squares and optimal control. Users assemble a solver by choosing how to approximate curvature, enforce constraints, compute a step and decide whether to accept it. For optimal control, several algorithms use the same Riccati recursion and parallel evaluation of trajectory stages. On control problems with matching final costs, FATROP took 1.26 times as long as slop and IPOPT took 2.41 times as long (geometric means). We had seen all the control problems during development.
]
#v(8pt)
#grid(columns: (1fr, 284pt), gutter: 12pt, [
= Composing a solver
In a trajectory optimization problem, the dynamics link each state to the next. An interior-point method can exploit those links to solve its Newton system by Riccati recursion. Differential dynamic programming (DDP) uses the recursion to compute feedback gains for a nonlinear rollout.

slop separates the choice of algorithm from the structure of the problem. A preset fills in all six sectors of Figure 1. To try iterative LQR (iLQR), start with DDP and change one setting.

#text(size: 8.5pt)[
```cpp
auto config = slop::presets::Ddp();
config.curvature = slop::GaussNewton{};
```
]

The Gauss–Newton approximation drops the second derivatives of the dynamics and keeps the backward Riccati pass and the forward rollout.

On the same 65 control problems, DDP solved 62 and iLQR solved 49. We also tried changing only how DDP applies the step. Adding the step directly to the trajectory in place of a nonlinear rollout reduced the count to 54.
], [
#figure(image("pictures/wheel.svg",width:100%,alt:"The six settings of the DDP preset."), caption: [Green marks the DDP preset. Gray shows alternatives across all presets. A nonlinear rollout needs feedback gains from the Riccati pass. Inspired by #link("https://github.com/cvanaret/Uno/blob/main/docs/figures/wheel.png")[Uno’s solver wheel] \[1\].])
])
#v(8pt)
#pair[
== Sharing work within a stage
A robot arm’s tracking cost and clearance constraints both need the positions of its links. With `StageBuilder::Share`, the user computes forward kinematics once per stage evaluation. Both functions read the cached result.

== Evaluating stages in parallel
Setting `config.threads` above one lets independent stages run concurrently. Each stage has its own cache. User callbacks must be safe to call in parallel. The backward Riccati pass runs on one thread. With 16 threads, the arm problem ran 2.2 times as fast and the humanoid 1.3 times as fast.
][
== Choosing the time grid
In a continuous-time model, each running stage holds one control constant over an interval. Users can take several integration steps within that interval. A finer integration grid improves the simulation without adding controls to the optimization problem.

== Reusing a solution
In model predictive control and #link("https://github.com/lgallagher0/talweg/blob/745bf38/examples/mhe.cc")[moving horizon estimation], the time window advances with each new measurement. `ShiftHorizon` shifts the previous states, controls and multipliers to give the next solve a starting point. The solver can reuse its workspace while dimensions, sparsity and bound types stay fixed.
]

#pagebreak()
#pair[
= Computing a step
Each iteration evaluates derivatives and builds a local model. FilterSqp solves a quadratic program and checks cost and constraint violation. Differential dynamic programming (Ddp) simulates the dynamics as it tries a step.

== Constraints
Methods that solve directly for changes in variables $x$ and multipliers $lambda$ use the system
$ mat(H, J^top; J, -D) vec(Delta x, Delta lambda) = -vec(nabla_x L, h). $
Here $H$ models curvature, $J$ is the constraint Jacobian, $L$ is the Lagrangian and $h$ contains the constraint residuals.

Each constraint contributes one diagonal entry to $D$. An exact constraint contributes zero. An augmented Lagrangian penalty $rho$ contributes $1/rho$. A barrier with slack $s$ and bound multiplier $z$ contributes $s/z$. When both apply to a row, the entries add. The merit function likewise combines the objective, barrier and penalty terms.

== Matrix structure
*General nonlinear programs.* slop supports dense and sparse $L D L^top$ factorization. The LDL solver defaults to dense factors for dense layouts and small problems. For larger sparse problems it uses MUMPS.

*Optimal control and moving horizon estimation.* In both problems, dynamics couple adjacent stages. Riccati recursion works backward through these stages. At each stage it eliminates dependent controls and passes any remaining constraints to the preceding stage.

*Bundle adjustment and other block-sparse problems.* The Schur solver identifies small, mutually independent blocks from the derivative pattern. In bundle adjustment it eliminates 3D points and solves the smaller system for camera parameters. If a constraint links two points, slop retains enough variables to avoid eliminating them together.

== Sampling a trajectory
Over four seconds, 20 intervals give the controller a new input every 0.2 seconds. With five integration steps per interval, the integrator advances every 0.04 seconds. The default sampling rule checks constraints at each step.

#figure(image("pictures/steps_inside_intervals.svg",width:100%,alt:"A path crosses an obstacle between control updates."),caption:[Checking intermediate states reveals a collision that the endpoints miss. The control grid stays fixed.])
][
= Benchmark comparisons
We timed solvers on an AMD EPYC 9R14 (x86-64) running Ubuntu 24.04 on AWS. We counted solutions and objective evaluations separately on an Apple M4.

#plot(1, "Single-thread times relative to slop on AMD EPYC 9R14 (x86-64). Above 1, slop was faster. Ticks show individual problems and dots show geometric means. Counts include only matching solutions.")

We compared IPOPT and FATROP with slop’s InteriorPoint preset and Ceres with LevenbergMarquardt. Both Aligator rows use the same benchmark suite. The slop preset changes from InteriorPoint (12 matching costs) to ProximalAl (26).

The first three rows use tuning problems. We paired constrained solves when the objective difference was at most $10^(-4) max(1, abs(f))$, where $f$ is the reference objective. For Ceres we measured time to a common cost (Section 8).


== Reading the time ratios
A ratio of two means that the other solver took twice as long as slop. Each problem contributes equally to the geometric mean, regardless of how long it took to solve.

The largest difference came on small nonlinear programs. IPOPT took 8.62 times as long on average. On large programs the ratio fell to 1.02. The dots hide considerable variation. On individual large problems, the ratio ranged from 0.2 to 7.

== Which runs count?
The rows for a given problem family can cover different cases. On the robot benchmarks, slop matched IPOPT’s final cost on nine problems and FATROP’s on ten. Dividing the two ratios would compare different sets of trajectories.

We report solution counts separately so that a solver gets credit for finding a solution even when another solver fails or converges to a different local minimum.
]

#pagebreak()
#pair[
= Nonlinear programs
We used 429 small problems and 123 larger ones from CUTEst, plus 29 power grids from PGLib-OPF. We chose slop’s defaults on one subset and set the rest aside.

#results([Problems solved on the Apple M4, held-back sets.],
  [Solver], [Small], [Large], [Grid], table.hline(stroke: .35pt),
  [InteriorPoint], [193/206], [44/54], [14/14],
  [FilterSqp], [199/206], [37/54], [5/14],
  [IPOPT], [190/206], [46/54], [13/14])

The time limits were 20 seconds for small problems, 60 for large ones and 600 for power flow. One small problem, #emph[model], had appeared during development.

#plot(2, "Objective evaluations on the Mac. At 1, each curve gives the fraction of problems where the solver tied or beat every other solver. At 2, it gives the fraction solved with at most twice the fewest evaluations.")

In the profiles \[4\] for the 206 small test problems, FilterSqp tied for first or won on 63%, Uno on 62%, InteriorPoint on 29% and IPOPT on 25%.

FunnelSqp solved 200 of the 206, the most of any preset. FilterSqp struggled on larger problems, where it spent most of its time solving quadratic programs from scratch.

== Time and memory
On the Linux tuning set, the median small solve took 0.24 ms with InteriorPoint and 2.5 ms with IPOPT. Fixed costs explain much of the gap. Those fixed costs account for a smaller share of the time on large problems.

On power grids, slop used up to 2.1 times as much memory as IPOPT. Both solved all 14 timed cases. We left the largest grid (78,484 buses) out of the timing runs.
][
= Optimal control
A control problem has one stage per time interval. Each stage links the current state and control to the next state. slop uses these links to solve for a trajectory, while IPOPT \[2\] treats the same equations as a general sparse system.

On the Mac, IPOPT solved all 25 control problems we set aside. InteriorPoint solved 23 and FATROP solved 22. On Linux the counts were 23, 24 and 23 respectively. A difference of one or two solves tells us little about which solver will work best on a new problem.

#plot(3, "Cold starts on AMD EPYC 9R14 (x86-64). FATROP finished sooner on 10 of 76 control problems and 2 of 10 robot problems where the final costs agreed.")

#plot(4, "Time per iteration on a pendulum, excluding user functions. At 8,000 stages, slop took 8.2 ms, IPOPT 26 ms and FATROP 37 ms.")

The pendulum has just two states. On dense stages with 8 to 60 states, FATROP \[3\] factored and solved the linear system 1.4 to 2 times as fast as slop. On the robot problems the two took about the same time per iteration. InteriorPoint needed fewer iterations on average.

== When the answers differ
On 45 problems adapted from Aligator’s benchmarks, Aligator solved 43. On those 43, it found a lower cost than InteriorPoint 23 times and a higher cost 8 times. The remaining 12 cases give the InteriorPoint ratio in Figure 3. With ProximalAl, costs matched on 26 cases.

Changing the preset helped on the 16 throwing problems. ProximalAl matched Aligator’s cost on all 16 and finished sooner on 9. InteriorPoint matched it on 5.
]

#pagebreak()
#plot(5, "Warm starts on AMD EPYC 9R14 (x86-64). The height of each curve gives the fraction of problems solved within the time on the horizontal axis. We excluded the first solve of each sequence from the timings.")

#pair[
= Model predictive control
At each sample, a controller solves a slightly different problem. We recorded three sequences with disturbances and replayed the same states for every solver. For a warm start, slop can reuse the previous trajectory, multipliers and barrier parameter.

#results([InteriorPoint with warm starts on AMD EPYC 9R14.],
  [Sequence], [Samples], [Median], [Slowest], table.hline(stroke: .35pt),
  [Arm], [40], [2.45 ms], [3.57 ms],
  [Quadrotor], [60], [0.45 ms], [2.39 ms],
  [Quadruped], [52], [16.5 ms], [72.8 ms])

InteriorPoint solved all 152 problems and had the lowest median time on each sequence. On the arm, acados came close at 2.59 ms. We tuned FATROP’s starting parameters for each sequence, but its C interface could only reuse states and controls.

== One iteration per sample
With this limit, acados was faster. On the quadruped it took 8.8 ms per sample against 45 ms for FilterSqp. The median error in the first control was 7% for acados and 32% for FilterSqp.

The quadrotor was sensitive to the iteration limit. In a separate closed-loop test with new disturbances, cutting each solve to three iterations left the cost unchanged. Cutting it to one raised the cost from 6.07 to 15.6.

== Collision and contact
A trajectory can satisfy every constraint at the sampled times and still hit a shelf between samples. On 24 runs with a robot arm between shelves, InteriorPoint met the numerical test 18 times. Only two paths cleared the shelf. Ddp cleared it on all 24.

Contact posed a different problem. With contact modeled as a penalty, IPOPT got the hopper to the goal on 6 of 15 runs. None of the other methods we tested reached it.

The arm and hopper illustrate why we checked the trajectories independently. A controller needs clearance along the whole path, and a stationary point of the contact problem can leave the robot short of its goal.
][
= Solver settings
InteriorPoint was also sensitive to the curvature choice in Section 1. On the same tuning set, it solved all 65 control problems with exact curvature and 43 with Gauss–Newton. The next example compares how four presets converge when all four succeed.

#plot(8, "Four presets on a 100-stage quadrotor problem. The right panel shows how long constraint violations persist after the objective settles.")

We chose a case where all four reached a cost of 0.2079 from the same guess. FilterSqp took 15 iterations, Ddp 38, ProximalAl 39 and InteriorPoint 44.

#plot(7, "Speedup of InteriorPoint on AMD EPYC 9R14 (x86-64) as more threads evaluate the stages. The Riccati recursion runs on one thread.")

Stage evaluation took 79% of the arm’s time and 33% of the humanoid’s. With 16 threads, the full solves ran 2.2 and 1.3 times as fast. Iteration counts and objectives stayed the same.
]

#pagebreak()
#plot(6, "Total solve time for Ceres and slop on AMD EPYC 9R14 (x86-64), excluding setup. Both used the same Ceres cost functions. We compiled slop for the test CPU and used Ubuntu’s Ceres 2.2.0 package, which may favor slop.")

#pair[
= Least squares
We compared slop’s LevenbergMarquardt preset with Ceres on 16 synthetic problems. In the street scenes, cameras see nearby points. In the rings, most cameras see most points. The grid and sphere tests fit poses in two and three dimensions.

== Time to the same cost
Ceres checks the relative change in cost or the gradient. slop checks the gradient or stops at roundoff. Ceres finished first on 12 of 16 problems on one thread, even though both reached nearly the same cost in about the same time.

We measured when each solver first came within $10^(-9)$ of the best cost either found, in relative terms. The geometric mean of Ceres time divided by slop time was 1.01 on one thread and 1.06 on eight. Ceres was faster on spheres at every size. slop was faster on rings.

With outliers in 5% of the data and robust losses, slop reached the target sooner on average. Ceres finished first on 14 of 16. Five slop runs reached the target but failed slop’s own convergence test.

== Adding constraints
On eight problems with constraints such as fixed distances, we tried enforcing equalities directly and using an augmented Lagrangian. Final costs agreed to $10^(-10)$. Direct enforcement was up to 2.2 times as fast on streets and rings and up to 12% slower on pose graphs. Ceres only supports bounds, so we compared the two slop settings.

== Stopping too early
On 27 NIST regression problems, small residuals sometimes let slop stop before it found four correct digits. Tightening the tolerance from $10^(-6)$ to $10^(-10)$ raised the count from 19 to 25 for the first set of starting points and from 23 to 27 for the second.
][
= Experimental protocol
The library developers ran the comparisons. We split the small problems by a hash of the name, so related problems can appear in both sets. For larger problems we split by family or system. Earlier versions of slop had run on all the control problems.

== Accuracy
For constrained problems, an independent checker recomputed feasibility, stationarity and complementarity in the original units. Each had to pass a tolerance of $10^(-6)$. As in IPOPT, we divided the last two errors by $max(1, "mean" abs(lambda) / 100)$. We accepted infeasibility reports only on problems known to be infeasible.

We set IPOPT’s tolerances to match and disabled bound relaxation. With its defaults, IPOPT reported convergence on all 14 held-back grids but missed our test on every one. FATROP 1.1.8 relaxes bounds by $10^(-8)$ and offers no way to turn that off.

== Hardware and timing
We used a shared Apple M4 for Table 1 and Figure 4. We counted first attempts, including timeouts. We fixed two FilterSqp bugs after scoring the grids.

We measured elapsed time on AWS c7a.4xlarge instances with AMD EPYC 9R14 processors (x86-64), Ubuntu 24.04, GCC 13.3 and OpenBLAS 0.3.26. Each pair ran on the same host. We used one thread unless stated.

For control problems we took the best of five runs against FATROP and three against IPOPT. Power flow ran once. We used medians for Aligator and Ceres, excluding a disturbed single-thread bundle run.

== Software and data
#text(size: 9.5pt)[
#link("https://github.com/lgallagher0/talweg")[Source code] · #link("https://github.com/lgallagher0/talweg/blob/main/docs/benchmarks.md")[Protocol and summary data] · #link("https://github.com/lgallagher0/talweg/blob/c305440874148a9975d42970fbb0fa3c69d6fb87/docs/slop.pdf")[Full derivations, tables and references].
]
]


#v(5pt)
#block(above: 2pt, below: 3pt)[#text(size: 11pt, weight: "bold")[Selected references]]
#show: body => text(size: 8.6pt, body)
#set par(justify: false, leading: .32em, spacing: 3pt)
#pair[
\[1\] C. Vanaret and S. Leyffer. #link("https://doi.org/10.1007/s12532-026-00310-9")[Implementing a unified solver for nonlinearly constrained optimization]. _Math. Program. Comput._ (2026).

\[2\] A. Wächter and L. T. Biegler. #link("https://doi.org/10.1007/s10107-004-0559-y")[On the implementation of an interior-point filter line-search algorithm for large-scale nonlinear programming]. _Math. Program._ 106, 25–57 (2006).
][
\[3\] L. Vanroye, A. Sathya, J. De Schutter and W. Decré. #link("https://doi.org/10.1109/IROS55552.2023.10342336")[FATROP: A fast constrained optimal control problem solver for robot trajectory optimization and control]. _IROS_, 10036–10043 (2023).

\[4\] E. D. Dolan and J. J. Moré. #link("https://doi.org/10.1007/s101070100263")[Benchmarking optimization software with performance profiles]. _Math. Program._ 91, 201–213 (2002).
]
