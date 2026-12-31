// Build with Typst 0.15.2: typst compile docs/slop.typ docs/slop.pdf
// To recover the plots or export them as SVG, see pictures/paper.py.
#set document(title: "slop: nonlinear optimization, least squares and optimal control", author: "Liam Gallagher")
#let ink = rgb("#182c42")
#let blue = rgb("#155e99")
#let muted = rgb("#425b70")
#let note(body) = block(text(size: 10pt, fill: muted, body))
#set page(paper: "us-letter", margin: (x: 54pt, y: 58pt),
  header: text(size: 9pt, fill: muted)[*slop* #h(1fr) Liam Gallagher  /  December 31, 2026  /  Draft],
  footer: context text(size: 9pt, fill: muted)[#link("https://github.com/lgallagher0/talweg")[github.com/lgallagher0/talweg] #h(1fr) #counter(page).display("1 / 1", both: true)])
#set text(size: 12.3pt, fill: ink)
#set par(leading: .64em, spacing: .8em)
#show heading: set text(font: "Libertinus Serif", fill: ink)
#show heading.where(level: 1): set text(size: 25pt)
#show heading.where(level: 2): set text(size: 15pt, fill: blue)
#show link: set text(fill: blue)
#let plot(n, alt, w: 100%) = align(center, image("plots.pdf", page: n, width: w, alt: alt))
#let results(cols, ..entries) = block(width: 100%)[
  #set text(size: 10.5pt)
  #table(columns: (1fr,) + (auto,) * (cols - 1), align: (left,) + (right,) * (cols - 1),
    inset: (x: 8pt, y: 5pt), stroke: none,
    fill: (_, y) => if y == 0 { rgb("#dceaf6") } else if calc.even(y) { rgb("#f1f6fa") },
    ..entries)
]

= slop: nonlinear optimization, least squares and optimal control

Suppose you fit camera poses and 3D points to a set of photos. Then you learn that two points are exactly a meter apart. With slop, you can add that constraint to the fit and keep the same camera model.

slop (Shared Library for Optimization Problems) is a C++20 library. You write the problem once and choose a solver preset. You can also change individual settings, such as how to handle constraints or when to accept a step.

== How long did each solver take?
#plot(1, "Single-thread solve times relative to slop, grouped by problem and solver", w: 72%)
#note[Each tick represents one problem. The dot is the geometric mean. *Above 1, slop was faster.* Counts in parentheses include only cases where both solvers reached the same objective within $10^(-4)$. We used InteriorPoint unless indicated, and LevenbergMarquardt against Ceres.]

On large nonlinear programs, slop and IPOPT took about the same time. On small ones, setup costs account for much of the gap. We used the problems in the first three rows to tune slop.

On control problems, FATROP took 1.26 times as long as slop and IPOPT took 2.41 times as long. We had seen all these problems during development. The plot leaves out failures and cases where one solver found a better solution.

On synthetic least-squares problems, slop and Ceres reached the same cost in about the same time on average. Ceres finished first on 12 of 16.

#pagebreak()
= General nonlinear programs

We used 429 small problems and 123 larger ones from CUTEst, plus 29 power grids from PGLib-OPF. We chose slop’s defaults on one subset and set the rest aside. The table shows how many of those remaining problems each solver solved on a Mac.

#results(4,
  [Solver], [Small (206)], [Large (54)], [Power flow (14)],
  [slop InteriorPoint], [193], [44], [14],
  [slop FilterSqp], [199], [37], [5],
  [IPOPT, matched tolerances], [190], [46], [13],
)
#note[The time limits were 20 seconds for small problems, 60 for large ones and 600 for power flow. We had used one small problem, #emph[model], during development.]

== How often did the solver evaluate the objective?
#grid(columns: (52%, 1fr), gutter: 18pt, [
  #plot(2, "Objective evaluations for the held-back and tuning sets of small and large problems")
], [
  Read the curves from left to right. At 1, the height gives the fraction of problems where a solver tied or beat every other solver. At 2, it gives the fraction solved with at most twice the fewest evaluations.

  On the 206 small test problems, FilterSqp tied for first or won on 63%, Uno on 62%, InteriorPoint on 29% and IPOPT on 25%.

  FunnelSqp solved 200 of the 206, the most of any preset. FilterSqp struggled on larger problems, where it spent most of its time solving quadratic programs from scratch.
])

== Time and memory
On the small tuning problems, the median solve took 0.24 ms with InteriorPoint and 2.5 ms with IPOPT. On the 56 large problems where the answers agreed, IPOPT took 1.02 times as long on average. Individual ratios ranged from 0.2 to 7.

On power grids, slop used up to 2.1 times as much memory as IPOPT. Both solved all 14 timed cases. We left the largest grid (78,484 buses) out of the timing runs.

#pagebreak()
= Optimal control

A control problem has one stage per time interval. Each stage links the current state and control to the next state. slop uses these links to solve for a trajectory, while IPOPT treats the same equations as a general sparse system.

On the Mac, IPOPT solved all 25 control problems we set aside. InteriorPoint solved 23 and FATROP solved 22. On Linux the counts were 23, 24 and 23 respectively. A difference of one or two solves tells us little about which solver will work best on a new problem.

== Cold starts
#grid(columns: (1fr, 1fr), gutter: 16pt,
  plot(3, "FATROP time divided by InteriorPoint time for control and robot problems"),
  plot(4, "Time per iteration for a pendulum as the number of stages increases"))
#grid(columns: (1fr, 1fr), gutter: 16pt,
  note[Each point is a complete solve. FATROP was faster on 10 of 76 control problems and 2 of 10 robot problems with matching costs.],
  note[On an 8,000-stage pendulum, each iteration took 8.2 ms in slop, 26 ms in IPOPT and 37 ms in FATROP, excluding user functions.])

The pendulum has just two states. On dense stages with 8 to 60 states, FATROP factored and solved the linear system 1.4 to 2 times as fast as slop. On the robot problems the two took about the same time per iteration. InteriorPoint needed fewer iterations on average.

== When the answers differ
On 45 problems adapted from Aligator’s benchmarks, Aligator solved 43. On those 43, it found a lower cost than InteriorPoint 23 times and a higher cost 8 times. Only the remaining 12 appear in their timing comparison on page 1.

Changing the preset helped on the 16 throwing problems. ProximalAl matched Aligator’s cost on all 16 and finished sooner on 9. InteriorPoint matched it on 5.

== How much do second derivatives matter?
On the 65 control problems used for tuning, switching from exact curvature to a Gauss-Newton approximation cut the number solved from 65 to 43 for InteriorPoint and from 62 to 49 for Ddp. Keeping exact curvature but replacing Ddp’s nonlinear rollout with a linear step reduced its count to 54.

#pagebreak()
= Model predictive control

At each sample, a controller solves a slightly different problem. We recorded three sequences with disturbances and replayed the same states for every solver. For a warm start, slop can reuse the previous trajectory, multipliers and barrier parameter.

#plot(5, "Fraction of warm starts solved by a given time for an arm, a quadrotor and a quadruped")
#note[Read up from a time budget to see the fraction of solves that finished by then. We excluded the first solve of each sequence from the timings.]

#results(4,
  [InteriorPoint], [Samples], [Median], [Slowest],
  [Arm following a circle], [40], [2.45 ms], [3.57 ms],
  [Quadrotor in gusts], [60], [0.45 ms], [2.39 ms],
  [Quadruped under pushes], [52], [16.5 ms], [72.8 ms],
)
InteriorPoint solved all 152 problems and had the lowest median time on each sequence. On the arm, acados came close at 2.59 ms. We tuned FATROP’s starting parameters for each sequence, but its C interface could only reuse states and controls.

== One iteration per sample
With this limit, acados was faster. On the quadruped it took 8.8 ms per sample against 45 ms for FilterSqp. The median error in the first control was 7% for acados and 32% for FilterSqp.

The quadrotor was sensitive to the iteration limit. In a separate closed-loop test with new disturbances, cutting each solve to three iterations left the cost unchanged. Cutting it to one raised the cost from 6.07 to 15.6.

== Did the robot clear the shelf?
A trajectory can satisfy every constraint at the sampled times and still hit a shelf between samples. On 24 runs with a robot arm between shelves, InteriorPoint met the numerical test 18 times. Only two paths cleared the shelf. Ddp cleared it on all 24.

Contact posed a different problem. With contact modeled as a penalty, IPOPT got the hopper to the goal on 6 of 15 runs. None of the other methods we tested reached it.

#pagebreak()
= Least squares

We compared slop’s LevenbergMarquardt preset with Ceres on 16 synthetic problems. In the street scenes, cameras see nearby points. In the rings, most cameras see most points. The grid and sphere tests fit poses in two and three dimensions.

#plot(6, "Total solve time by problem size for Ceres and slop using one and eight threads")
#note[The plots show time until each solver stopped, excluding setup. Both used the same Ceres cost functions. We compiled slop for the test CPU and used Ubuntu’s Ceres 2.2.0 package, which may favor slop.]

== Time to the same cost
Ceres checks the relative change in cost or the gradient. slop checks the gradient or stops at roundoff. Ceres finished first on 12 of 16 problems on one thread, even though both reached nearly the same cost in about the same time.

We measured when each solver first came within $10^(-9)$ of the best cost either found, in relative terms. The geometric mean of Ceres time divided by slop time was 1.01 on one thread and 1.06 on eight. Ceres was faster on spheres at every size. slop was faster on rings.

With outliers in 5% of the data and robust losses, slop reached the target sooner on average. Ceres finished first on 14 of 16. Five slop runs reached the target but failed slop’s own convergence test.

== Adding constraints
On eight problems with constraints such as fixed distances, we tried enforcing equalities directly and using an augmented Lagrangian. Final costs agreed to $10^(-10)$. Direct enforcement was up to 2.2 times as fast on streets and rings and up to 12% slower on pose graphs. Ceres only supports bounds, so we compared the two slop settings.

== Stopping too early
On 27 NIST regression problems, small residuals sometimes let slop stop before it found four correct digits. Tightening the tolerance from $10^(-6)$ to $10^(-10)$ raised the count from 19 to 25 for the first set of starting points and from 23 to 27 for the second.

#pagebreak()
= How slop computes a step

Each iteration evaluates derivatives, builds a local model and computes a trial step. A preset determines how to approximate curvature, handle constraints and decide whether to take the step. The FilterSqp preset uses sequential quadratic programming. It solves a quadratic program and checks the cost and constraint violation. Differential dynamic programming (Ddp) simulates the nonlinear dynamics as it tries a step.

#grid(columns: (1fr, 1fr), gutter: 18pt,
  plot(8, "Objective and largest constraint violation over iterations on a quadrotor"),
  [== Four ways past an obstacle
  We chose a 100-stage quadrotor problem where all four presets reached the same cost (0.2079) from the same guess. FilterSqp took 15 iterations, Ddp 38, ProximalAl 39 and InteriorPoint 44. The cost can settle long before the constraints pass the test.])

== One linear system
Methods that skip the quadratic program solve the following system for changes in variables $x$ and multipliers $lambda$. Here $H$ models curvature, $J$ is the constraint Jacobian, $L$ is the Lagrangian and $h$ contains the constraint residuals.
$ mat(H, J^top; J, -D) vec(Delta x, Delta lambda) = -vec(nabla_x L, h) $

Each constraint contributes one diagonal entry to $D$. An exact constraint contributes zero. An augmented Lagrangian penalty $rho$ contributes $1/rho$. A barrier with slack $s$ and bound multiplier $z$ contributes $s/z$. When both apply to a row, the entries add. The merit function likewise combines the objective, barrier and penalty terms.

== Which variables can we eliminate first?
*General programs.* slop can factor the sparse system directly with $L D L^top$. The same option works for trajectories and least squares.

*Trajectories.* A Riccati recursion works backwards through the stages. At each stage it uses the exact constraints to remove dependent controls and passes any remaining constraints back. For independent exact rows, the free controls and initial state span the feasible directions. The Cholesky tests on these pivots tell us whether curvature is positive in every such direction.

*Camera fits.* A Schur complement removes independent 3D points before solving for the cameras. If a constraint links two points, slop keeps enough points in the reduced system to avoid eliminating a coupled pair. It finds these links from the derivative pattern.

#pagebreak()
= How we ran the benchmarks

We develop slop and ran these comparisons ourselves. We split the small problems by a hash of the name, so related problems can appear in both sets. For larger problems we split by family or system. Earlier versions of slop had run on all the control problems.

== What counted as solved?
For constrained problems, an independent checker recomputed feasibility, stationarity and complementarity in the original units. Each had to pass a tolerance of $10^(-6)$. As in IPOPT, we divided the last two errors by $max(1, "mean" abs(lambda) / 100)$. We accepted infeasibility reports only on problems known to be infeasible.

slop also caps the unscaled stationarity and complementarity errors at $10^(-3)$ and $10^(-4)$ respectively. Otherwise, large multipliers could hide a poor solution.

We set IPOPT’s tolerances to match and disabled bound relaxation. With its defaults, IPOPT reported convergence on all 14 held-back grids but missed our test on every one. FATROP 1.1.8 relaxes bounds by $10^(-8)$ and offers no way to turn that off.

== Machines and versions
We ran IPOPT with MUMPS (IPOPT 3.14.20 on Mac and 3.14.19 on Linux). We used Uno 2.7.2 with BQPD, acados 0.6.2 and Aligator 0.19.1.

We counted solutions on a shared Apple M4. We report first attempts, including timeouts. We used commit #raw("6bbf184b") for the held-back counts and #raw("5f5c4ccb") for tuning counts and Linux timings. The held-back grids exposed two bugs in FilterSqp. We fixed them and kept the original scores.

We timed solves on an otherwise idle AMD EPYC 9R14 running Ubuntu 24.04 with GCC 13.3 and OpenBLAS 0.3.26. Unless specified, we used one thread and the best of three runs. We used five runs for the FATROP cold-start comparison, one for power flow and the median of three for Aligator and Ceres. The four largest least-squares cases had two single-thread runs.

#grid(columns: (1fr, 1fr), gutter: 18pt,
  plot(7, "Speedup from parallel stage evaluation in InteriorPoint"),
  [== Parallel evaluation
  The Riccati recursion runs on one thread. Evaluating stages took 79% of the arm’s time and 33% of the humanoid’s. With 16 threads the full solves ran 2.2 and 1.3 times as fast. Each thread sums its entries in serial order. Iteration counts and objectives stayed the same.])

The library has no stable release yet. The Python interface runs on one thread.

#note[See the #link("https://lgallagher0.github.io/talweg/")[library documentation], #link("https://github.com/lgallagher0/talweg/blob/main/docs/benchmarks.md")[benchmark instructions] and #link("https://github.com/lgallagher0/talweg/blob/c305440874148a9975d42970fbb0fa3c69d6fb87/docs/slop.pdf")[original paper with full derivations, results and references].]
