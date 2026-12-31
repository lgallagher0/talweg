# Third-party notices

talweg is under the [MIT licence](LICENSE). This file lists what in this repository
comes from others, or was made from something that does. Robot models and three.js
have their notices beside them, in [visuals/LICENCES.md](visuals/LICENCES.md), so
that the folder can be served on its own.

The libraries that talweg links are not part of this repository. `tools/deps.sh`
downloads some of them, and `cmake --install` copies those into the package. Whoever
passes on a package or a binary also has to keep to their licences, which the
[README](README.md#license) names.

| Files | Source | Licence |
| --- | --- | --- |
| `third_party/ceres_jet/` | [Ceres Solver](https://github.com/ceres-solver/ceres-solver) 2.2.0, unmodified | BSD-3-Clause, [below](#ceres-solver) |
| `visuals/models/`, `visuals/pictures/` | Meshes of Panda, UR5, G1 and Go2 | Apache-2.0, BSD, MPL-2.0: [visuals/LICENCES.md](visuals/LICENCES.md) |
| `visuals/three/` | [three.js](https://threejs.org) 0.188.0 | MIT: [visuals/LICENCES.md](visuals/LICENCES.md) |
| `bench/ocp/problems/contact.py` | Three tasks of [IMPACT](https://github.com/JonasPflaume/IMPACT), written again in CasADi | MIT, [below](#mit) |
| `bench/ocp/problems/classics.py` | Definitions and reference objectives of [OptimalControlProblems.jl](https://github.com/control-toolbox/OptimalControlProblems.jl), written again in CasADi | MIT, [below](#mit) |
| `bench/ocp/problems/robots.py` | Four problems of [sip_examples](https://github.com/joaospinto/sip_examples), written again in CasADi. They go back to [trajax](https://github.com/google/trajax) (Apache-2.0), from which nothing was taken | MIT, [below](#mit) |
| `bench/nlp/references.json`, sizes in `bench/nlp/cutest/problems.json` | Objectives and sizes in the logs of [nonlinear_optimization_solver_benchmark](https://github.com/cvanaret/nonlinear_optimization_solver_benchmark) | MIT, [below](#mit) |
| `bench/nlp/opf/problems.json`, `bench/nlp/opf/networks.json` | Names, sizes and objectives of [PGLib-OPF](https://github.com/power-grid-lib/pglib-opf) v23.07 | CC BY 4.0, [below](#pglib-opf) |
| `bench/least_squares/nist.txt` | [NIST Statistical Reference Datasets](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml) | Public domain |

These use others' work without containing it:

- `bench/nlp/cutest/` names problems of the [CUTEst](https://github.com/ralna/CUTEst)
  collection, with their sizes, parameters and known objectives. The problem files
  themselves are not here. The four in `sif_files/` were written for talweg.
- `bench/ocp/capsules.json` holds capsules fitted to the meshes of Panda, UR5, Go2 and
  G1 in [example-robot-data](https://github.com/Gepetto/example-robot-data).
- `bench/ocp/problems/proxddp.py` follows the descriptions of problems in
  [aligator-bench](https://github.com/Simple-Robotics/aligator-bench).

## Ceres Solver

```
Copyright 2023 Google Inc. All rights reserved.
http://ceres-solver.org/

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.
* Neither the name of Google Inc. nor the names of its contributors may be
  used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## MIT

- IMPACT: Copyright (c) 2026 Jiayun Li, Dejian Gong, and Georgia Chalvatzaki
- OptimalControlProblems.jl: Copyright (c) 2024 Olivier Cots
- sip_examples: Copyright (c) 2024 João Sousa Pinto
- nonlinear_optimization_solver_benchmark: Copyright (c) 2023-2025 Dr. Charlie Vanaret

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## PGLib-OPF

Power Grid Lib - Optimal Power Flow v23.07, by the IEEE PES Task Force on Benchmarks for
Validation of Emerging Power System Algorithms ([paper](https://arxiv.org/abs/1908.02788)),
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The case files name the
authors of each network. They are not here: `bench/nlp/opf/fetch.sh` downloads them. We
took names, sizes and objectives from the tables in `BASELINE.md`, selected some of the
cases and divided them into two halves.
