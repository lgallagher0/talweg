# Third-party notices

The [MIT license](LICENSE) covers slop. The table identifies third-party
source code, model files and data in this repository. The
[viewer credits](visuals/LICENCES.md) also travel with the standalone gallery.

The build downloads additional libraries through `tools/deps.sh`. The
installed package includes copies of those libraries. See the
[dependency list](README.md#license) and retain the relevant license
notices when redistributing packages or binaries.

| Files | Source | License |
| --- | --- | --- |
| `third_party/ceres_jet/` | [Ceres Solver](https://github.com/ceres-solver/ceres-solver) 2.2.0, unmodified | BSD-3-Clause, [below](#ceres-solver) |
| `visuals/models/`, `visuals/pictures/` | Robot meshes for Panda, UR5, G1 and Go2 | Apache-2.0, BSD, MPL-2.0: [visuals/LICENCES.md](visuals/LICENCES.md) |
| `visuals/three/` | [three.js](https://threejs.org) 0.188.0 | MIT: [visuals/LICENCES.md](visuals/LICENCES.md) |
| `bench/ocp/problems/contact.py` | Three tasks from [IMPACT](https://github.com/JonasPflaume/IMPACT), implemented in CasADi | MIT, [below](#mit) |
| `bench/ocp/problems/classics.py` | Definitions and reference objectives of [OptimalControlProblems.jl](https://github.com/control-toolbox/OptimalControlProblems.jl), implemented in CasADi | MIT, [below](#mit) |
| `bench/ocp/problems/robots.py` | Four problems from [sip_examples](https://github.com/joaospinto/sip_examples), implemented in CasADi. The original formulations trace to [trajax](https://github.com/google/trajax) (Apache-2.0). No trajax source code is included | MIT, [below](#mit) |
| `bench/nlp/references.json`, sizes in `bench/nlp/cutest/problems.json` | Reference objectives and problem sizes from [nonlinear_optimization_solver_benchmark](https://github.com/cvanaret/nonlinear_optimization_solver_benchmark) | MIT, [below](#mit) |
| `bench/nlp/opf/problems.json`, `bench/nlp/opf/networks.json` | Names, sizes and objectives of [PGLib-OPF](https://github.com/power-grid-lib/pglib-opf) v23.07 | CC BY 4.0, [below](#pglib-opf) |
| `examples/g1_hurdle/support/jump.txt` | Motion capture `Female1_C20_RunToJumpToWalk` by the [Advanced Computing Center for the Arts and Design](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) (ACCAD), The Ohio State University. Cut, turned, scaled, smoothed, sampled anew and fitted to the Unitree G1, as its first lines say | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| `bench/least_squares/nist.txt` | [NIST Statistical Reference Datasets](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml) | Public domain |

## Benchmark sources

- The [CUTEst](https://github.com/ralna/CUTEst) metadata in `bench/nlp/cutest/`
  records names, dimensions, parameters and reference objectives. Users
  supply the CUTEst collection separately. The four SIF files under
  `sif_files/` are original slop problems.
- The collision capsules in `bench/ocp/capsules.json` approximate Panda,
  UR5, Go2 and G1 meshes from [example-robot-data](https://github.com/Gepetto/example-robot-data).
- The models in `bench/ocp/problems/proxddp.py` implement problem descriptions
  from [aligator-bench](https://github.com/Simple-Robotics/aligator-bench).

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

The IEEE PES Task Force on Benchmarks for Validation of Emerging Power
System Algorithms publishes Power Grid Lib – Optimal Power Flow v23.07
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [dataset paper](https://arxiv.org/abs/1908.02788) and the individual
case files for network authorship.

slop extracts case names, sizes and objective values from the upstream
`BASELINE.md` tables and divides selected cases into tuning and holdout
sets. [The download script](bench/nlp/opf/fetch.sh) retrieves the network
files separately.
