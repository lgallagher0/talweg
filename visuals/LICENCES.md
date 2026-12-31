# What is not ours in this folder

The robots in `models/` and `pictures/` belong to others. `make.py` reduced their
meshes, took from the package
[example-robot-data 6.0.0](https://github.com/Gepetto/example-robot-data): it merged
close vertices, computed new normals, left out textures and logos, and coloured
the lettering on Go2 like its body. No maker of a robot has anything to do with
talweg or endorses it. Checked on 2026-12-30.

| File | Robot | Licence | Where the licence is stated |
| --- | --- | --- | --- |
| `models/panda.json` | Franka Emika Panda | Apache-2.0 | [franka_ros](https://github.com/frankaemika/franka_ros/tree/noetic-devel/franka_description), and the package's `panda_description/LICENSE` |
| `models/ur5.json` | Universal Robots UR5 | BSD | [package.xml of ur_description](https://github.com/ros-industrial/universal_robot/tree/kinetic-devel/ur_description), which names no version and no copyright holder. Universal Robots states [BSD-3-Clause](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) for its own later version, but for some newer robots, which are not used here |
| `models/g1.json` | Unitree G1 | BSD-3-Clause | [LICENSE of unitree_ros](https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE), and the package's README |
| `models/go2.json` | Unitree Go2 | BSD-3-Clause and MPL-2.0: the sources disagree, and we keep to both | BSD in the [LICENSE of unitree_ros](https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE) and in the package.xml of its go2_description. [MPL-2.0](https://mozilla.org/MPL/2.0/) in the README of the package's `go2_description`, where the original meshes are |
| `three/` | [three.js](https://threejs.org) 0.188.0 | MIT | The head of each file. The two `.min.js` files are as jsDelivr minifies them |

The quadrotor, the hopper and the pendulum are drawn by us, without meshes.

## Panda

Copyright 2017 Franka Emika GmbH. Licensed under the Apache License, Version 2.0:
[models/panda.LICENSE](models/panda.LICENSE). Changed as described above.

## G1 and Go2

```
Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this
   list of conditions and the following disclaimer in the documentation and/or
   other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

`models/go2.json` is also available under the terms of the Mozilla Public License,
v. 2.0. It is itself a text file that `make.py` can make again from the originals.

## UR5

Authors of the package: Wim Meeussen, Kelsey Hawkins, Mathias Ludtke and Felix
Messmer. The package says only "BSD", and we found neither the full text nor a
copyright line. We keep to the three conditions above, the strictest reading.

## three.js

```
The MIT License

Copyright (c) 2010-2026 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
