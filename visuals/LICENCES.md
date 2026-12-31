# Robot models and viewer licenses

The meshes and rendered images in `models/` and `pictures/` use
[example-robot-data 6.0.0](https://github.com/Gepetto/example-robot-data).
The export script merges nearby vertices, recomputes normals, removes
textures and logos, and colors the Go2 lettering to match the body.
The manufacturers have no affiliation with slop and do not endorse it.
Source information was checked on December 30, 2026.

| Asset | Model | License | Source |
| --- | --- | --- | --- |
| `models/panda.json` | Franka Emika Panda | Apache-2.0 | [franka_ros](https://github.com/frankaemika/franka_ros/tree/noetic-devel/franka_description) and `panda_description/LICENSE` |
| `models/ur5.json` | Universal Robots UR5 | BSD | [ur_description manifest](https://github.com/ros-industrial/universal_robot/tree/kinetic-devel/ur_description). The [newer ROS 2 package](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) covers different models. |
| `models/g1.json` | Unitree G1 | BSD-3-Clause | [unitree_ros license](https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE) and the package README |
| `models/go2.json` | Unitree Go2 | BSD-3-Clause and MPL-2.0 | [unitree_ros](https://github.com/unitreerobotics/unitree_ros/blob/master/LICENSE) and the package manifest specify BSD. The mesh README in `go2_description` specifies [MPL-2.0](https://mozilla.org/MPL/2.0/). Both notices apply here. |
| `three/` | three.js 0.188.0 | MIT | [three.js](https://threejs.org) file headers. jsDelivr supplied the two minified files. |

The viewer draws the quadrotor, hopper, pendulum and cart using original geometry.

## Panda

Copyright 2017 Franka Emika GmbH. Licensed under the Apache License, Version 2.0:
[models/panda.LICENSE](models/panda.LICENSE). The mesh edits are listed above.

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

`models/go2.json` is also available under the Mozilla Public License,
version 2.0. Use `make.py` to regenerate this text file from the original meshes.

## UR5

Wim Meeussen, Kelsey Hawkins, Mathias Ludtke and Felix Messmer authored
the package. Its manifest specifies BSD without a version, full license
text or copyright holder. This distribution follows the three conditions
listed above.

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
