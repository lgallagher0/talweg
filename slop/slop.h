// Everything needed to describe a problem and solve it. Problems made of Ceres
// cost functions also need slop/ceres/ceres.h.

#pragma once

#include "slop/core/version.h"
#include "slop/problem/autodiff.h"
#include "slop/problem/check_derivatives.h"
#include "slop/problem/integrate.h"
#include "slop/problem/manifold.h"
#include "slop/problem/nlp.h"
#include "slop/problem/nlp_builder.h"
#include "slop/problem/ocp_problem.h"
#include "slop/problem/phase.h"
#include "slop/problem/stage.h"
#include "slop/problem/stage_builder.h"
#include "slop/problem/trajectory.h"
#include "slop/solver/check_config.h"
#include "slop/solver/config.h"
#include "slop/solver/observer.h"
#include "slop/solver/presets.h"
#include "slop/solver/progress_printer.h"
#include "slop/solver/results.h"
#include "slop/solver/solver.h"
#include "slop/solver/trace_recorder.h"
