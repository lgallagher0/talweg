// Everything needed to describe a problem and solve it. Problems made of Ceres
// cost functions also need talweg/ceres/ceres.h.

#pragma once

#include "talweg/core/version.h"
#include "talweg/problem/autodiff.h"
#include "talweg/problem/check_derivatives.h"
#include "talweg/problem/integrate.h"
#include "talweg/problem/manifold.h"
#include "talweg/problem/nlp.h"
#include "talweg/problem/nlp_builder.h"
#include "talweg/problem/ocp_problem.h"
#include "talweg/problem/phase.h"
#include "talweg/problem/stage.h"
#include "talweg/problem/stage_builder.h"
#include "talweg/problem/trajectory.h"
#include "talweg/solver/check_config.h"
#include "talweg/solver/config.h"
#include "talweg/solver/observer.h"
#include "talweg/solver/presets.h"
#include "talweg/solver/progress_printer.h"
#include "talweg/solver/results.h"
#include "talweg/solver/solver.h"
#include "talweg/solver/trace_recorder.h"
