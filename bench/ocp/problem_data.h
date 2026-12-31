// The data half of an exported control problem. Generated C files define one
// `ocp_problem_data` of this type next to the CasADi functions. Plain C.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Stages 0..horizon each have a kind. Stages of one kind share functions, which
// are named `<kind>_<function>`. Per-stage arrays are concatenated in stage
// order. Infinite bounds are +-HUGE_VAL.
typedef struct {
  const char* name;
  int horizon;  // Number of steps. There are horizon + 1 stages.
  int num_parameters;
  int num_kinds;
  const char* const* kind_names;  // One per kind.
  const int* num_states;          // One per kind, and so on below.
  const int* num_controls;
  const int* num_residuals;
  const int* num_constraints;
  const int* has_cost;    // Whether the kind has a non-residual cost.
  const int* stage_kind;  // One per stage.
  const double* x_lower;  // One block per stage, and so on below.
  const double* x_upper;
  const double* u_lower;
  const double* u_upper;
  const double* c_lower;
  const double* c_upper;
  const double* p_lower;  // One per parameter.
  const double* p_upper;
  const double* initial_state;  // One per state of stage 0.
  const int* initial_free;      // Same; 1 if the entry is free.
  const double* x_guess;
  const double* u_guess;
  const double* p_guess;
} OcpProblemData;

#ifdef __cplusplus
}
#endif
