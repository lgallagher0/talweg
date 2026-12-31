// Control problems exported from CasADi by export.py, loaded at run time.
//
// Conventions are those of talweg: x_next = f(x, u), so a dynamics gap is
// f(x, u) - x_next; Jacobian columns are state, control, parameters; Hessians
// are lower triangles in the same order; the objective is the sum over stages
// of 1/2 |residuals|^2 + cost. Nothing here links to it.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "bench/ocp/problem_data.h"

namespace bench {

// Compressed-column pattern of a matrix. Values are stored in the same order.
struct Pattern {
  int rows = 0;
  int cols = 0;
  std::vector<int> row;  // One per nonzero.
  std::vector<int> col;

  int nonzeros() const { return static_cast<int>(row.size()); }
};

// Adds `scale * values` to a dense column-major matrix.
void AddToDense(const Pattern& pattern, const double* values, double scale,
                double* dense, int leading_dimension);

// One exported CasADi function. Not thread safe, but copies are independent.
// Copies are small: the work space belongs to the thread, so a solver with one
// copy per stage touches no more memory than one with a single copy.
class CompiledFunction {
 public:
  CompiledFunction() = default;
  CompiledFunction(void* library, const std::string& name);
  CompiledFunction(const CompiledFunction& other) { *this = other; }
  CompiledFunction& operator=(const CompiledFunction& other);

  explicit operator bool() const { return call_ != nullptr; }
  const Pattern& output(int i) const { return (*outputs_)[i]; }

  // Evaluates at (k, x, u, p, weights). Unwanted outputs may be null. Returns
  // false if CasADi reports a failure.
  //
  // If the environment variable TALWEG_FIRST_POINT holds a path, the first
  // point of every stage is added to that file, as a line "k x... u... p...".
  // So a test can see where a solver really starts.
  bool operator()(double k, const double* x, const double* u, const double* p,
                  const double* weights, double* out0, double* out1 = nullptr);

 private:
  using Call = int (*)(const double**, double**, long long*, double*, int);

  Call call_ = nullptr;
  int (*checkout_)() = nullptr;  // Reserves memory inside the library.
  int memory_ = 0;
  // Sizes of the work space.
  long long arguments_ = 0, results_ = 0, integers_ = 0, work_ = 0;
  std::shared_ptr<const std::vector<Pattern>> outputs_;
  int num_states_ = 0, num_controls_ = 0, num_parameters_ = 0;
};

// The functions of one stage kind. Functions a kind does not have are empty,
// for example `dynamics` on the last stage. Copy one per thread.
struct StageFunctions {
  int num_states = 0;
  int num_controls = 0;
  int num_parameters = 0;
  int num_residuals = 0;
  int num_constraints = 0;
  bool has_cost = false;

  // Each `_jacobian` writes the values, then the Jacobian's nonzeros.
  CompiledFunction dynamics, dynamics_jacobian;
  CompiledFunction residuals, residuals_jacobian;
  CompiledFunction cost, cost_gradient;  // The gradient is dense.
  CompiledFunction constraints, constraints_jacobian;
  // Weighted sums of second derivatives, as nonzeros of the lower triangle.
  // `residuals_hessian` with the residuals as weights is what Gauss-Newton
  // leaves out. `cost_hessian` takes no weights.
  CompiledFunction cost_hessian, dynamics_hessian, constraints_hessian,
      residuals_hessian;

  int num_variables() const {
    return num_states + num_controls + num_parameters;
  }
};

class CompiledOcp {
 public:
  // Loads a library, or throws std::runtime_error. `instance` picks a member of
  // a sequence.
  static std::shared_ptr<const CompiledOcp> Load(const std::string& path,
                                                 int instance = 0);

  // Loads by id, such as "pendulum", "pendulum-euler" or "mpc_arm6@12", from
  // the cache folder
  // ($TALWEG_CACHE, or ~/.cache/talweg). Run export.py first.
  static std::shared_ptr<const CompiledOcp> LoadById(const std::string& id);

  ~CompiledOcp();
  CompiledOcp(const CompiledOcp&) = delete;
  CompiledOcp& operator=(const CompiledOcp&) = delete;

  const OcpProblemData& data() const { return *data_; }
  // Where unit quaternions (x, y, z, w) start in the state of every stage.
  const std::vector<int>& quaternions() const { return quaternions_; }
  int horizon() const { return data_->horizon; }
  int num_parameters() const { return data_->num_parameters; }

  int kind(int stage) const { return data_->stage_kind[stage]; }
  const StageFunctions& functions(int kind) const { return kinds_[kind]; }
  const StageFunctions& stage(int k) const { return kinds_[kind(k)]; }

  // Offsets of a stage's block in the per-stage arrays of `data()`.
  int x_offset(int stage) const { return x_offset_[stage]; }
  int u_offset(int stage) const { return u_offset_[stage]; }
  int c_offset(int stage) const { return c_offset_[stage]; }

 private:
  CompiledOcp() = default;

  void* library_ = nullptr;
  const OcpProblemData* data_ = nullptr;
  std::vector<StageFunctions> kinds_;
  std::vector<int> quaternions_;
  std::vector<int> x_offset_, u_offset_, c_offset_;  // horizon + 2 entries.
};

}  // namespace bench
