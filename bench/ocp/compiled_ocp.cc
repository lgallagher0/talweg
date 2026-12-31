#include "bench/ocp/compiled_ocp.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <utility>

namespace bench {
namespace {

template <typename T>
T Symbol(void* library, const std::string& name) {
  return reinterpret_cast<T>(dlsym(library, name.c_str()));
}

std::string CacheFolder() {
  if (const char* folder = std::getenv("TALWEG_CACHE")) return folder;
  const char* home = std::getenv("HOME");
  return std::string(home != nullptr ? home : ".") + "/.cache/talweg";
}

// CasADi's encoding: rows, columns, then either a dense flag or the column
// pointers and row indices.
Pattern DecodePattern(const long long* s) {
  Pattern pattern;
  pattern.rows = static_cast<int>(s[0]);
  pattern.cols = static_cast<int>(s[1]);
  const bool dense = s[2] == 1;
  const long long* starts = s + 2;
  const long long* rows = s + 3 + pattern.cols;
  for (int j = 0; j < pattern.cols; ++j) {
    const long long begin = dense ? 0 : starts[j];
    const long long end = dense ? pattern.rows : starts[j + 1];
    for (long long i = begin; i < end; ++i) {
      pattern.row.push_back(static_cast<int>(dense ? i : rows[i]));
      pattern.col.push_back(j);
    }
  }
  return pattern;
}

struct WorkSpace {
  std::vector<const double*> arguments;
  std::vector<double*> results;
  std::vector<long long> integers;
  std::vector<double> work;
};

// Adds the point to `path` if it is the stage's first.
void RecordFirst(const char* path, double k,
                 std::initializer_list<std::pair<const double*, int>> parts) {
  static std::set<double> seen;
  if (!seen.insert(k).second) return;
  std::FILE* file = std::fopen(path, "a");
  if (file == nullptr) throw std::runtime_error("cannot write first points");
  std::fprintf(file, "%g", k);
  for (const auto& [values, size] : parts) {
    for (int i = 0; i < size; ++i) std::fprintf(file, " %.17g", values[i]);
  }
  std::fputc('\n', file);
  std::fclose(file);
}

template <typename T>
void Reserve(long long size, std::vector<T>* v) {
  if (v->size() < static_cast<size_t>(size)) v->resize(size);
}

}  // namespace

void AddToDense(const Pattern& pattern, const double* values, double scale,
                double* dense, int leading_dimension) {
  const int n = pattern.nonzeros();
  for (int i = 0; i < n; ++i) {
    dense[pattern.row[i] + pattern.col[i] * leading_dimension] +=
        scale * values[i];
  }
}

CompiledFunction::CompiledFunction(void* library, const std::string& name) {
  call_ = Symbol<Call>(library, name);
  if (call_ == nullptr) return;
  using Count = long long (*)();
  using Sparsity = const long long* (*)(long long);
  using Work = int (*)(long long*, long long*, long long*, long long*);
  using Checkout = int (*)();
  using Reference = void (*)();

  Symbol<Work>(library, name + "_work")(&arguments_, &results_, &integers_,
                                        &work_);
  arguments_ = std::max<long long>(arguments_, 5);
  results_ = std::max<long long>(results_, 2);
  const long long outputs = Symbol<Count>(library, name + "_n_out")();
  auto sparsity = Symbol<Sparsity>(library, name + "_sparsity_out");
  auto patterns = std::make_shared<std::vector<Pattern>>();
  for (long long i = 0; i < outputs; ++i) {
    patterns->push_back(DecodePattern(sparsity(i)));
  }
  outputs_ = std::move(patterns);
  const auto inputs = Symbol<Sparsity>(library, name + "_sparsity_in");
  num_states_ = static_cast<int>(inputs(1)[0]);
  num_controls_ = static_cast<int>(inputs(2)[0]);
  num_parameters_ = static_cast<int>(inputs(3)[0]);
  if (auto add = Symbol<Reference>(library, name + "_incref")) add();
  checkout_ = Symbol<Checkout>(library, name + "_checkout");
  if (checkout_ != nullptr) memory_ = checkout_();
}

CompiledFunction& CompiledFunction::operator=(const CompiledFunction& other) {
  if (this == &other) return *this;
  call_ = other.call_;
  checkout_ = other.checkout_;
  arguments_ = other.arguments_;
  results_ = other.results_;
  integers_ = other.integers_;
  work_ = other.work_;
  outputs_ = other.outputs_;
  num_states_ = other.num_states_;
  num_controls_ = other.num_controls_;
  num_parameters_ = other.num_parameters_;
  memory_ = checkout_ != nullptr ? checkout_() : 0;
  return *this;
}

bool CompiledFunction::operator()(double k, const double* x, const double* u,
                                  const double* p, const double* weights,
                                  double* out0, double* out1) {
  static const char* const first_points = std::getenv("TALWEG_FIRST_POINT");
  if (first_points != nullptr) {
    RecordFirst(first_points, k,
                {{x, num_states_}, {u, num_controls_}, {p, num_parameters_}});
  }
  thread_local WorkSpace space;
  Reserve(arguments_, &space.arguments);
  Reserve(results_, &space.results);
  Reserve(integers_, &space.integers);
  Reserve(work_, &space.work);
  space.arguments[0] = &k;
  space.arguments[1] = x;
  space.arguments[2] = u;
  space.arguments[3] = p;
  space.arguments[4] = weights;
  space.results[0] = out0;
  space.results[1] = out1;
  return call_(space.arguments.data(), space.results.data(),
               space.integers.data(), space.work.data(), memory_) == 0;
}

std::shared_ptr<const CompiledOcp> CompiledOcp::Load(const std::string& path,
                                                     int instance) {
  std::shared_ptr<CompiledOcp> ocp(new CompiledOcp());
  ocp->library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (ocp->library_ == nullptr) {
    throw std::runtime_error("Cannot load " + path +
                             "; run bench/ocp/export.py first. " + dlerror());
  }
  void* library = ocp->library_;
  ocp->data_ = Symbol<const OcpProblemData*>(library, "ocp_problem_data");
  if (ocp->data_ == nullptr) {
    throw std::runtime_error(path + " is not an exported control problem");
  }
  if (instance != 0) {
    const int* count = Symbol<const int*>(library, "ocp_num_instances");
    if (instance < 0 || count == nullptr || instance >= *count) {
      throw std::runtime_error(path + " has no such instance");
    }
    ocp->data_ += instance;
  }
  if (const int* count = Symbol<const int*>(library, "ocp_num_quaternions")) {
    const int* offsets = Symbol<const int*>(library, "ocp_quaternions");
    ocp->quaternions_.assign(offsets, offsets + *count);
  }
  const OcpProblemData& data = *ocp->data_;
  for (int i = 0; i < data.num_kinds; ++i) {
    const std::string kind = std::string(data.kind_names[i]) + "_";
    auto get = [&](const char* name) {
      return CompiledFunction(library, kind + name);
    };
    StageFunctions f;
    f.num_states = data.num_states[i];
    f.num_controls = data.num_controls[i];
    f.num_parameters = data.num_parameters;
    f.num_residuals = data.num_residuals[i];
    f.num_constraints = data.num_constraints[i];
    f.has_cost = data.has_cost[i] != 0;
    f.dynamics = get("dynamics");
    f.dynamics_jacobian = get("dynamics_jacobian");
    f.dynamics_hessian = get("dynamics_hessian");
    f.residuals = get("residuals");
    f.residuals_jacobian = get("residuals_jacobian");
    f.residuals_hessian = get("residuals_hessian");
    f.cost = get("cost");
    f.cost_gradient = get("cost_gradient");
    f.cost_hessian = get("cost_hessian");
    f.constraints = get("constraints");
    f.constraints_jacobian = get("constraints_jacobian");
    f.constraints_hessian = get("constraints_hessian");
    ocp->kinds_.push_back(std::move(f));
  }
  ocp->x_offset_ = ocp->u_offset_ = ocp->c_offset_ = {0};
  for (int k = 0; k <= data.horizon; ++k) {
    const StageFunctions& f = ocp->stage(k);
    ocp->x_offset_.push_back(ocp->x_offset_.back() + f.num_states);
    ocp->u_offset_.push_back(ocp->u_offset_.back() + f.num_controls);
    ocp->c_offset_.push_back(ocp->c_offset_.back() + f.num_constraints);
  }
  return ocp;
}

std::shared_ptr<const CompiledOcp> CompiledOcp::LoadById(
    const std::string& id) {
  const char* suffix = "/problem" BENCH_LIBRARY_SUFFIX;
  const size_t at = id.find('@');
  const int instance =
      at == std::string::npos ? 0 : std::atoi(id.c_str() + at + 1);
  return Load(CacheFolder() + "/ocp/" + id.substr(0, at) + suffix, instance);
}

CompiledOcp::~CompiledOcp() {
  // The library stays loaded: copies of its functions may outlive this.
}

}  // namespace bench
