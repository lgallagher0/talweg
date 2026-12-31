#include "bench/nlp/opf/opf_problem.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace bench {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kDegree = std::numbers::pi / 180.0;

// The order of a branch's entries in the Hessian, as pairs of
// {angle_f, angle_t, v_f, v_t}.
constexpr std::pair<int, int> kHessianPairs[] = {{0, 0}, {1, 1}, {0, 1}, {0, 2},
                                                 {0, 3}, {1, 2}, {1, 3}, {2, 2},
                                                 {3, 3}, {2, 3}};

std::string CasePath(const std::string& name) {
  const char* root = std::getenv("TALWEG_PGLIB");
  const char* home = std::getenv("HOME");
  std::string path = root != nullptr
                         ? root
                         : std::string(home != nullptr ? home : "") +
                               "/.cache/talweg/pglib-opf";
  if (name.ends_with("__api")) path += "/api";
  if (name.ends_with("__sad")) path += "/sad";
  return path + "/pglib_" + name + ".m";
}

}  // namespace

std::unique_ptr<OpfProblem> OpfProblem::Open(const std::string& name,
                                             std::string* error) {
  const std::string path = CasePath(name);
  std::ifstream file(path);
  if (!file) {
    *error = "cannot read " + path + "; run bench/nlp/opf/fetch.sh";
    return nullptr;
  }
  std::ostringstream text;
  text << file.rdbuf();
  MatpowerCase data;
  if (!ParseMatpowerCase(text.str(), &data, error)) {
    *error = path + ": " + *error;
    return nullptr;
  }
  return Create(name, data, error);
}

std::unique_ptr<OpfProblem> OpfProblem::Create(const std::string& name,
                                               const MatpowerCase& data,
                                               std::string* error) {
  std::unique_ptr<OpfProblem> p(new OpfProblem());
  p->name_ = name;
  const double base = data.base_mva;

  std::unordered_map<int, int> bus_index;
  std::vector<MatpowerCase::Bus> buses;
  int reference = -1;
  for (const MatpowerCase::Bus& bus : data.buses) {
    if (bus.type == 4) continue;
    if (bus.type == 3) {
      if (reference >= 0) {
        *error = "more than one reference bus";
        return nullptr;
      }
      reference = static_cast<int>(buses.size());
    }
    if (!bus_index.emplace(bus.id, buses.size()).second) {
      *error = "two buses with the number " + std::to_string(bus.id);
      return nullptr;
    }
    buses.push_back(bus);
  }
  if (reference < 0) {
    *error = "no reference bus";
    return nullptr;
  }
  std::vector<int> generator_bus;
  std::vector<MatpowerCase::Generator> generators;
  for (const MatpowerCase::Generator& g : data.generators) {
    const auto bus = bus_index.find(g.bus);
    if (!g.is_on || bus == bus_index.end()) continue;
    generator_bus.push_back(bus->second);
    generators.push_back(g);
  }
  std::vector<MatpowerCase::Branch> branches;
  for (const MatpowerCase::Branch& b : data.branches) {
    if (!b.is_on || !bus_index.contains(b.from) || !bus_index.contains(b.to)) {
      continue;
    }
    if (b.from == b.to) {
      *error = "a branch from a bus to itself";
      return nullptr;
    }
    branches.push_back(b);
  }

  p->num_buses_ = static_cast<int>(buses.size());
  p->num_generators_ = static_cast<int>(generators.size());
  const int num_branches = static_cast<int>(branches.size());
  p->n_ = p->flow(num_branches, 0);
  p->m_ = p->branch_row(num_branches);
  p->x_start_.assign(p->n_, 0.0);
  p->x_lower_.assign(p->n_, -kInfinity);
  p->x_upper_.assign(p->n_, kInfinity);
  p->c_lower_.assign(p->m_, 0.0);
  p->c_upper_.assign(p->m_, 0.0);

  p->x_lower_[p->angle(reference)] = p->x_upper_[p->angle(reference)] = 0.0;
  for (int i = 0; i < p->num_buses_; ++i) {
    const MatpowerCase::Bus& bus = buses[i];
    p->g_shunt_.push_back(bus.g_shunt / base);
    p->b_shunt_.push_back(bus.b_shunt / base);
    p->x_start_[p->magnitude(i)] = 1.0;
    p->x_lower_[p->magnitude(i)] = bus.v_min;
    p->x_upper_[p->magnitude(i)] = bus.v_max;
    p->c_lower_[i] = p->c_upper_[i] = -bus.p_demand / base;
    p->c_lower_[p->num_buses_ + i] = -bus.q_demand / base;
    p->c_upper_[p->num_buses_ + i] = -bus.q_demand / base;
  }
  for (int k = 0; k < p->num_generators_; ++k) {
    const MatpowerCase::Generator& g = generators[k];
    p->x_lower_[p->p_generator(k)] = g.p_min / base;
    p->x_upper_[p->p_generator(k)] = g.p_max / base;
    p->x_lower_[p->q_generator(k)] = g.q_min / base;
    p->x_upper_[p->q_generator(k)] = g.q_max / base;
    p->generators_.push_back(
        {.c2 = g.c2 * base * base, .c1 = g.c1 * base, .hessian_slot = -1});
    p->fixed_cost_ += g.c0;
  }
  for (int l = 0; l < num_branches; ++l) {
    const MatpowerCase::Branch& data_l = branches[l];
    Branch b;
    b.from = bus_index[data_l.from];
    b.to = bus_index[data_l.to];
    const double z2 = data_l.r * data_l.r + data_l.x * data_l.x;
    const double g = data_l.r / z2;
    const double y = -data_l.x / z2;  // The series susceptance.
    const double charging = 0.5 * data_l.b;
    const double tap = data_l.ratio == 0.0 ? 1.0 : data_l.ratio;
    // The off-diagonal terms are divided by tap * e^(i shift) or its conjugate.
    const double re = std::cos(data_l.shift * kDegree) / tap;
    const double im = std::sin(data_l.shift * kDegree) / tap;
    b.a = {g / (tap * tap), -(y + charging) / (tap * tap), g, -(y + charging)};
    b.c = {-g * re + y * im, y * re + g * im, -g * re - y * im,
           y * re - g * im};
    b.s = {-y * re - g * im, -g * re + y * im, y * re - g * im,
           g * re + y * im};
    p->branches_.push_back(b);

    const double rate = data_l.rate / base;
    for (int k = 0; k < kFlows; ++k) {
      p->x_lower_[p->flow(l, k)] = -rate;
      p->x_upper_[p->flow(l, k)] = rate;
    }
    const int row = p->branch_row(l);
    for (int k : {4, 5}) {
      p->c_lower_[row + k] = -kInfinity;
      p->c_upper_[row + k] = rate * rate;
    }
    p->c_lower_[row + 6] = data_l.angle_min * kDegree;
    p->c_upper_[row + 6] = data_l.angle_max * kDegree;
  }
  for (int j = 0; j < p->n_; ++j) {
    if (!(p->x_lower_[j] <= p->x_upper_[j])) {
      *error = "a lower bound above its upper bound";
      return nullptr;
    }
    p->x_start_[j] = std::clamp(p->x_start_[j], p->x_lower_[j], p->x_upper_[j]);
  }
  p->BuildPatterns(generator_bus);
  return p;
}

void OpfProblem::BuildPatterns(const std::vector<int>& generator_bus) {
  // In the order in which EvalJacobian writes.
  const auto add = [&](int row, int col) {
    jacobian_.rows.push_back(row);
    jacobian_.cols.push_back(col);
  };
  for (int i = 0; i < num_buses_; ++i) {
    add(i, magnitude(i));
    add(num_buses_ + i, magnitude(i));
  }
  for (int k = 0; k < num_generators_; ++k) {
    add(generator_bus[k], p_generator(k));
    add(num_buses_ + generator_bus[k], q_generator(k));
  }
  for (int l = 0; l < static_cast<int>(branches_.size()); ++l) {
    const Branch& b = branches_[l];
    add(b.from, flow(l, 0));
    add(num_buses_ + b.from, flow(l, 1));
    add(b.to, flow(l, 2));
    add(num_buses_ + b.to, flow(l, 3));
    const int row = branch_row(l);
    for (int k = 0; k < kFlows; ++k) {
      add(row + k, flow(l, k));
      add(row + k, angle(b.from));
      add(row + k, angle(b.to));
      add(row + k, magnitude(b.from));
      add(row + k, magnitude(b.to));
    }
    for (int k = 0; k < kFlows; ++k) add(row + 4 + k / 2, flow(l, k));
    add(row + 6, angle(b.from));
    add(row + 6, angle(b.to));
  }

  // Parallel branches share entries. Slots are numbered in the order in which
  // entries first appear.
  std::unordered_map<std::int64_t, int> slots;
  const auto slot = [&](int i, int j) {
    const int row = std::max(i, j);
    const int col = std::min(i, j);
    const auto [it, inserted] =
        slots.try_emplace(static_cast<std::int64_t>(row) << 32 | col,
                          static_cast<int>(hessian_.rows.size()));
    if (inserted) {
      hessian_.rows.push_back(row);
      hessian_.cols.push_back(col);
    }
    return it->second;
  };
  for (int i = 0; i < num_buses_; ++i) {
    magnitude_slots_.push_back(slot(magnitude(i), magnitude(i)));
  }
  for (int k = 0; k < num_generators_; ++k) {
    if (generators_[k].c2 == 0.0) continue;
    generators_[k].hessian_slot = slot(p_generator(k), p_generator(k));
  }
  for (int l = 0; l < static_cast<int>(branches_.size()); ++l) {
    Branch& b = branches_[l];
    const int variables[] = {angle(b.from), angle(b.to), magnitude(b.from),
                             magnitude(b.to)};
    for (int e = 0; e < kBranchHessian; ++e) {
      const auto [i, j] = kHessianPairs[e];
      b.slots[e] = slot(variables[i], variables[j]);
    }
    for (int k = 0; k < kFlows; ++k) {
      flow_slots_.push_back(slot(flow(l, k), flow(l, k)));
    }
  }
}

double OpfProblem::EvalObjective(const double* x) {
  double cost = fixed_cost_;
  for (int k = 0; k < num_generators_; ++k) {
    const double power = x[p_generator(k)];
    cost += (generators_[k].c2 * power + generators_[k].c1) * power;
  }
  return cost;
}

void OpfProblem::EvalGradient(const double* x, double* gradient) {
  std::fill_n(gradient, n_, 0.0);
  for (int k = 0; k < num_generators_; ++k) {
    gradient[p_generator(k)] =
        2.0 * generators_[k].c2 * x[p_generator(k)] + generators_[k].c1;
  }
}

void OpfProblem::EvalConstraints(const double* x, double* values) {
  for (int i = 0; i < num_buses_; ++i) {
    const double v = x[magnitude(i)];
    values[i] = g_shunt_[i] * v * v;
    values[num_buses_ + i] = -b_shunt_[i] * v * v;
  }
  // The pattern starts with two entries per bus, then two per generator.
  for (int k = 0; k < num_generators_; ++k) {
    const int entry = 2 * (num_buses_ + k);
    values[jacobian_.rows[entry]] -= x[p_generator(k)];
    values[jacobian_.rows[entry + 1]] -= x[q_generator(k)];
  }
  for (int l = 0; l < static_cast<int>(branches_.size()); ++l) {
    const Branch& b = branches_[l];
    const double v_f = x[magnitude(b.from)];
    const double v_t = x[magnitude(b.to)];
    const double difference = x[angle(b.from)] - x[angle(b.to)];
    const double cosine = v_f * v_t * std::cos(difference);
    const double sine = v_f * v_t * std::sin(difference);
    const double* f = x + flow(l, 0);
    values[b.from] += f[0];
    values[num_buses_ + b.from] += f[1];
    values[b.to] += f[2];
    values[num_buses_ + b.to] += f[3];
    double* row = values + branch_row(l);
    for (int k = 0; k < kFlows; ++k) {
      const double v = k < 2 ? v_f : v_t;
      row[k] = f[k] - b.a[k] * v * v - b.c[k] * cosine - b.s[k] * sine;
    }
    row[4] = f[0] * f[0] + f[1] * f[1];
    row[5] = f[2] * f[2] + f[3] * f[3];
    row[6] = difference;
  }
}

void OpfProblem::EvalJacobian(const double* x, double* values) {
  double* out = values;
  for (int i = 0; i < num_buses_; ++i) {
    *out++ = 2.0 * g_shunt_[i] * x[magnitude(i)];
    *out++ = -2.0 * b_shunt_[i] * x[magnitude(i)];
  }
  out = std::fill_n(out, 2 * num_generators_, -1.0);
  for (int l = 0; l < static_cast<int>(branches_.size()); ++l) {
    const Branch& b = branches_[l];
    const double v_f = x[magnitude(b.from)];
    const double v_t = x[magnitude(b.to)];
    const double difference = x[angle(b.from)] - x[angle(b.to)];
    const double cosine = std::cos(difference);
    const double sine = std::sin(difference);
    const double* f = x + flow(l, 0);
    out = std::fill_n(out, kFlows, 1.0);
    for (int k = 0; k < kFlows; ++k) {
      const double w = b.c[k] * cosine + b.s[k] * sine;
      const double dw = v_f * v_t * (b.s[k] * cosine - b.c[k] * sine);
      *out++ = 1.0;
      *out++ = -dw;
      *out++ = dw;
      *out++ = -v_t * w - (k < 2 ? 2.0 * b.a[k] * v_f : 0.0);
      *out++ = -v_f * w - (k < 2 ? 0.0 : 2.0 * b.a[k] * v_t);
    }
    for (int k = 0; k < kFlows; ++k) *out++ = 2.0 * f[k];
    *out++ = 1.0;
    *out++ = -1.0;
  }
}

void OpfProblem::EvalHessian(const double* x, double objective_scale,
                             const double* lambda, double* values) {
  std::fill_n(values, hessian_.rows.size(), 0.0);
  for (int i = 0; i < num_buses_; ++i) {
    values[magnitude_slots_[i]] =
        2.0 * (lambda[i] * g_shunt_[i] - lambda[num_buses_ + i] * b_shunt_[i]);
  }
  for (const Generator& g : generators_) {
    if (g.hessian_slot >= 0) {
      values[g.hessian_slot] = 2.0 * objective_scale * g.c2;
    }
  }
  for (int l = 0; l < static_cast<int>(branches_.size()); ++l) {
    const Branch& b = branches_[l];
    const double* y = lambda + branch_row(l);
    double c = 0.0, s = 0.0;
    for (int k = 0; k < kFlows; ++k) {
      c -= y[k] * b.c[k];
      s -= y[k] * b.s[k];
    }
    const double v_f = x[magnitude(b.from)];
    const double v_t = x[magnitude(b.to)];
    const double difference = x[angle(b.from)] - x[angle(b.to)];
    const double cosine = std::cos(difference);
    const double sine = std::sin(difference);
    const double w = c * cosine + s * sine;
    const double dw = s * cosine - c * sine;
    const double entries[] = {-v_f * v_t * w,
                              -v_f * v_t * w,
                              v_f * v_t * w,
                              v_t * dw,
                              v_f * dw,
                              -v_t * dw,
                              -v_f * dw,
                              -2.0 * (y[0] * b.a[0] + y[1] * b.a[1]),
                              -2.0 * (y[2] * b.a[2] + y[3] * b.a[3]),
                              w};
    for (int e = 0; e < kBranchHessian; ++e) values[b.slots[e]] += entries[e];
    for (int k = 0; k < kFlows; ++k) {
      values[flow_slots_[kFlows * l + k]] = 2.0 * y[4 + k / 2];
    }
  }
}

}  // namespace bench
