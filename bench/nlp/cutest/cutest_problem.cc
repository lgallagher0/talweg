#include "bench/nlp/cutest/cutest_problem.h"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

extern "C" {
#include "cutest.h"
}

namespace bench {
namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr int kDataUnit = 42;
constexpr int kScratchUnit = 11;
constexpr int kErrorUnit = 6;

std::string ProblemDirectory(const std::string& name) {
  const char* root = std::getenv("TALWEG_CUTEST");
  if (root != nullptr) return std::string(root) + "/problems/" + name;
  const char* home = std::getenv("HOME");
  return std::string(home != nullptr ? home : "") +
         "/.cache/talweg/cutest/problems/" + name;
}

std::int64_t SlotKey(int row, int col) {
  return static_cast<std::int64_t>(row) << 32 | col;
}

void MakeInfinite(std::vector<double>* lower, std::vector<double>* upper) {
  for (double& v : *lower) {
    if (v <= -CUTE_INF) v = -kInfinity;
  }
  for (double& v : *upper) {
    if (v >= CUTE_INF) v = kInfinity;
  }
}

}  // namespace

std::unique_ptr<CutestProblem> CutestProblem::Open(const std::string& name,
                                                   std::string* error) {
  static bool opened = false;
  if (opened) {
    *error = "CUTEst allows one problem per process";
    return nullptr;
  }
  const std::string directory = ProblemDirectory(name);
  const std::string library = directory + "/problem" BENCH_LIBRARY_SUFFIX;
  const std::string data = directory + "/OUTSDIF.d";
  if (access(library.c_str(), R_OK) != 0 || access(data.c_str(), R_OK) != 0) {
    *error = "no compiled problem in " + directory +
             "; run bench/nlp/cutest/build_problems.py";
    return nullptr;
  }
  opened = true;
  CUTEST_load_routines(library.c_str());

  integer status = 0;
  FORTRAN_open(&kDataUnit, data.c_str(), &status);
  if (status != 0) {
    *error = "cannot open " + data;
    return nullptr;
  }
  std::unique_ptr<CutestProblem> p(new CutestProblem());
  p->name_ = name;
  CUTEST_cdimen(&status, &kDataUnit, &p->n_, &p->m_);
  const int n = p->n_;
  const int m = p->m_;
  p->x_start_.resize(n);
  p->x_lower_.resize(n);
  p->x_upper_.resize(n);
  p->c_lower_.resize(m);
  p->c_upper_.resize(m);
  p->scaled_lambda_.resize(m);
  // CUTEst has separate routines for problems without constraints.
  if (m == 0) {
    CUTEST_usetup(&status, &kDataUnit, &kErrorUnit, &kScratchUnit, &p->n_,
                  p->x_start_.data(), p->x_lower_.data(), p->x_upper_.data());
  } else {
    std::vector<double> lambda(m);
    std::unique_ptr<logical[]> equation(new logical[m]);
    std::unique_ptr<logical[]> linear(new logical[m]);
    const integer keep_order = 0;
    CUTEST_csetup(&status, &kDataUnit, &kErrorUnit, &kScratchUnit, &p->n_,
                  &p->m_, p->x_start_.data(), p->x_lower_.data(),
                  p->x_upper_.data(), lambda.data(), p->c_lower_.data(),
                  p->c_upper_.data(), equation.get(), linear.get(), &keep_order,
                  &keep_order, &keep_order);
  }
  if (status != 0) {
    *error = "CUTEst set-up failed with status " + std::to_string(status);
    return nullptr;
  }
  MakeInfinite(&p->x_lower_, &p->x_upper_);
  MakeInfinite(&p->c_lower_, &p->c_upper_);

  // Read both patterns once, at the start.
  integer jacobian_capacity = 0;
  integer hessian_capacity = 0;
  if (m == 0) {
    CUTEST_udimsh(&status, &hessian_capacity);
  } else {
    CUTEST_cdimsj(&status, &jacobian_capacity);
    CUTEST_cdimsh(&status, &hessian_capacity);
  }
  const int capacity = std::max({1, jacobian_capacity, hessian_capacity});
  p->buffer_values_.resize(capacity);
  p->buffer_rows_.resize(capacity);
  p->buffer_cols_.resize(capacity);
  integer count = 0;
  if (m > 0) {
    const logical with_jacobian = true;
    std::vector<double> values(m);
    CUTEST_ccfsg(&status, &n, &m, p->x_start_.data(), values.data(), &count,
                 &capacity, p->buffer_values_.data(), p->buffer_cols_.data(),
                 p->buffer_rows_.data(), &with_jacobian);
    p->BuildPattern(count, &p->jacobian_triplets_, &p->jacobian_);
    CUTEST_cshp(&status, &n, &count, &capacity, p->buffer_rows_.data(),
                p->buffer_cols_.data());
  } else {
    CUTEST_ushp(&status, &n, &count, &capacity, p->buffer_rows_.data(),
                p->buffer_cols_.data());
  }
  // CUTEst returns the upper triangle; swapping gives the lower one.
  for (int k = 0; k < count; ++k) {
    if (p->buffer_rows_[k] < p->buffer_cols_[k]) {
      std::swap(p->buffer_rows_[k], p->buffer_cols_[k]);
    }
  }
  p->BuildPattern(count, &p->hessian_triplets_, &p->hessian_);
  return p;
}

void CutestProblem::BuildPattern(int count, Triplets* triplets,
                                 Pattern* pattern) {
  for (int k = 0; k < count; ++k) {
    const int row = buffer_rows_[k] - 1;
    const int col = buffer_cols_[k] - 1;
    const auto [it, inserted] = triplets->slots.try_emplace(
        SlotKey(row, col), static_cast<int>(pattern->rows.size()));
    if (inserted) {
      pattern->rows.push_back(row);
      pattern->cols.push_back(col);
    }
    triplets->raw_rows.push_back(row);
    triplets->raw_cols.push_back(col);
    triplets->slot.push_back(it->second);
  }
}

void CutestProblem::Scatter(const Triplets& triplets, int count, double scale,
                            double* values) const {
  const int known = static_cast<int>(triplets.slot.size());
  for (int k = 0; k < count; ++k) {
    const int row = buffer_rows_[k] - 1;
    const int col = buffer_cols_[k] - 1;
    int slot = -1;
    if (k < known && triplets.raw_rows[k] == row &&
        triplets.raw_cols[k] == col) {
      slot = triplets.slot[k];
    } else {
      // The order changed, as it can for the constraint-only Hessian.
      const auto found = triplets.slots.find(SlotKey(row, col));
      if (found != triplets.slots.end()) slot = found->second;
    }
    if (slot >= 0) {
      values[slot] += scale * buffer_values_[k];
    } else if (buffer_values_[k] != 0.0) {
      // An entry outside the fixed pattern would be silently lost.
      std::fprintf(stderr, "%s: entry (%d, %d) is outside the pattern\n",
                   name_.c_str(), row, col);
      std::abort();
    }
  }
}

double CutestProblem::EvalObjective(const double* x) {
  integer status = 0;
  double value = 0.0;
  if (m_ == 0) {
    CUTEST_ufn(&status, &n_, x, &value);
  } else {
    const logical with_gradient = false;
    std::vector<double> unused(n_);
    CUTEST_cofg(&status, &n_, x, &value, unused.data(), &with_gradient);
  }
  return status == 0 ? value : kNan;
}

void CutestProblem::EvalGradient(const double* x, double* gradient) {
  integer status = 0;
  double value = 0.0;
  if (m_ == 0) {
    CUTEST_ugr(&status, &n_, x, gradient);
  } else {
    const logical with_gradient = true;
    CUTEST_cofg(&status, &n_, x, &value, gradient, &with_gradient);
  }
  if (status != 0) std::fill_n(gradient, n_, kNan);
}

void CutestProblem::EvalConstraints(const double* x, double* values) {
  integer status = 0;
  CUTEST_ccf(&status, &n_, &m_, x, values);
  if (status != 0) std::fill_n(values, m_, kNan);
}

void CutestProblem::EvalJacobian(const double* x, double* values) {
  integer status = 0;
  integer count = 0;
  const integer capacity = static_cast<int>(buffer_values_.size());
  const logical with_jacobian = true;
  std::vector<double> unused(m_);
  CUTEST_ccfsg(&status, &n_, &m_, x, unused.data(), &count, &capacity,
               buffer_values_.data(), buffer_cols_.data(), buffer_rows_.data(),
               &with_jacobian);
  const int size = static_cast<int>(jacobian_.rows.size());
  std::fill_n(values, size, status == 0 ? 0.0 : kNan);
  if (status == 0) Scatter(jacobian_triplets_, count, 1.0, values);
}

void CutestProblem::EvalHessian(const double* x, double objective_scale,
                                const double* lambda, double* values) {
  integer status = 0;
  integer count = 0;
  const integer capacity = static_cast<int>(buffer_values_.size());
  double scale = objective_scale;
  if (m_ == 0) {
    CUTEST_ush(&status, &n_, x, &count, &capacity, buffer_values_.data(),
               buffer_rows_.data(), buffer_cols_.data());
  } else if (objective_scale == 0.0) {
    scale = 1.0;
    CUTEST_cshc(&status, &n_, &m_, x, lambda, &count, &capacity,
                buffer_values_.data(), buffer_rows_.data(),
                buffer_cols_.data());
  } else {
    // CUTEst fixes the objective's weight at 1, so scale around it.
    for (int i = 0; i < m_; ++i) {
      scaled_lambda_[i] = lambda[i] / objective_scale;
    }
    CUTEST_csh(&status, &n_, &m_, x, scaled_lambda_.data(), &count, &capacity,
               buffer_values_.data(), buffer_rows_.data(), buffer_cols_.data());
  }
  const int size = static_cast<int>(hessian_.rows.size());
  std::fill_n(values, size, status == 0 ? 0.0 : kNan);
  if (status != 0) return;
  for (int k = 0; k < count; ++k) {
    if (buffer_rows_[k] < buffer_cols_[k]) {
      std::swap(buffer_rows_[k], buffer_cols_[k]);
    }
  }
  Scatter(hessian_triplets_, count, scale, values);
}

}  // namespace bench
