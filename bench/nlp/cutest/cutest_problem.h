#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "bench/nlp/nlp_problem.h"

namespace bench {

// One compiled CUTEst problem.
//
// CUTEst keeps global state: a process can open one problem in its lifetime.
class CutestProblem final : public NlpProblem {
 public:
  // Opens ~/.cache/talweg/cutest/problems/<name>, or the same directory under
  // $TALWEG_CUTEST. Returns null and sets `error` on failure.
  static std::unique_ptr<CutestProblem> Open(const std::string& name,
                                             std::string* error);

 protected:
  double EvalObjective(const double* x) override;
  void EvalGradient(const double* x, double* gradient) override;
  void EvalConstraints(const double* x, double* values) override;
  void EvalJacobian(const double* x, double* values) override;
  void EvalHessian(const double* x, double objective_scale,
                   const double* lambda, double* values) override;

 private:
  // How CUTEst's triplets map to a pattern.
  struct Triplets {
    // slot[k] is where CUTEst's k-th entry goes, given that it reports the
    // entry raw_rows[k], raw_cols[k]. Several entries may share a slot.
    std::vector<int> slot;
    std::vector<int> raw_rows;
    std::vector<int> raw_cols;
    std::unordered_map<std::int64_t, int> slots;  // Of row * 2^32 + col.
  };

  CutestProblem() = default;
  // Adds buffered triplets [0, count) to `values`.
  void Scatter(const Triplets& triplets, int count, double scale,
               double* values) const;
  void BuildPattern(int count, Triplets* triplets, Pattern* pattern);

  Triplets jacobian_triplets_;
  Triplets hessian_triplets_;

  // Triplets as CUTEst returns them, converted to zero based (row, col).
  std::vector<double> buffer_values_;
  std::vector<int> buffer_rows_;
  std::vector<int> buffer_cols_;
  std::vector<double> scaled_lambda_;
};

}  // namespace bench
