// Dense LDL with LAPACK's bounded Bunch-Kaufman pivoting. It costs the same as
// the standard kind, but also bounds the entries of L, so that small pivots
// reveal a singular matrix.

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "talweg/core/lapack.h"
#include "talweg/linalg/dense_kkt.h"
#include "talweg/linalg/solvers.h"
#include "talweg/linalg/tiny_pivots.h"

namespace talweg {
namespace {

// Up to this size, LAPACK's unblocked method is faster.
constexpr Index kMaxUnblockedSize = 128;
constexpr Index kBlockSize = 64;
// A second try without folding may add this many times the rows and columns.
constexpr Index kMaxUnfolded = 3;

class DenseLdl final : public KktSolver {
 public:
  absl::Status Analyze(const KktSystem& system) override {
    kkt_.Analyze(system);
    const Index size = system.num_steps() + system.num_rows();
    pivots_.resize(size);
    off_diagonal_.resize(size);
    direction_.resize(size);
    scale_.resize(size);
    row_max_.resize(size);
    work_.resize(size <= kMaxUnblockedSize ? size + 1 : size * kBlockSize);
    return absl::OkStatus();
  }
  bool supports_low_rank() const override { return true; }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    const FactorResult result = FactorOnce(system, /*keep_rows=*/false);
    // Variables without a Hessian are held by rows alone. If several stiff rows
    // hold the same ones, folding hides the entries that tell those apart.
    if (result.inertia.has_value() && result.inertia->zero > 0 &&
        kkt_.num_folded() > 0 &&
        kkt_.num_folded() <= kMaxUnfolded * kkt_.size() + kBlockSize) {
      return FactorOnce(system, /*keep_rows=*/true);
    }
    return result;
  }

  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    kkt_.Reduce(rhs, reduced_);
    const Index n = kkt_.size();
    if (n > 0 && rhs.cols() > 0) {
      const auto scale = scale_.head(n).asDiagonal();
      reduced_ = scale * reduced_;
      if (tiny_.count() > 0) scaled_rhs_ = reduced_;
      lapack::LdlSolve(n, rhs.cols(), kkt_.data(), n, off_diagonal_.data(),
                       pivots_.data(), reduced_.data(), n);
      // Tiny pivots were made huge, which leaves their directions out.
      if (tiny_.count() > 0) tiny_.AddSolution(scaled_rhs_, &reduced_);
      reduced_ = scale * reduced_;
    }
    kkt_.Expand(reduced_, rhs);
  }

 private:
  FactorResult FactorOnce(const KktSystem& system, bool keep_rows) {
    if (!kkt_.Build(system, keep_rows)) {
      return {FactorStatus::kFailed, std::nullopt};
    }
    const Index size = kkt_.size();
    auto k = kkt_.matrix();
    auto scale = scale_.head(size);
    Equilibrate(
        [&](const VectorRef& s, VectorRef result) {
          result.setZero();
          for (Index j = 0; j < size; ++j) {
            double largest = std::max(result[j], std::abs(k(j, j)) * s[j]);
            for (Index i = j + 1; i < size; ++i) {
              const double value = std::abs(k(i, j));
              result[i] = std::max(result[i], value * s[j]);
              largest = std::max(largest, value * s[i]);
            }
            result[j] = largest;
          }
          result.array() *= s.array();
        },
        scale, row_max_.head(size));
    for (Index j = 0; j < size; ++j) {
      k.col(j).tail(size - j).array() *=
          scale[j] * scale.tail(size - j).array();
    }

    copy_ = k;
    if (size > 0) {
      const Index work_size = size <= kMaxUnblockedSize ? 1 : work_.size();
      const int info =
          lapack::LdlFactor(size, k.data(), size, off_diagonal_.data(),
                            pivots_.data(), work_.data(), work_size);
      if (info < 0) return {FactorStatus::kFailed, std::nullopt};
    }
    Inertia inertia = CountPivots(k);
    inertia.positive += kkt_.num_positive_left_out();
    inertia.negative += kkt_.num_negative_left_out();
    return {ClassifyInertia(inertia, system.num_steps(), system.num_rows()),
            inertia};
  }

  Inertia CountPivots(Eigen::Map<Eigen::MatrixXd> k) {
    const double zero = ZeroPivot(k.rows());
    tiny_.Clear();
    Inertia inertia;
    for (Index j = 0; j < k.rows(); ++j) {
      if (pivots_[j] < 0) {
        const double largest =
            std::max({std::abs(k(j, j)), std::abs(off_diagonal_[j]),
                      std::abs(k(j + 1, j + 1))});
        if (largest > zero) {
          // Pivoting only makes a 2 x 2 block if its determinant is negative.
          ++inertia.positive;
          ++inertia.negative;
          ++j;
          continue;
        }
        // A block of roundoff. Treat it as two pivots.
        for (Index i : {j, j + 1}) {
          pivots_[i] = -pivots_[i];
          off_diagonal_[i] = 0.0;
          k(i, i) = 0.0;
        }
      }
      if (std::abs(k(j, j)) <= zero) {
        AddTinyPivot(j);
      } else {
        ++(k(j, j) > 0.0 ? inertia.positive : inertia.negative);
      }
    }
    if (tiny_.count() == 0) return inertia;
    for (Index j : tiny_pivots_) k(j, j) = 1e150;  // See SolveFactored.
    tiny_pivots_.clear();
    tiny_.Resolve(
        [&](const VectorRef& v, VectorRef product, VectorRef size) {
          product.noalias() = copy_.selfadjointView<Eigen::Lower>() * v;
          size.setZero();
          for (Index c = 0; c < v.size(); ++c) {
            for (Index r = c; r < v.size(); ++r) {
              const double value = std::abs(copy_(r, c));
              size[r] += value * std::abs(v[c]);
              if (r != c) size[c] += value * std::abs(v[r]);
            }
          }
        },
        &inertia);
    return inertia;
  }

  // With K = P L D L' P', pivot j belongs to the direction P L^-T e_j.
  void AddTinyPivot(Index j) {
    const Index size = kkt_.size();
    auto v = direction_.head(size);
    v.setZero();
    v[j] = 1.0;
    lapack::SolveLowerTransposed(/*unit_diagonal=*/true, j + 1, kkt_.data(),
                                 size, v.data());
    for (Index i = size - 1; i >= 0; --i) {
      std::swap(v[i], v[std::abs(pivots_[i]) - 1]);
    }
    tiny_.Add(v);
    tiny_pivots_.push_back(j);
  }

  DenseKkt kkt_{DenseKkt::Folding::kWhenSafe};
  std::vector<int> pivots_;
  Eigen::VectorXd off_diagonal_;  // Of D's 2 x 2 blocks.
  Eigen::MatrixXd copy_;          // Of the matrix, before factoring.
  TinyPivots tiny_;
  std::vector<Index> tiny_pivots_;
  Eigen::VectorXd direction_;
  Eigen::VectorXd scale_;
  Eigen::VectorXd row_max_;
  Eigen::VectorXd work_;
  Eigen::MatrixXd reduced_;
  Eigen::MatrixXd scaled_rhs_;
};

}  // namespace

std::unique_ptr<KktSolver> MakeDenseLdl() {
  return std::make_unique<DenseLdl>();
}

}  // namespace talweg
