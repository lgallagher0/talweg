// One step of the recursion: minimize over some variables, for every value of
// the rest.
//
// Stages, regularized dynamics, the first state and the parameters are all the
// same small problem. Given z = [u; x], with u to be eliminated,
//
//   minimize    1/2 z' M z - r' z
//   subject to  E z = e               exact rows, multipliers y_e
//               C z - D y_c = c       regularized rows, multipliers y_c
//
// the result is a problem in x alone: a matrix P, a vector q and the exact rows
// that no choice of u can satisfy, now rows in x.

#pragma once

#include <memory>

#include "slop/core/types.h"
#include "slop/riccati/kernels.h"

namespace slop::riccati {

// The tolerance of SizedRows: what cancellation left of an entry of an exact
// row counts as zero below this share of its terms. Refinement corrects for
// what is dropped.
inline constexpr double kRankTolerance = 1e-8;

// A pivot of a reduced Hessian has to be larger than this times its diagonal.
inline constexpr double kPivotTolerance = 1e-14;

// Memory handed out in the order it is first used, so that a pass over the
// horizon walks through it in one direction. Pages that are never used cost
// nothing.
template <typename T>
class Arena {
 public:
  void Reserve(Index size) {
    data_.reset(new T[size]);
    capacity_ = size;
    used_ = 0;
  }
  void Clear() { used_ = 0; }
  // Takes back what was handed out since `pointer`.
  void Return(const T* pointer) { used_ = pointer - data_.get(); }
  T* Take(Index size) {
    T* result = data_.get() + used_;
    used_ += (size + 1) & ~Index{1};  // Keeps doubles aligned to 16 bytes.
    eigen_assert(used_ <= capacity_);
    return result;
  }

 private:
  std::unique_ptr<T[]> data_;
  Index capacity_ = 0;
  Index used_ = 0;
};

struct Arenas {
  Arena<double> factors;
  Arena<double> vectors;  // What a solve keeps between its two passes.
  Arena<int> indices;
};

// The results of eliminations of rows, in the order they were made. They do not
// depend on the Hessian. If only that has changed, a factorization finds the
// same ones here, up to where the last one stopped. Saves 3 to 5% of a solve of
// robots, `insurance` and `bioreactor`, and 18% of an SQP step of Go2.
class RowTape {
 public:
  void Reserve(Index numbers, Index indices);
  // What one elimination can take at most.
  static Index MaxNumbers(Index rows, Index cols) {
    return rows * (rows + 2 * cols);
  }
  static Index MaxIndices(Index num_pivots) { return num_pivots + 1; }

  // Back to the first one, which is a new one unless `keep`.
  void Rewind(bool keep);
  // Whether the next one is known.
  bool knows_next() const { return next_index_ < num_indices_; }

  // See RankRevealingEliminate. Play() sets the same things and returns the
  // rank. Of the rows it leaves alone what no caller reads.
  Index Play(SizedRows rows, Index num_pivots, MatrixMap transform, int* swaps);
  void Record(const SizedRows& rows, Index num_pivots, Index rank,
              const MatrixMap& transform, const int* swaps);

 private:
  // Calls visit(block) for the parts that callers read, apart from ones and
  // zeros.
  template <typename Visit>
  static void ForEachPart(const SizedRows& rows, Index num_pivots, Index rank,
                          const MatrixMap& transform, const Visit& visit);

  std::unique_ptr<double[]> numbers_;
  std::unique_ptr<int[]> indices_;
  Index next_number_ = 0;
  Index next_index_ = 0;
  Index num_indices_ = 0;
  Index capacity_ = 0;
  Index index_capacity_ = 0;
};

class Elimination {
 public:
  // What one Factor() can take from the arenas at most.
  static Index MaxFactors(Index nu, Index nx, Index num_exact,
                          Index num_regularized);
  static Index MaxVectors(Index nu, Index num_exact, Index num_regularized);
  static Index MaxIndices(Index nu, Index num_regularized);

  // `m` is square with the lower triangle set, `e` and `c` have its number of
  // columns. All are overwritten. `column_size` says for each of the variables
  // to eliminate how large its entries typically are, relative to their rows.
  // On success the last nx rows and columns of `m` hold P, in the lower
  // triangle, and leftover() rows at the end of `e` hold the rows in x, in its
  // last nx columns, in units of their own. If the tape knows the next
  // elimination, only the sizes of `e` and `column_size` matter on entry.
  PivotStatus Factor(Index nu, MatrixMap m, SizedRows e, double* column_size,
                     MatrixMap c, const double* d, RowTape& tape,
                     Arenas& arenas);

  Index leftover() const { return ne_ - rank_; }

  // Turns r_x into q. `e` and `c` are the right-hand sides of the rows. The
  // leftover rows' new ones are in leftover_rhs().
  void Backward(const double* r_u, double* r_x, const double* e,
                const double* c);
  const double* leftover_rhs() const { return e_hat_ + rank_; }

  // Finds u and the multipliers, given x and those of the leftover rows.
  // `work` has room for nu + nx + the exact rows.
  void Forward(const double* x, const double* y_leftover, double* u,
               double* y_e, double* y_c, double* work) const;

  // u = gain * x + ..., with `gain` of size nu x nx. `work` has room for
  // (2 nu + nx + the regularized rows) x nx.
  void Gain(MatrixMap gain, double* work) const;

 private:
  enum class Method : unsigned char { kCholesky, kQuasiDefinite, kIndefinite };

  // Solves the exact rows for some of the controls. Sets rank_ and order_,
  // which holds the swaps.
  PivotStatus EliminateRows(SizedRows rows, double* column_size,
                            MatrixMap transform, Arenas& arenas);
  // Substitutes the controls that the exact rows determine into M and C.
  void EliminateDetermined(MatrixMap m, const MatrixMap& e, MatrixMap c,
                           double* size, Arenas& arenas);
  // Minimizes over the free ones.
  PivotStatus FactorReduced(MatrixMap m, const MatrixMap& c, const double* d,
                            const double* size, Arenas& arenas);

  Index nu_ = 0;
  Index nx_ = 0;
  Index ne_ = 0;
  Index nc_ = 0;
  Index rank_ = 0;
  Index nf_ = 0;  // Controls left free by the exact rows.
  Method method_ = Method::kCholesky;

  // Exact rows. Controls are reordered to [b, f], where b are determined:
  // u_b = e_hat - v * [u_f; x].
  int* order_ = nullptr;
  double* transform_ = nullptr;  // ne x ne.
  double* v_ = nullptr;          // rank x (nf + nx).
  double* m_b_ = nullptr;        // n x rank: columns b of M, reordered.
  double* q_ = nullptr;          // (nf + nx) x rank.
  double* c_b_ = nullptr;        // nc x rank.

  // Free controls. Cholesky: [L; L_x] is (nf + nx) x nf.
  double* l_ = nullptr;
  // With regularized rows also C_f L^-T, the Cholesky factor of the Schur
  // complement S = D + C_f R^-1 C_f', and what x adds to the rows, times
  // L_s^-1.
  double* c_f_ = nullptr;
  double* l_s_ = nullptr;
  double* c_x_ = nullptr;
  // Indefinite: factors of [R C_f'; C_f -D] and its solution for x.
  IndefiniteFactor k_;
  double* k_x_ = nullptr;  // (nf + nc) x nx.

  // Vectors.
  double* e_hat_ = nullptr;  // ne
  double* r_b_ = nullptr;    // rank
  double* w_ = nullptr;      // nf + nc
};

}  // namespace slop::riccati
