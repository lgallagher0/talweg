// The dense BLAS and LAPACK routines talweg uses. This is the only place that
// knows whose they are: Accelerate on macOS, any LAPACK 3.7 or later elsewhere.
//
// Matrices are column major, and symmetric or triangular ones are in the lower
// triangle. Integers have 32 bits. Everything runs on the calling thread.

#pragma once

#include "talweg/core/types.h"

namespace talweg::lapack {

// Tells the BLAS to use one thread, for the whole process, unless the variable
// OPENBLAS_NUM_THREADS is set. The functions below call it. Code that reaches
// the BLAS through another library, such as MUMPS, has to do so itself.
void UseOneThread();

// Bounded Bunch-Kaufman, P L D L' P', in place. D's diagonal stays in `a` and
// the rest of it goes to `off_diagonal`. Returns LAPACK's info.
int LdlFactor(Index n, double* a, Index lda, double* off_diagonal, int* pivots,
              double* work, Index work_size);
int LdlSolve(Index n, Index columns, const double* a, Index lda,
             const double* off_diagonal, const int* pivots, double* b,
             Index ldb);

// L L', in place. Returns LAPACK's info.
int CholeskyFactor(Index n, double* a, Index lda);
int CholeskySolve(Index n, Index columns, const double* a, Index lda, double* b,
                  Index ldb);

// x = L^-T x.
void SolveLowerTransposed(bool unit_diagonal, Index n, const double* l,
                          Index ldl, double* x);

// c += a b', where a is m x k and b is n x k. Everything is written.
void MatrixProductUpdate(Index m, Index n, Index k, const double* a, Index lda,
                         const double* b, Index ldb, double* c, Index ldc);

// c += a a', where a is n x k.
void SymmetricRankUpdate(Index n, Index k, const double* a, Index lda,
                         double* c, Index ldc);

}  // namespace talweg::lapack
