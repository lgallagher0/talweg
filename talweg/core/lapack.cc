#include "talweg/core/lapack.h"

#include <cstddef>
#include <cstdlib>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
// Accelerate's declarations have no string lengths.
#define TALWEG_LENGTHS_1
#define TALWEG_LENGTHS_3
#else
// Fortran compilers pass the length of each string after all other arguments.
#define TALWEG_LENGTHS_1 , 1
#define TALWEG_LENGTHS_3 , 1, 1, 1
extern "C" {
void dsytrf_rk_(const char* uplo, const int* n, double* a, const int* lda,
                double* e, int* ipiv, double* work, const int* lwork, int* info,
                std::size_t);
void dsytrs_3_(const char* uplo, const int* n, const int* nrhs, const double* a,
               const int* lda, const double* e, const int* ipiv, double* b,
               const int* ldb, int* info, std::size_t);
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda,
             int* info, std::size_t);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a,
             const int* lda, double* b, const int* ldb, int* info, std::size_t);
void dtrsv_(const char* uplo, const char* trans, const char* diag, const int* n,
            const double* a, const int* lda, double* x, const int* incx,
            std::size_t, std::size_t, std::size_t);
void dgemm_(const char* trans_a, const char* trans_b, const int* m,
            const int* n, const int* k, const double* alpha, const double* a,
            const int* lda, const double* b, const int* ldb, const double* beta,
            double* c, const int* ldc, std::size_t, std::size_t);
void dsyrk_(const char* uplo, const char* trans, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda,
            const double* beta, double* c, const int* ldc, std::size_t,
            std::size_t);
#ifdef TALWEG_OPENBLAS
void openblas_set_num_threads(int);
#endif
}
#endif

namespace talweg::lapack {
namespace {

int Int(Index value) { return static_cast<int>(value); }

}  // namespace

void UseOneThread() {
#ifdef TALWEG_OPENBLAS
  static const bool done = [] {
    if (std::getenv("OPENBLAS_NUM_THREADS") == nullptr) {
      openblas_set_num_threads(1);
    }
    return true;
  }();
  (void)done;
#endif
}

int LdlFactor(Index n, double* a, Index lda, double* off_diagonal, int* pivots,
              double* work, Index work_size) {
  UseOneThread();
  const int size = Int(n), stride = Int(lda), length = Int(work_size);
  int info = 0;
  dsytrf_rk_("L", &size, a, &stride, off_diagonal, pivots, work, &length,
             &info TALWEG_LENGTHS_1);
  return info;
}

int LdlSolve(Index n, Index columns, const double* a, Index lda,
             const double* off_diagonal, const int* pivots, double* b,
             Index ldb) {
  UseOneThread();
  const int size = Int(n), count = Int(columns), stride = Int(lda),
            stride_b = Int(ldb);
  int info = 0;
  dsytrs_3_("L", &size, &count, a, &stride, off_diagonal, pivots, b, &stride_b,
            &info TALWEG_LENGTHS_1);
  return info;
}

int CholeskyFactor(Index n, double* a, Index lda) {
  UseOneThread();
  const int size = Int(n), stride = Int(lda);
  int info = 0;
  dpotrf_("L", &size, a, &stride, &info TALWEG_LENGTHS_1);
  return info;
}

int CholeskySolve(Index n, Index columns, const double* a, Index lda, double* b,
                  Index ldb) {
  UseOneThread();
  const int size = Int(n), count = Int(columns), stride = Int(lda),
            stride_b = Int(ldb);
  int info = 0;
  dpotrs_("L", &size, &count, a, &stride, b, &stride_b, &info TALWEG_LENGTHS_1);
  return info;
}

void SolveLowerTransposed(bool unit_diagonal, Index n, const double* l,
                          Index ldl, double* x) {
  UseOneThread();
#ifdef __APPLE__
  cblas_dtrsv(CblasColMajor, CblasLower, CblasTrans,
              unit_diagonal ? CblasUnit : CblasNonUnit, Int(n), l, Int(ldl), x,
              1);
#else
  const int size = Int(n), stride = Int(ldl), one = 1;
  dtrsv_("L", "T", unit_diagonal ? "U" : "N", &size, l, &stride, x,
         &one TALWEG_LENGTHS_3);
#endif
}

void MatrixProductUpdate(Index m, Index n, Index k, const double* a, Index lda,
                         const double* b, Index ldb, double* c, Index ldc) {
  UseOneThread();
#ifdef __APPLE__
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, Int(m), Int(n), Int(k),
              1.0, a, Int(lda), b, Int(ldb), 1.0, c, Int(ldc));
#else
  const int rows = Int(m), cols = Int(n), depth = Int(k), stride_a = Int(lda),
            stride_b = Int(ldb), stride_c = Int(ldc);
  const double one = 1.0;
  dgemm_("N", "T", &rows, &cols, &depth, &one, a, &stride_a, b, &stride_b, &one,
         c, &stride_c, 1, 1);
#endif
}

void SymmetricRankUpdate(Index n, Index k, const double* a, Index lda,
                         double* c, Index ldc) {
  UseOneThread();
#ifdef __APPLE__
  cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, Int(n), Int(k), 1.0, a,
              Int(lda), 1.0, c, Int(ldc));
#else
  const int size = Int(n), depth = Int(k), stride = Int(lda),
            stride_c = Int(ldc);
  const double one = 1.0;
  dsyrk_("L", "N", &size, &depth, &one, a, &stride, &one, c, &stride_c, 1, 1);
#endif
}

}  // namespace talweg::lapack
