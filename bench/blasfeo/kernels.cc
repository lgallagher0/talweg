// Times BLASFEO's dense kernels, or with TALWEG_KERNELS those of
// talweg/riccati/kernels.h, on square matrices. Prints "<kernel> <n> <ns>".
// Compiled once per library; bench/blasfeo.py makes the table.
//
// Every library works in the storage it likes best, without counting the
// conversion: columns for talweg, panels for BLASFEO. That is how the Riccati
// recursions of talweg and FATROP use them. No operation changes its input, so
// that repeating it does not run into huge or tiny numbers:
//
//   dgemm    C = C + A B'  (talweg: C + A B)
//   dsyrk    C = C + A A', lower triangle
//   dtrsm    X = L^-1 B, including a copy of B
//   dpotrf   L L' = S, including a copy of S
//   panel    dpotrf of S with X = B L^-T for n rows below it, in one call

#include <cstdio>
#include <vector>

#include "Eigen/Dense"
#include "bench/blasfeo/timing.h"

#ifdef TALWEG_KERNELS
#include "talweg/riccati/kernels.h"
#else
extern "C" {
#include <blasfeo.h>
}
#endif

namespace {

using Eigen::MatrixXd;

struct Inputs {
  explicit Inputs(int n) {
    std::srand(1);
    a = MatrixXd::Random(n, n);
    b = MatrixXd::Random(n, n);
    spd = a * a.transpose() + n * MatrixXd::Identity(n, n);
    l = spd.llt().matrixL();
    tall.resize(2 * n, n);
    tall << spd, b;
  }
  MatrixXd a, b, spd, l, tall;
};

void Report(const char* name, int n, double time) {
  std::printf("%s %d %.17g\n", name, n, time);
  std::fflush(stdout);
}

// Largest error of the results, so that a broken build cannot look fast.
double worst = 0.0;
void Check(const MatrixXd& got, const MatrixXd& want) {
  worst = std::max(
      worst, (got - want).cwiseAbs().maxCoeff() / want.cwiseAbs().maxCoeff());
}
MatrixXd Lower(const MatrixXd& m) { return m.triangularView<Eigen::Lower>(); }

#ifdef TALWEG_KERNELS

void Measure(int n) {
  using namespace talweg::riccati;  // NOLINT
  const Inputs in(n);
  const auto map = [](MatrixXd& m) {
    return Mat(m.data(), m.rows(), m.cols());
  };
  const auto view = [](const MatrixXd& m) {
    return Mat(m.data(), m.rows(), m.cols());
  };
  MatrixXd c = MatrixXd::Zero(n, n);
  MultiplyAdd(1.0, view(in.a), view(in.b), map(c));
  Check(c, in.a * in.b);
  Report("dgemm", n, bench::ShortestTime([&] {
           MultiplyAdd(1.0, view(in.a), view(in.b), map(c));
         }));
  c.setZero();
  SymmetricUpdate(1.0, view(in.a), map(c));
  Check(Lower(c), Lower(in.a * in.a.transpose()));
  Report("dsyrk", n, bench::ShortestTime([&] {
           SymmetricUpdate(1.0, view(in.a), map(c));
         }));
  const auto trsm = [&] {
    c = in.b;
    SolveLower(view(in.l), map(c));
  };
  trsm();
  Check(in.l * c, in.b);
  Report("dtrsm", n, bench::ShortestTime(trsm));
  const Eigen::VectorXd scale = in.spd.diagonal();
  double smallest;
  const auto potrf = [&] {
    c = in.spd;
    PanelCholesky(map(c), scale.data(), 1e-14, &smallest);
  };
  potrf();
  Check(Lower(c), in.l);
  Report("dpotrf", n, bench::ShortestTime(potrf));
  MatrixXd tall(2 * n, n);
  const auto panel = [&] {
    tall = in.tall;
    PanelCholesky(map(tall), scale.data(), 1e-14, &smallest);
  };
  panel();
  Check(Lower(tall.topRows(n)), in.l);
  Check(tall.bottomRows(n) * in.l.transpose(), in.b);
  Report("panel", n, bench::ShortestTime(panel));
}

#else

struct Packed {
  explicit Packed(const MatrixXd& m)
      : rows(static_cast<int>(m.rows())), cols(static_cast<int>(m.cols())) {
    blasfeo_allocate_dmat(rows, cols, &mat);
    Set(m);
  }
  Packed(const Packed&) = delete;
  Packed& operator=(const Packed&) = delete;
  ~Packed() { blasfeo_free_dmat(&mat); }
  void Set(const MatrixXd& m) {
    blasfeo_pack_dmat(rows, cols, const_cast<double*>(m.data()), rows, &mat, 0,
                      0);
  }
  MatrixXd Get() {
    MatrixXd m(rows, cols);
    blasfeo_unpack_dmat(rows, cols, &mat, 0, 0, m.data(), rows);
    return m;
  }
  int rows, cols;
  blasfeo_dmat mat;
};

void Measure(int n) {
  const Inputs in(n);
  Packed a(in.a), b(in.b), spd(in.spd), l(in.l), tall(in.tall);
  Packed c(MatrixXd::Zero(n, n));
  Packed out(MatrixXd::Zero(2 * n, n));
  const auto gemm = [&] {
    blasfeo_dgemm_nt(n, n, n, 1.0, &a.mat, 0, 0, &b.mat, 0, 0, 1.0, &c.mat, 0,
                     0, &c.mat, 0, 0);
  };
  gemm();
  Check(c.Get(), in.a * in.b.transpose());
  Report("dgemm", n, bench::ShortestTime(gemm));
  c.Set(MatrixXd::Zero(n, n));
  const auto syrk = [&] {
    blasfeo_dsyrk_ln(n, n, 1.0, &a.mat, 0, 0, &a.mat, 0, 0, 1.0, &c.mat, 0, 0,
                     &c.mat, 0, 0);
  };
  syrk();
  Check(Lower(c.Get()), Lower(in.a * in.a.transpose()));
  Report("dsyrk", n, bench::ShortestTime(syrk));
  // These read one matrix and write another, which replaces the copy. The first
  // factorization also stores the inverse diagonal that dtrsm reuses.
  blasfeo_dpotrf_l(n, &spd.mat, 0, 0, &l.mat, 0, 0);
  const auto trsm = [&] {
    blasfeo_dtrsm_llnn(n, n, 1.0, &l.mat, 0, 0, &b.mat, 0, 0, &c.mat, 0, 0);
  };
  trsm();
  Check(in.l * c.Get(), in.b);
  Report("dtrsm", n, bench::ShortestTime(trsm));
  const auto potrf = [&] { blasfeo_dpotrf_l(n, &spd.mat, 0, 0, &c.mat, 0, 0); };
  potrf();
  Check(Lower(c.Get()), in.l);
  Report("dpotrf", n, bench::ShortestTime(potrf));
  const auto panel = [&] {
    blasfeo_dpotrf_l_mn(2 * n, n, &tall.mat, 0, 0, &out.mat, 0, 0);
  };
  panel();
  Check(out.Get().bottomRows(n) * in.l.transpose(), in.b);
  Report("panel", n, bench::ShortestTime(panel));
}

#endif

}  // namespace

int main() {
  for (int n : {4, 8, 12, 24, 36, 60}) Measure(n);
  if (!(worst < 1e-10)) {
    std::fprintf(stderr, "wrong results: error %g\n", worst);
    return 1;
  }
  return 0;
}
