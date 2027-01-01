// Sparse LDL with MUMPS.
//
// Threads. MUMPS keeps the state of the running call in global variables. Two
// threads inside it at once, even with different instances, soon abort the
// process ("id_intr_ENCODING already allocated"). A mutex around every call
// makes solvers safe on any number of threads, but their calls take turns.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <vector>

#include "Eigen/Eigenvalues"
#include "absl/base/const_init.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "mumps/dmumps_c.h"
#include "slop/core/lapack.h"
#include "slop/linalg/solvers.h"
#include "slop/linalg/sparse_kkt.h"
#include "slop/linalg/tiny_pivots.h"

namespace slop {
namespace {

using Clock = std::chrono::steady_clock;

ABSL_CONST_INIT absl::Mutex mumps_mutex(absl::kConstInit);

// Error codes of INFOG(1).
constexpr int kSingularMatrix = -10;
constexpr int kTooLittleMemory[] = {-8, -9, -14, -15, -17, -20};

class MumpsLdl final : public KktSolver {
 public:
  ~MumpsLdl() override {
    if (started_) Call(-2);
  }

  absl::Status Analyze(const KktSystem& system) override {
    if (absl::Status status = kkt_.Analyze(system); !status.ok()) return status;
    fallback_ = nullptr;
    const SymmetricPattern& pattern = kkt_.pattern();
    const int size = pattern.size();
    scale_.setOnes(size);
    row_max_.setZero(size);
    probe_.setZero(size);
    product_.setZero(size);
    product_size_.setZero(size);
    if (size == 0) return absl::OkStatus();

    rows_.resize(pattern.num_entries());
    cols_.resize(pattern.num_entries());
    for (int j = 0; j < size; ++j) {
      for (int p = pattern.col_start[j]; p < pattern.col_start[j + 1]; ++p) {
        rows_[p] = pattern.row[p] + 1;
        cols_[p] = j + 1;
      }
    }

    if (!started_) {
      lapack::UseOneThread();
      id_.par = 1;
      id_.sym = 2;                 // General symmetric.
      id_.comm_fortran = -987654;  // The sequential stub's MPI_COMM_WORLD.
      Call(-1);
      if (id_.infog[0] < 0) return Error("start");
      started_ = true;
    }
    for (int i = 1; i <= 4; ++i) Control(i) = 0;  // Prints nothing.
    Control(6) = 7;  // Matches large entries, to pair up pivots early.
    // Approximate minimum degree, with dense rows last. Without that (0), power
    // grids need fewer flops, but one dense row makes the ordering quadratic.
    Control(7) = 6;
    Control(8) = 0;    // The matrix is already scaled.
    Control(12) = 0;   // Orders such pairs together, if that seems useful.
    Control(13) = 1;   // Counts the negative pivots of the last front too.
    Control(14) = 30;  // Percent of extra memory for delayed pivots.
    Control(24) = 1;   // Detects null pivots.
    id_.cntl[0] = kPivotThreshold;
    // Catches only pivots that are exactly zero. CheckTinyPivots does the rest.
    id_.cntl[2] = -1e-30;
    id_.cntl[4] = 0.0;  // Leaves out the directions of null pivots.
    id_.n = size;
    id_.nnz = pattern.num_entries();
    id_.irn = rows_.data();
    id_.jcn = cols_.data();
    analyzed_ = false;
    return absl::OkStatus();
  }

 protected:
  FactorResult DoFactor(const KktSystem& system) override {
    use_fallback_ = false;
    FactorResult result;
    if (!kkt_.Build(system)) return {FactorStatus::kFailed, std::nullopt};
    const SymmetricPattern& pattern = kkt_.pattern();
    if (pattern.size() == 0) return {FactorStatus::kOk, Inertia{}};
    Eigen::VectorXd& values = kkt_.values();
    Equilibrate(
        [&](const VectorRef& scale, VectorRef result) {
          ScaledRowMax(pattern, values, scale, result);
        },
        scale_, row_max_);
    ApplyScale(pattern, scale_, &values);

    id_.a = values.data();
    if (!analyzed_) {
      // The matching needs values, so this waits for the first matrix.
      if (!values.allFinite()) return {FactorStatus::kFailed, std::nullopt};
      Call(1);
      if (id_.infog[0] < 0) return {FactorStatus::kFailed, std::nullopt};
      analyzed_ = true;
    }
    Clock::time_point began = Clock::now();
    Call(2);
    while (std::ranges::find(kTooLittleMemory, id_.infog[0]) !=
               std::end(kTooLittleMemory) &&
           Control(14) < 10000) {
      // The work grows with the size of the fronts to the power of 3, and the
      // memory with that of 2. On the power grid `opf_case78484_epigrids`, the
      // last attempts would take far longer than all others together.
      const Clock::time_point now = Clock::now();
      if (system.deadline != Clock::time_point::max() &&
          std::pow(3.0, 1.5) * (now - began) >= system.deadline - now) {
        return {FactorStatus::kFailed, std::nullopt};
      }
      began = now;
      Control(14) *= 3;
      Call(2);
    }
    if (id_.infog[0] == kSingularMatrix) {
      return {FactorStatus::kSingular, std::nullopt};
    }
    if (id_.infog[0] < 0) return {FactorStatus::kFailed, std::nullopt};
    Inertia inertia;
    inertia.negative = id_.infog[11];
    inertia.zero = id_.infog[27];
    inertia.positive = pattern.size() - inertia.negative - inertia.zero;
    const bool is_certain = CheckTinyPivots(&inertia);
    const FactorStatus status =
        is_certain
            ? ClassifyInertia(inertia, system.num_steps(), system.num_rows())
            : FactorStatus::kSingular;
    // Small pivots may have made it look singular.
    if (status == FactorStatus::kSingular && UseFallback(system, &result)) {
      return result;
    }
    // An unchecked count is not worth reporting.
    if (!is_certain) return {status, std::nullopt};
    return {status, inertia};
  }

  bool ImproveFactors(const KktSystem& system) override {
    FactorResult result;
    return !use_fallback_ && UseFallback(system, &result);
  }

  void SolveFactored(Eigen::Ref<Eigen::MatrixXd> rhs) override {
    if (rhs.size() == 0) return;
    if (use_fallback_) {
      work_.resize(rhs.rows(), rhs.cols());
      fallback_->Solve(rhs, work_);
      rhs = work_;
      return;
    }
    work_ = scale_.asDiagonal() * rhs;
    if (tiny_.count() == 0) {
      SolveScaled(work_.data(), work_.cols());
    } else {
      const Eigen::MatrixXd scaled_rhs = work_;
      for (Index c = 0; c < work_.cols(); ++c) RemoveTiny(work_.col(c));
      SolveScaled(work_.data(), work_.cols());
      for (Index c = 0; c < work_.cols(); ++c) RemoveTiny(work_.col(c));
      tiny_.AddSolution(scaled_rhs, &work_);
    }
    rhs = scale_.asDiagonal() * work_;
  }

 private:
  // Relative pivot threshold. A pivot below it is delayed to a later front,
  // which costs fill and time: with 0.01, several times as much on the test
  // problem ROCKET. With 1e-6, even the inertia can be wrong, which nothing
  // would tell.
  static constexpr double kPivotThreshold = 1e-4;

  // Threshold pivoting lets entries grow, so pivots that should be tiny or zero
  // can be far above roundoff, and MUMPS then counts them with random signs.
  // Inverse iteration finds their directions, and multiplying by the matrix
  // tells what they are. Costs one solve if the matrix is regular.
  //
  // Returns false if there may be more such directions than it looked for.
  bool CheckTinyPivots(Inertia* inertia) {
    // Rows can nearly depend on each other without being singular, such as the
    // limits at both ends of a power line without losses. A network can have
    // dozens at once, and calling it singular costs accuracy. Each direction
    // costs a few solves, which adds up where many rows really are dependent.
    constexpr int kMaxTiny = 32;
    // Of K v relative to |K| |v|. For a singular K, eps times the growth of the
    // entries, which pivoting limits. It does not depend on the size: a chain
    // of 2000 rows can have an eigenvalue of 1e-12 that is certain.
    constexpr double kRoundoff = 1e-13;
    const int size = id_.n;
    tiny_.Clear();
    double x = 0.5;
    while (tiny_.count() < std::min(kMaxTiny, size)) {
      // Any vector that is unlikely to be orthogonal to these directions.
      for (double& value : probe_) {
        x = 3.99 * x * (1.0 - x);
        value = x < 0.5 ? x - 1.0 : x;
      }
      double growth = 0.0;
      for (int pass = 0; pass < 2; ++pass) {
        RemoveTiny(probe_);
        probe_.normalize();
        SolveScaled(probe_.data(), 1);
        growth = probe_.norm();
        if (!(growth > 1e8)) break;
      }
      if (!(growth > 1e8)) break;
      const auto normalize_and_measure = [&] {
        RemoveTiny(probe_);
        probe_.normalize();
        Multiply(kkt_.pattern(), kkt_.values(), probe_, product_,
                 product_size_);
        return product_.norm() / product_size_.norm();
      };
      double ratio = normalize_and_measure();
      // Inaccurate factors leave an error in v that another pass would repeat.
      // Solving for what is wrong with K v removes it. Eigenvectors stay.
      for (int i = 0; i < 2 && ratio > kRoundoff && ratio < 1e-8; ++i) {
        product_ -= probe_.dot(product_) * probe_;
        SolveScaled(product_.data(), 1);
        probe_ -= product_;
        ratio = normalize_and_measure();
      }
      if (!(ratio <= kRoundoff)) break;
      tiny_.Add(probe_);
    }
    if (tiny_.count() == 0) return true;

    // Take back how the roundoff was counted.
    work_ = tiny_.directions();
    SolveScaled(work_.data(), tiny_.count());
    const Eigen::MatrixXd roundoff = tiny_.directions().transpose() * work_;
    const Eigen::VectorXd counted =
        roundoff.selfadjointView<Eigen::Lower>().eigenvalues();
    for (double value : counted) {
      --(value > 0.0 ? inertia->positive : inertia->negative);
    }
    tiny_.Resolve(
        [&](const VectorRef& v, VectorRef product, VectorRef product_size) {
          Multiply(kkt_.pattern(), kkt_.values(), v, product, product_size);
        },
        inertia);
    return tiny_.count() < kMaxTiny;
  }

  // Tiny D in more rows than there are variables make the factors useless,
  // since the pattern does not allow folding just those rows that can be. That
  // is rare, so a slower solver takes over. Returns false if there is none.
  // PenaltyRowsTest.MoreActiveRowsThanVariables shows it.
  bool UseFallback(const KktSystem& system, FactorResult* result) {
    constexpr int kMaxDenseSize = 500;
    const bool dense = id_.n <= kMaxDenseSize;
    if (!dense && HasExactRow(system)) return false;
    if (fallback_ == nullptr) {
      fallback_ = dense ? MakeDenseLdl() : MakeSparseCholesky();
      if (!fallback_->Analyze(system).ok()) {
        fallback_ = nullptr;
        return false;
      }
    }
    *result = fallback_->Factor(system);
    // A failed Cholesky factorization proves nothing.
    use_fallback_ = dense || result->status == FactorStatus::kOk;
    return use_fallback_;
  }

  // Makes `v` orthogonal to the directions of tiny pivots.
  void RemoveTiny(VectorRef v) const {
    const auto directions = tiny_.directions();
    for (int c = 0; c < tiny_.count(); ++c) {
      v -= directions.col(c).dot(v) * directions.col(c);
    }
  }

  void SolveScaled(double* rhs, Index columns) {
    id_.rhs = rhs;
    id_.nrhs = static_cast<int>(columns);
    id_.lrhs = id_.n;
    Call(3);
  }

  void Call(int job) {
    absl::MutexLock lock(mumps_mutex);
    id_.job = job;
    dmumps_c(&id_);
  }
  MUMPS_INT& Control(int i) { return id_.icntl[i - 1]; }  // As in the manual.
  absl::Status Error(const char* what) const {
    return absl::InternalError(
        absl::StrFormat("MUMPS %s failed: INFOG(1) = %d, INFOG(2) = %d", what,
                        id_.infog[0], id_.infog[1]));
  }

  SparseKkt kkt_;
  DMUMPS_STRUC_C id_ = {};
  bool started_ = false;
  bool analyzed_ = false;
  std::vector<MUMPS_INT> rows_;
  std::vector<MUMPS_INT> cols_;
  Eigen::VectorXd scale_;
  Eigen::VectorXd row_max_;
  Eigen::VectorXd probe_;
  Eigen::VectorXd product_;
  Eigen::VectorXd product_size_;
  TinyPivots tiny_;
  bool use_fallback_ = false;
  std::unique_ptr<KktSolver> fallback_;
  Eigen::MatrixXd work_;
};

}  // namespace

std::unique_ptr<KktSolver> MakeMumps() { return std::make_unique<MumpsLdl>(); }

}  // namespace slop
