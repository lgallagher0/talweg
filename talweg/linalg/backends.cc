#include "talweg/linalg/backends.h"

#include "absl/status/status.h"
#include "talweg/linalg/solvers.h"

namespace talweg {

absl::StatusOr<std::unique_ptr<KktSolver>> MakeLdl(LdlBackend backend) {
  switch (backend) {
    case LdlBackend::kDense:
      return MakeDenseLdl();
    case LdlBackend::kMumps:
      return MakeMumps();
    case LdlBackend::kAuto:
      break;
  }
  return absl::UnimplementedError("kAuto is no LDL backend; see ResolveAuto");
}

absl::StatusOr<std::unique_ptr<KktSolver>> MakeCholesky(CholeskyBackend backend,
                                                        ThreadPool* pool) {
  switch (backend) {
    case CholeskyBackend::kDense:
      return MakeDenseCholesky();
    case CholeskyBackend::kSparse:
      return MakeSparseCholesky();
    case CholeskyBackend::kSchur:
      return MakeSchur(pool);
    case CholeskyBackend::kAuto:
      break;
  }
  return absl::UnimplementedError(
      "kAuto is no Cholesky backend; see ResolveAuto");
}

}  // namespace talweg
