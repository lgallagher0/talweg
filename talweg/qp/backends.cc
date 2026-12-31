#include "talweg/qp/backends.h"

#include "absl/status/status.h"

namespace talweg {

absl::StatusOr<std::unique_ptr<QpBackend>> MakeQpBackend(
    QpBackendType backend) {
  switch (backend) {
    case QpBackendType::kDaqp:
      return MakeDaqp();
    case QpBackendType::kPiqp:
      return MakePiqp();
    case QpBackendType::kInterior:
      return absl::InvalidArgumentError("Interior needs a problem with stages");
    case QpBackendType::kAuto:
      break;
  }
  return absl::InvalidArgumentError("Auto must be resolved first");
}

absl::StatusOr<std::unique_ptr<QpBackend>> MakeLpBackend() {
  std::unique_ptr<QpBackend> backend = MakeHighs();
  if (backend == nullptr) {
    return absl::UnimplementedError(
        "Linear programs, which SLP and SLQP solve, need HiGHS, and talweg was "
        "built without it. Install HiGHS and build talweg again.");
  }
  return backend;
}

}  // namespace talweg
