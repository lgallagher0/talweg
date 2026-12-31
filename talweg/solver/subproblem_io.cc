// The text format of saved subproblems: a header line, then sections that each
// start with a keyword. Numbers are separated by white space.
//
//   talweg-subproblem 1 kkt
//   hessian none | dense R C S | sparse R C S N | ocp ...    then the values
//   ...

#include "talweg/solver/subproblem_io.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "talweg/solver/observer.h"

namespace talweg {
namespace {

constexpr char kMagic[] = "talweg-subproblem";
constexpr Index kVersion = 2;

class Writer {
 public:
  void Word(std::string_view word) { absl::StrAppend(&out_, word, " "); }
  void Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.17g ", value);
    out_ += text;
  }
  void Count(Index value) { absl::StrAppend(&out_, value, " "); }
  void EndLine() { out_.back() = '\n'; }

  void Vector(std::string_view name, const Eigen::VectorXd& v) {
    Word(name);
    Count(v.size());
    for (const double value : v) Number(value);
    EndLine();
  }

  template <typename T>
  void Integers(std::string_view name, const std::vector<T>& v) {
    Word(name);
    Count(static_cast<Index>(v.size()));
    for (const T value : v) Count(static_cast<Index>(value));
    EndLine();
  }

  void Matrix(std::string_view name, const StoredMatrix* m) {
    Word(name);
    if (m == nullptr) {
      Word("none");
      EndLine();
      return;
    }
    if (m->is_ocp()) {
      const OcpOffsets& ocp = m->ocp();
      Word("ocp");
      Count(m->symmetric());
      Count(ocp.num_initial_rows);
      Count(ocp.num_parameters);
      Count(static_cast<Index>(ocp.stages.size()));
      for (const StageOffsets& s : ocp.stages) {
        Count(s.nx);
        Count(s.nu);
        Count(s.num_constraints);
        Count(s.num_residuals);
      }
    } else {
      Word(m->is_dense() ? "dense" : "sparse");
      Count(m->symmetric());
      Count(m->rows());
      Count(m->cols());
      if (!m->is_dense()) {
        const SparseIndex& index = m->index();
        std::vector<std::pair<Index, Index>> entries(m->values().size());
        for (Index j = 0; j < index.cols; ++j) {
          for (Index p = index.col_start[j]; p < index.col_start[j + 1]; ++p) {
            entries[index.position[p]] = {index.row[p], j};
          }
        }
        Count(static_cast<Index>(entries.size()));
        for (const auto& [row, col] : entries) {
          Count(row);
          Count(col);
        }
      }
    }
    EndLine();
    Vector("values", m->values());
  }

  const std::string& text() const { return out_; }

 private:
  std::string out_;
};

// Reads tokens. After the first mistake everything returns zero.
class Reader {
 public:
  explicit Reader(std::istream& in) : in_(in) {}

  bool ok() const { return ok_; }
  void Fail() { ok_ = false; }

  std::string Word() {
    std::string word;
    if (!(in_ >> word)) ok_ = false;
    return word;
  }
  void Expect(std::string_view word) {
    if (Word() != word) ok_ = false;
  }
  double Number() {
    // Streams do not read "inf".
    const std::string word = Word();
    char* end = nullptr;
    const double value = std::strtod(word.c_str(), &end);
    if (word.empty() || *end != '\0') ok_ = false;
    return value;
  }
  Index Count() {
    const double value = Number();
    // The limit keeps a damaged file from asking for all memory.
    if (!(value >= 0.0 && value < 1e9)) {
      ok_ = false;
      return 0;
    }
    return static_cast<Index>(value);
  }

  Eigen::VectorXd Vector(std::string_view name) {
    Expect(name);
    const Index size = Count();
    std::vector<double> values;
    for (Index i = 0; ok_ && i < size; ++i) values.push_back(Number());
    return Eigen::Map<Eigen::VectorXd>(values.data(), values.size());
  }

  template <typename T>
  std::vector<T> Integers(std::string_view name) {
    std::vector<T> result;
    for (const double value : Vector(name)) {
      result.push_back(static_cast<T>(static_cast<int>(value)));
    }
    return result;
  }

  // Returns false for "none".
  bool Matrix(std::string_view name, StoredMatrix* matrix) {
    Expect(name);
    const std::string layout = Word();
    if (layout == "none") return false;
    const bool symmetric = Count() != 0;
    if (layout == "ocp") {
      OcpLayout ocp;
      ocp.num_initial_rows = Count();
      ocp.num_parameters = Count();
      const Index num_stages = Count();
      for (Index k = 0; ok_ && k < num_stages; ++k) {
        StageSize& s = ocp.stages.emplace_back();
        s.num_states = Count();
        s.num_controls = Count();
        s.num_constraints = Count();
        s.num_residuals = Count();
      }
      if (!ok_ || num_stages == 0) return Stop();
      auto offsets = std::make_shared<OcpOffsets>(ocp);
      *matrix = symmetric ? StoredMatrix::OcpHessian(std::move(offsets))
                          : StoredMatrix::OcpJacobian(std::move(offsets));
    } else if (layout == "dense" || layout == "sparse") {
      const Index rows = Count();
      const Index cols = Count();
      if (layout == "dense") {
        if (!ok_ || rows * cols > 1e9) return Stop();
        *matrix = StoredMatrix::Dense(rows, cols, symmetric);
      } else {
        SparsityPattern pattern;
        const Index size = Count();
        for (Index i = 0; ok_ && i < size; ++i) {
          const Index row = Count();
          const Index col = Count();
          if (row >= rows || col >= cols) return Stop();
          pattern.nonzeros.emplace_back(row, col);
        }
        if (!ok_) return Stop();
        *matrix = StoredMatrix::Sparse(rows, cols, pattern, symmetric);
      }
    } else {
      return Stop();
    }
    const Eigen::VectorXd values = Vector("values");
    if (values.size() != matrix->values().size()) return Stop();
    matrix->values() = values;
    return true;
  }

 private:
  bool Stop() {
    ok_ = false;
    return false;
  }

  std::istream& in_;
  bool ok_ = true;
};

void ReadKkt(Reader& in, SavedSubproblem* out) {
  KktSystem& kkt = out->kkt.emplace();
  if (in.Matrix("hessian", &out->hessian)) kkt.hessian = &out->hessian;
  if (!in.Matrix("jacobian", &out->jacobian)) in.Fail();
  kkt.jacobian = &out->jacobian;
  const Index n = kkt.num_steps();
  const Index m = kkt.num_rows();
  out->low_rank.sigma = in.Vector("sigma");
  const Eigen::VectorXd u = in.Vector("u");
  const Index rank = out->low_rank.sigma.size();
  if (u.size() != n * rank) {
    in.Fail();
    return;
  }
  out->low_rank.u = u.reshaped(n, rank);
  if (rank > 0) kkt.low_rank = &out->low_rank;
  kkt.diagonal = in.Vector("diagonal");
  kkt.pinned = in.Integers<unsigned char>("pinned");
  kkt.kinds = in.Integers<RowKind>("kinds");
  kkt.d = in.Vector("d");
  in.Expect("dual_regularization");
  kkt.dual_regularization = in.Number();
  out->rhs = in.Vector("rhs");
  if (kkt.diagonal.size() != n || kkt.d.size() != m ||
      static_cast<Index>(kkt.kinds.size()) != m ||
      (!kkt.pinned.empty() && static_cast<Index>(kkt.pinned.size()) != n) ||
      out->rhs.size() != n + m) {
    in.Fail();
  }
}

void ReadQp(Reader& in, SavedSubproblem* out) {
  QpProblem& qp = out->qp.emplace();
  if (in.Matrix("hessian", &out->hessian)) qp.hessian = &out->hessian;
  if (!in.Matrix("a", &out->jacobian)) in.Fail();
  qp.a = &out->jacobian;
  const Index n = qp.a->cols();
  const Index m = qp.a->rows();
  const auto read = [&in](const char* name, Index size, Eigen::VectorXd* v) {
    *v = in.Vector(name);
    if (v->size() != size) in.Fail();
  };
  read("diagonal", n, &qp.diagonal);
  read("gradient", n, &qp.gradient);
  read("row_lower", m, &qp.row_lower);
  read("row_upper", m, &qp.row_upper);
  qp.row_weight = in.Vector("row_weight");  // Empty if every row is hard.
  if (qp.row_weight.size() != 0 && qp.row_weight.size() != m) in.Fail();
  read("lower", n, &qp.lower);
  read("upper", n, &qp.upper);
}

}  // namespace

absl::Status SubproblemView::Write(const std::string& path) const {
  Writer out;
  out.Word(kMagic);
  out.Count(kVersion);
  if (kkt != nullptr) {
    out.Word("kkt");
    out.EndLine();
    out.Matrix("hessian", kkt->hessian);
    out.Matrix("jacobian", kkt->jacobian);
    const LowRankUpdate none{.u = Eigen::MatrixXd(kkt->num_steps(), 0),
                             .sigma = Eigen::VectorXd(0)};
    const LowRankUpdate& low_rank =
        kkt->low_rank != nullptr ? *kkt->low_rank : none;
    out.Vector("sigma", low_rank.sigma);
    out.Vector("u", low_rank.u.reshaped());
    out.Vector("diagonal", kkt->diagonal);
    out.Integers("pinned", kkt->pinned);
    out.Integers("kinds", kkt->kinds);
    out.Vector("d", kkt->d);
    out.Word("dual_regularization");
    out.Number(kkt->dual_regularization);
    out.EndLine();
    out.Vector("rhs", *rhs);
  } else if (qp != nullptr) {
    out.Word("qp");
    out.EndLine();
    out.Matrix("hessian", qp->hessian);
    out.Matrix("a", qp->a);
    out.Vector("diagonal", qp->diagonal);
    out.Vector("gradient", qp->gradient);
    out.Vector("row_lower", qp->row_lower);
    out.Vector("row_upper", qp->row_upper);
    out.Vector("row_weight", qp->row_weight);
    out.Vector("lower", qp->lower);
    out.Vector("upper", qp->upper);
  } else {
    return absl::FailedPreconditionError("The view is empty");
  }
  std::ofstream file(path);
  file << out.text();
  file.close();
  if (!file) return absl::UnavailableError(absl::StrCat("Cannot write ", path));
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<SavedSubproblem>> ReadSubproblem(
    const std::string& path) {
  std::ifstream file(path);
  if (!file) return absl::NotFoundError(absl::StrCat("Cannot read ", path));
  Reader in(file);
  auto result = std::make_unique<SavedSubproblem>();
  in.Expect(kMagic);
  if (in.Count() != kVersion) in.Fail();
  const std::string kind = in.Word();
  if (in.ok() && kind == "kkt") {
    ReadKkt(in, result.get());
  } else if (in.ok() && kind == "qp") {
    ReadQp(in, result.get());
  } else {
    in.Fail();
  }
  if (!in.ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat(path, " is not a saved subproblem, or is damaged"));
  }
  return result;
}

}  // namespace talweg
