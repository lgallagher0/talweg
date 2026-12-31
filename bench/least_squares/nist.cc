#include "bench/least_squares/nist.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "talweg/problem/autodiff.h"
#include "talweg/problem/loss.h"
#include "talweg/problem/nlp_builder.h"

namespace bench {
namespace {

using talweg::Index;

// Adds the residuals of model(b, x), where x is a row of predictors.
template <typename Model>
void Add(const NistProblem& problem, Model model, talweg::BlockId b,
         talweg::NlpBuilder* builder) {
  auto residuals = [y = problem.y, x = problem.x, model](auto&& b, auto&& out) {
    for (Index i = 0; i < y.size(); ++i) out[i] = model(b, x.row(i)) - y[i];
  };
  builder->AddResidual("fit", talweg::Autodiff(problem.y.size(), residuals),
                       talweg::LeastSquares{}, {b});
}

// Rational functions: the first `above` coefficients in the numerator, the rest
// below 1 + ...
template <int kAbove>
constexpr auto kRational = [](auto&& b, auto&& x) {
  using T = std::decay_t<decltype(b[0])>;
  T above = b[kAbove - 1];
  for (int i = kAbove - 2; i >= 0; --i) above = above * x[0] + b[i];
  T below = b[b.size() - 1];
  for (Index i = b.size() - 2; i >= kAbove; --i) below = below * x[0] + b[i];
  return T(above / (below * x[0] + 1.0));
};

constexpr auto kGrowth = [](auto&& b, auto&& x) {
  using std::exp;
  return b[0] * (1.0 - exp(-b[1] * x[0]));
};
constexpr auto kChwirut = [](auto&& b, auto&& x) {
  using std::exp;
  return exp(-b[0] * x[0]) / (b[1] + b[2] * x[0]);
};
constexpr auto kLanczos = [](auto&& b, auto&& x) {
  using std::exp;
  return b[0] * exp(-b[1] * x[0]) + b[2] * exp(-b[3] * x[0]) +
         b[4] * exp(-b[5] * x[0]);
};
constexpr auto kGauss = [](auto&& b, auto&& x) {
  using std::exp;
  using T = std::decay_t<decltype(b[0])>;
  const T u = (x[0] - b[3]) / b[4];
  const T v = (x[0] - b[6]) / b[7];
  return b[0] * exp(-b[1] * x[0]) + b[2] * exp(-u * u) + b[5] * exp(-v * v);
};

using Adder = std::function<void(const NistProblem&, talweg::BlockId,
                                 talweg::NlpBuilder*)>;

template <typename Model>
Adder Use(Model model) {
  return
      [model](const NistProblem& problem, talweg::BlockId b,
              talweg::NlpBuilder* builder) { Add(problem, model, b, builder); };
}

const std::map<std::string, Adder>& Models() {
  static const auto* const models = new std::map<std::string, Adder>{
      {"Misra1a", Use(kGrowth)},
      {"BoxBOD", Use(kGrowth)},
      {"Misra1b", Use([](auto&& b, auto&& x) {
         using T = std::decay_t<decltype(b[0])>;
         const T u = 1.0 + b[1] * x[0] / 2.0;
         return b[0] * (1.0 - 1.0 / (u * u));
       })},
      {"Misra1c", Use([](auto&& b, auto&& x) {
         using std::sqrt;
         return b[0] * (1.0 - 1.0 / sqrt(1.0 + 2.0 * b[1] * x[0]));
       })},
      {"Misra1d", Use([](auto&& b, auto&& x) {
         return b[0] * b[1] * x[0] / (1.0 + b[1] * x[0]);
       })},
      {"Chwirut1", Use(kChwirut)},
      {"Chwirut2", Use(kChwirut)},
      {"Lanczos1", Use(kLanczos)},
      {"Lanczos2", Use(kLanczos)},
      {"Lanczos3", Use(kLanczos)},
      {"Gauss1", Use(kGauss)},
      {"Gauss2", Use(kGauss)},
      {"Gauss3", Use(kGauss)},
      {"DanWood", Use([](auto&& b, auto&& x) {
         using std::exp;
         return b[0] * exp(b[1] * std::log(x[0]));
       })},
      {"Kirby2", Use(kRational<3>)},
      {"Hahn1", Use(kRational<4>)},
      {"Thurber", Use(kRational<4>)},
      // The response is log(y): see MakeNistNlp.
      {"Nelson", Use([](auto&& b, auto&& x) {
         using std::exp;
         return b[0] - b[1] * x[0] * exp(-b[2] * x[1]);
       })},
      {"MGH17", Use([](auto&& b, auto&& x) {
         using std::exp;
         return b[0] + b[1] * exp(-b[3] * x[0]) + b[2] * exp(-b[4] * x[0]);
       })},
      {"Roszman1", Use([](auto&& b, auto&& x) {
         using std::atan;
         return b[0] - b[1] * x[0] -
                atan(b[2] / (x[0] - b[3])) / std::numbers::pi;
       })},
      {"ENSO", Use([](auto&& b, auto&& x) {
         using std::cos;
         using std::sin;
         using T = std::decay_t<decltype(b[0])>;
         const double turn = 2.0 * std::numbers::pi * x[0];
         const T u = turn / b[3];
         const T v = turn / b[6];
         return b[0] + b[1] * std::cos(turn / 12.0) +
                b[2] * std::sin(turn / 12.0) + b[4] * cos(u) + b[5] * sin(u) +
                b[7] * cos(v) + b[8] * sin(v);
       })},
      {"MGH09", Use([](auto&& b, auto&& x) {
         return b[0] * (x[0] * x[0] + x[0] * b[1]) /
                (x[0] * x[0] + x[0] * b[2] + b[3]);
       })},
      {"MGH10", Use([](auto&& b, auto&& x) {
         using std::exp;
         return b[0] * exp(b[1] / (x[0] + b[2]));
       })},
      {"Rat42", Use([](auto&& b, auto&& x) {
         using std::exp;
         return b[0] / (1.0 + exp(b[1] - b[2] * x[0]));
       })},
      {"Rat43", Use([](auto&& b, auto&& x) {
         using std::exp;
         using std::log;
         return b[0] * exp(-log(1.0 + exp(b[1] - b[2] * x[0])) / b[3]);
       })},
      {"Eckerle4", Use([](auto&& b, auto&& x) {
         using std::exp;
         using T = std::decay_t<decltype(b[0])>;
         const T u = (x[0] - b[2]) / b[1];
         return b[0] / b[1] * exp(-0.5 * u * u);
       })},
      {"Bennett5", Use([](auto&& b, auto&& x) {
         using std::exp;
         using std::log;
         return b[0] * exp(-log(b[1] + x[0]) / b[2]);
       })},
  };
  return *models;
}

[[noreturn]] void Malformed(const std::string& path, const std::string& near) {
  throw std::runtime_error(path + ": malformed near '" + near + "'");
}

}  // namespace

std::vector<NistProblem> LoadNistProblems(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open " + path);
  std::vector<NistProblem> problems;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream header(line);
    std::string word;
    NistProblem p;
    Index parameters = 0;
    Index observations = 0;
    Index predictors = 0;
    header >> word >> p.name >> parameters >> observations >> predictors;
    if (!header || word != "problem") Malformed(path, line);
    const auto read = [&](const char* label, Index size) {
      Eigen::VectorXd values(size);
      file >> word;
      for (double& value : values) file >> value;
      if (!file || word != label) Malformed(path, p.name + " " + label);
      return values;
    };
    p.starts[0] = read("start1", parameters);
    p.starts[1] = read("start2", parameters);
    p.certified = read("certified", parameters);
    p.certified_sum_of_squares = read("sum_of_squares", 1)[0];
    p.y.resize(observations);
    p.x.resize(observations, predictors);
    for (Index i = 0; i < observations; ++i) {
      file >> p.y[i];
      for (Index j = 0; j < predictors; ++j) file >> p.x(i, j);
    }
    if (!file) Malformed(path, p.name);
    std::getline(file, line);
    problems.push_back(std::move(p));
  }
  return problems;
}

std::unique_ptr<talweg::Nlp> MakeNistNlp(const NistProblem& problem) {
  const auto model = Models().find(problem.name);
  if (model == Models().end()) {
    throw std::runtime_error("no model for " + problem.name);
  }
  talweg::NlpBuilder builder;
  const talweg::BlockId b = builder.AddVariables(problem.certified.size());
  NistProblem fitted = problem;
  if (problem.name == "Nelson") fitted.y = problem.y.array().log();
  model->second(fitted, b, &builder);
  return builder.Build();
}

double CorrectDigits(const NistProblem& problem, const Eigen::VectorXd& b) {
  const double error =
      ((b - problem.certified).array() / problem.certified.array())
          .abs()
          .maxCoeff();
  if (!(error < 1.0)) return 0.0;
  return std::min(11.0, -std::log10(std::max(error, 1e-300)));
}

}  // namespace bench
