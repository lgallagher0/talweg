#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>
#include <vector>

#include "talweg/problem/nlp.h"

namespace bench {

// One regression problem of nist.txt.
struct NistProblem {
  std::string name;
  Eigen::VectorXd starts[2];
  Eigen::VectorXd certified;
  double certified_sum_of_squares = 0.0;
  Eigen::VectorXd y;
  Eigen::MatrixXd x;  // One row per observation.
};

// Throws std::runtime_error if the file is missing or malformed.
std::vector<NistProblem> LoadNistProblems(const std::string& path);

// minimize 1/2 * |model(b, x) - y|^2 over b, with exact derivatives.
std::unique_ptr<talweg::Nlp> MakeNistNlp(const NistProblem& problem);

// Of the digits of the certified parameters, how many the worst entry has
// right. At most 11, the number of digits that NIST prints.
double CorrectDigits(const NistProblem& problem, const Eigen::VectorXd& b);

}  // namespace bench
