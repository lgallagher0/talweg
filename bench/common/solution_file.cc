#include "bench/common/solution_file.h"

#include <sys/resource.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>

namespace bench {
namespace {

void WriteVector(std::FILE* file, const char* key,
                 const std::vector<double>& values) {
  std::fprintf(file, "%s %zu", key, values.size());
  for (double v : values) std::fprintf(file, " %.17g", v);
  std::fprintf(file, "\n");
}

// Uses strtod because stream extraction rejects "nan" and "inf".
bool ParseVector(const std::string& text, std::vector<double>* values) {
  std::istringstream stream(text);
  size_t size = 0;
  if (!(stream >> size)) return false;
  values->clear();
  std::string token;
  while (stream >> token) {
    values->push_back(std::strtod(token.c_str(), nullptr));
  }
  return values->size() == size;
}

}  // namespace

bool WriteSolutionFile(const std::string& path, const SolutionFile& s) {
  std::FILE* file = std::fopen(path.c_str(), "w");
  if (file == nullptr) return false;
  std::fprintf(file, "claimed_status %s\n", s.claimed_status.c_str());
  std::fprintf(file, "message %s\n", s.message.c_str());
  std::fprintf(file, "iterations %d\n", s.iterations);
  std::fprintf(file, "objective_evaluations %d\n", s.objective_evaluations);
  std::fprintf(file, "gradient_evaluations %d\n", s.gradient_evaluations);
  std::fprintf(file, "constraint_evaluations %d\n", s.constraint_evaluations);
  std::fprintf(file, "jacobian_evaluations %d\n", s.jacobian_evaluations);
  std::fprintf(file, "hessian_evaluations %d\n", s.hessian_evaluations);
  std::fprintf(file, "solve_seconds %.9g\n", s.solve_seconds);
  std::fprintf(file, "evaluation_seconds %.9g\n", s.evaluation_seconds);
  rusage usage = {};
  getrusage(RUSAGE_SELF, &usage);
  std::fprintf(file, "peak_rss %ld\n", static_cast<long>(usage.ru_maxrss));
  for (const auto& [name, value] : s.details) {
    std::fprintf(file, "detail_%s %.9g\n", name.c_str(), value);
  }
  WriteVector(file, "x", s.x);
  WriteVector(file, "lambda", s.lambda);
  WriteVector(file, "z", s.z);
  return std::fclose(file) == 0;
}

bool ReadSolutionFile(const std::string& path, SolutionFile* s) {
  std::ifstream file(path);
  if (!file) return false;
  std::map<std::string, std::string> fields;
  std::string line;
  while (std::getline(file, line)) {
    const size_t space = line.find(' ');
    if (space == std::string::npos) continue;
    fields[line.substr(0, space)] = line.substr(space + 1);
  }
  const auto integer = [&](const char* key) {
    return std::atoi(fields[key].c_str());
  };
  s->claimed_status = fields["claimed_status"];
  s->message = fields["message"];
  s->iterations = integer("iterations");
  s->objective_evaluations = integer("objective_evaluations");
  s->gradient_evaluations = integer("gradient_evaluations");
  s->constraint_evaluations = integer("constraint_evaluations");
  s->jacobian_evaluations = integer("jacobian_evaluations");
  s->hessian_evaluations = integer("hessian_evaluations");
  s->solve_seconds = std::strtod(fields["solve_seconds"].c_str(), nullptr);
  s->evaluation_seconds =
      std::strtod(fields["evaluation_seconds"].c_str(), nullptr);
  return ParseVector(fields["x"], &s->x) &&
         ParseVector(fields["lambda"], &s->lambda) &&
         ParseVector(fields["z"], &s->z);
}

}  // namespace bench
