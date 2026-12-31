// Copies between arrays of values, compressed.

#pragma once

#include <vector>

#include "talweg/core/types.h"

namespace talweg {

// A value that goes from one array to another.
struct EntryCopy {
  Index from;
  Index to;
};

// Values that follow each other in one array and go to every `stride`-th
// place of another. Problems made of blocks need few of these, where a list
// of single entries would be larger than the matrix.
struct EntryRun {
  int from;
  int to;
  int size;
  int stride;
};

// Changes the order of `entries`. Runs are in order of `to`, and do not cross
// the places in `bounds`, which are sorted.
std::vector<EntryRun> FindRuns(std::vector<EntryCopy>* entries,
                               const std::vector<Index>& bounds = {});

// Adds one run. The result is not zero if a value is not finite.
inline double AddRun(const EntryRun& run, const double* from, double* to) {
  double sum = 0.0;
  from += run.from;
  to += run.to;
  for (int k = 0; k < run.size; ++k) {
    to[k * run.stride] += from[k];
    sum += 0.0 * from[k];
  }
  return sum;
}

}  // namespace talweg
