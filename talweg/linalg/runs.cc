#include "talweg/linalg/runs.h"

#include <algorithm>
#include <limits>

namespace talweg {

std::vector<EntryRun> FindRuns(std::vector<EntryCopy>* entries,
                               const std::vector<Index>& bounds) {
  std::ranges::sort(*entries, {}, &EntryCopy::from);
  std::vector<EntryRun> runs;
  Index end = 0;  // Of what the last run may reach.
  for (const EntryCopy& entry : *entries) {
    const int from = static_cast<int>(entry.from);
    const int to = static_cast<int>(entry.to);
    if (!runs.empty()) {
      EntryRun& last = runs.back();
      const int stride = last.size == 1 ? to - last.to : last.stride;
      if (to < end && from == last.from + last.size && stride > 0 &&
          stride < 16 && to == last.to + last.size * stride) {
        last.stride = stride;
        ++last.size;
        continue;
      }
    }
    runs.push_back({from, to, 1, 1});
    const auto bound = std::ranges::upper_bound(bounds, entry.to);
    end = bound == bounds.end() ? std::numeric_limits<Index>::max() : *bound;
  }
  std::ranges::stable_sort(runs, {}, &EntryRun::to);
  return runs;
}

}  // namespace talweg
