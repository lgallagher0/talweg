#include "bench/nlp/opf/matpower_case.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>
#include <utility>

namespace bench {
namespace {

using Row = std::vector<double>;
using Table = std::vector<Row>;

// Appends the rows on one line of a matrix. Returns false if something is not a
// number. Sets `closed` at the bracket that ends the matrix.
bool ParseRows(const char* p, const char* end, Row* row, Table* table,
               bool* closed) {
  const auto finish = [&] {
    if (!row->empty()) table->push_back(std::exchange(*row, {}));
  };
  while (p < end) {
    if (std::strchr(" \t\r,", *p) != nullptr) {
      ++p;
    } else if (*p == ';') {
      finish();
      ++p;
    } else if (*p == ']') {
      finish();
      *closed = true;
      return true;
    } else {
      // Stops at the line's end at the latest: a newline follows it.
      char* after = nullptr;
      row->push_back(std::strtod(p, &after));
      if (after == p || after > end) return false;
      p = after;
    }
  }
  finish();  // A line's end also ends a row.
  return true;
}

}  // namespace

bool ParseMatpowerCase(const std::string& text, MatpowerCase* result,
                       std::string* error) {
  std::map<std::string, Table> tables;
  *result = MatpowerCase();
  Table* table = nullptr;  // The matrix being read, if any.
  Row row;
  for (size_t start = 0; start < text.size();) {
    size_t newline = text.find('\n', start);
    if (newline == std::string::npos) newline = text.size();
    std::string_view line(text.data() + start, newline - start);
    start = newline + 1;
    line = line.substr(0, line.find('%'));
    if (table == nullptr) {
      if (line.substr(0, 4) != "mpc.") continue;
      const size_t equals = line.find('=');
      if (equals == std::string_view::npos) continue;
      std::string name(line.substr(4, equals - 4));
      name.erase(name.find_last_not_of(" \t") + 1);
      const size_t bracket = line.find('[', equals);
      if (name == "baseMVA") {
        result->base_mva = std::strtod(line.data() + equals + 1, nullptr);
      }
      if (bracket == std::string_view::npos) continue;
      table = &tables[name];
      line = line.substr(bracket + 1);
    }
    bool closed = false;
    if (!ParseRows(line.data(), line.data() + line.size(), &row, table,
                   &closed)) {
      *error = "not a number: " + std::string(line);
      return false;
    }
    if (closed) table = nullptr;
  }

  const std::pair<const char*, size_t> needed[] = {
      {"bus", 13}, {"gen", 10}, {"gencost", 7}, {"branch", 13}};
  for (const auto& [name, columns] : needed) {
    if (tables[name].empty()) {
      *error = std::string("no matrix mpc.") + name;
      return false;
    }
    for (const Row& r : tables[name]) {
      if (r.size() < columns) {
        *error = std::string("a short row in mpc.") + name;
        return false;
      }
    }
  }
  if (!(result->base_mva > 0.0)) {
    *error = "no mpc.baseMVA";
    return false;
  }
  for (const Row& r : tables["bus"]) {
    result->buses.push_back({.id = static_cast<int>(r[0]),
                             .type = static_cast<int>(r[1]),
                             .p_demand = r[2],
                             .q_demand = r[3],
                             .g_shunt = r[4],
                             .b_shunt = r[5],
                             .v_max = r[11],
                             .v_min = r[12]});
  }
  const Table& costs = tables["gencost"];
  if (costs.size() != tables["gen"].size()) {
    *error = "mpc.gencost and mpc.gen have different sizes";
    return false;
  }
  for (size_t k = 0; k < costs.size(); ++k) {
    const Row& r = tables["gen"][k];
    const Row& cost = costs[k];
    if (cost[0] != 2.0 || cost[3] != 3.0) {
      *error = "a cost that is not a quadratic polynomial";
      return false;
    }
    result->generators.push_back({.bus = static_cast<int>(r[0]),
                                  .is_on = r[7] > 0.0,
                                  .q_max = r[3],
                                  .q_min = r[4],
                                  .p_max = r[8],
                                  .p_min = r[9],
                                  .c2 = cost[4],
                                  .c1 = cost[5],
                                  .c0 = cost[6]});
  }
  for (const Row& r : tables["branch"]) {
    if (r[2] == 0.0 && r[3] == 0.0) {
      *error = "a branch without impedance";
      return false;
    }
    // Matpower reads these as "no limit". PGLib-OPF has none.
    if (r[5] <= 0.0 || (r[11] == 0.0 && r[12] == 0.0)) {
      *error = "a branch without a thermal limit or angle limits";
      return false;
    }
    result->branches.push_back({.from = static_cast<int>(r[0]),
                                .to = static_cast<int>(r[1]),
                                .r = r[2],
                                .x = r[3],
                                .b = r[4],
                                .rate = r[5],
                                .ratio = r[8],
                                .shift = r[9],
                                .is_on = r[10] > 0.0,
                                .angle_min = r[11],
                                .angle_max = r[12]});
  }
  return true;
}

}  // namespace bench
