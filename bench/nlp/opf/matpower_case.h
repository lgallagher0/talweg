#pragma once

#include <string>
#include <vector>

namespace bench {

// The parts of a Matpower case file that optimal power flow needs, in the
// file's own units: MW, MVAr, degrees, and per unit for impedances.
struct MatpowerCase {
  struct Bus {
    int id;
    int type;  // 3 is the reference, 4 is isolated.
    double p_demand, q_demand;
    double g_shunt, b_shunt;  // MW and MVAr at a voltage of 1.
    double v_max, v_min;
  };
  struct Generator {
    int bus;
    bool is_on;
    double q_max, q_min, p_max, p_min;
    double c2, c1, c0;  // Dollars per hour, for power in MW.
  };
  struct Branch {
    int from, to;
    double r, x, b;
    double rate;   // MVA. Positive.
    double ratio;  // 0 for a line, which means 1.
    double shift;  // Degrees.
    bool is_on;
    double angle_min, angle_max;  // Degrees.
  };

  double base_mva = 0.0;
  std::vector<Bus> buses;
  std::vector<Generator> generators;
  std::vector<Branch> branches;
};

// Reads the text of a case file as data: numeric matrices `mpc.<name> = [...];`
// and the scalar `mpc.baseMVA`. Anything else is skipped. Returns false and
// sets `error` on a file it cannot represent, such as one with other than
// quadratic costs, or without a thermal limit.
bool ParseMatpowerCase(const std::string& text, MatpowerCase* result,
                       std::string* error);

}  // namespace bench
