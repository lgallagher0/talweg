// Finds the blocks of variables that a Schur complement can eliminate one by
// one, such as the points of a bundle adjustment. Internal to linalg.

#pragma once

#include <vector>

#include "talweg/linalg/kkt.h"

namespace talweg {

// Everything follows from the sparsity patterns: neither the user nor the
// problem has to say what is a camera and what is a point.
//
// A block is a run of variables that are linked to the same others. A set of
// small blocks is eliminated in which no two are linked, neither by the Hessian
// nor by a row. A row that links two candidates, such as a known distance
// between two points, therefore keeps all but one of its blocks in the reduced
// system.
//
// A row that touches an eliminated block is eliminated with it. All others stay
// in the reduced system, where they only touch kept variables. So the reduced
// system is again a KktSystem.
struct EliminationPlan {
  struct Block {
    int start = 0;  // First variable, among all of them.
    int size = 0;
    int reduced = -1;  // First variable in the reduced system, or -1.
  };
  // An eliminated block, its rows, and the kept blocks they are linked to.
  struct Cluster {
    int block = 0;
    int size = 0;
    std::vector<int> rows;
    std::vector<int> neighbors;  // Kept blocks, in order.
    int neighbor_size = 0;       // Their variables.
  };

  std::vector<Block> blocks;
  std::vector<int> block_of;  // For each variable.
  std::vector<Cluster> clusters;
  std::vector<int> cluster_of;      // For each block, or -1.
  std::vector<int> cluster_of_row;  // Or -1.
  std::vector<int> reduced_row;     // For each row, or -1.
  int num_reduced = 0;
  int num_reduced_rows = 0;
};

// The patterns must be sparse or null. A null pattern is empty.
EliminationPlan PlanElimination(Index num_steps, Index num_rows,
                                const SparseIndex* hessian,
                                const SparseIndex* jacobian);

// The share of variables that would be eliminated, judged from first
// derivatives alone. Cheap enough to choose a solver by.
double EliminableShare(const SparseLayout& layout, Index num_steps);

}  // namespace talweg
