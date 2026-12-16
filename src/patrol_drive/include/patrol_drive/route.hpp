/**
 * route.hpp
 * What:  Picks the best order of the machines. The C++ twin of best_order in navigate/route.py, the
 *        planner that won the comparison in Project B.
 * Core:  count_moves, best_order
 * Shell: none
 */
#pragma once

#include <vector>

#include "patrol_drive/floor_plan.hpp"

namespace patrol_drive {

constexpr int kUnreachable = -1;

/**
 * Purpose:    Moves from one cell to every other cell. One flood gives all distances at once; A*
 *             would need a new search for every pair.
 * Input:      plan, FloorPlan.
 *             start, Cell.
 * Output:     size * size moves, row by row; kUnreachable for walls and cut-off cells.
 * Complexity: O(size^2) time and memory.
 * Hazards:    none; a start inside a wall gives kUnreachable everywhere.
 */
std::vector<int> count_moves(const FloorPlan& plan, Cell start);

/**
 * Purpose:    The order with the fewest moves from start past all these machines to the exit
 *             (Held-Karp). It starts anywhere, so it can plan again after a failed goal.
 * Input:      plan, FloorPlan.
 *             start, Cell, where the robot is.
 *             machines, places in plan.machines that are still to do.
 * Output:     the same places in the best order.
 * Complexity: O(n^2 * 2^n) time, O(n * 2^n) memory, n = machines.
 * Hazards:    std::invalid_argument above kMostMachines, or when a machine can't be reached.
 */
std::vector<int> best_order(const FloorPlan& plan, Cell start, const std::vector<int>& machines);

/** 2^16 sets of machines still fit in a few megabytes and plan in well under a second. */
constexpr int kMostMachines = 16;

}  // namespace patrol_drive
