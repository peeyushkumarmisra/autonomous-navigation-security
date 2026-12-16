/**
 * route.cpp
 * What:  See route.hpp.
 * Core:  every function
 * Shell: none
 */
#include "patrol_drive/route.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <queue>
#include <stdexcept>

namespace patrol_drive {
namespace {

constexpr std::array<Cell, 4> kMoves{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
constexpr int kNever = std::numeric_limits<int>::max() / 2;

}  // namespace

std::vector<int> count_moves(const FloorPlan& plan, Cell start) {
    const auto at = [&plan](Cell cell) {
        return static_cast<std::size_t>(cell.row) * plan.size + cell.col;
    };
    std::vector<int> moves(plan.free.size(), kUnreachable);
    std::queue<Cell> queue;
    if (plan.is_free(start)) {
        moves[at(start)] = 0;
        queue.push(start);
    }
    while (!queue.empty()) {
        const Cell cell = queue.front();
        queue.pop();
        for (const Cell& move : kMoves) {
            const Cell next{cell.row + move.row, cell.col + move.col};
            if (plan.is_free(next) && moves[at(next)] == kUnreachable) {
                moves[at(next)] = moves[at(cell)] + 1;
                queue.push(next);
            }
        }
    }
    return moves;
}

std::vector<int> best_order(const FloorPlan& plan, Cell start, const std::vector<int>& machines) {
    const int count = static_cast<int>(machines.size());
    // CONTRACT
    if (count > kMostMachines) {
        throw std::invalid_argument("too many machines for an exact order");
    }
    if (count == 0) {
        return {};
    }
    const auto look_up = [&plan](const std::vector<int>& moves, Cell cell) {
        const int found = moves[static_cast<std::size_t>(cell.row) * plan.size + cell.col];
        // NEGATIVE SPACE
        if (found == kUnreachable) {
            throw std::invalid_argument("a machine or the exit can't be reached");
        }
        return found;
    };
    const auto from_start = count_moves(plan, start);
    std::vector<std::vector<int>> between(count, std::vector<int>(count));
    std::vector<int> leave(count);
    for (int a = 0; a < count; ++a) {
        const auto moves = count_moves(plan, plan.machines[machines[a]].cell);
        leave[a] = look_up(moves, plan.exit);
        for (int b = 0; b < count; ++b) {
            between[a][b] = look_up(moves, plan.machines[machines[b]].cell);
        }
    }

    // best[seen][last]: fewest moves that visit the set "seen" and end at machine "last"
    const int sets = 1 << count;
    std::vector<std::vector<int>> best(sets, std::vector<int>(count, kNever));
    std::vector<std::vector<int>> before(sets, std::vector<int>(count, 0));
    for (int i = 0; i < count; ++i) {
        best[1 << i][i] = look_up(from_start, plan.machines[machines[i]].cell);
    }
    for (int seen = 1; seen < sets; ++seen) {
        for (int last = 0; last < count; ++last) {
            for (int next = 0; next < count && best[seen][last] < kNever; ++next) {
                const int wider = seen | 1 << next;
                const int moves = best[seen][last] + between[last][next];
                if (wider != seen && moves < best[wider][next]) {
                    best[wider][next] = moves;
                    before[wider][next] = last;
                }
            }
        }
    }

    int seen = sets - 1;
    int last = 0;
    for (int i = 1; i < count; ++i) {
        if (best[seen][i] + leave[i] < best[seen][last] + leave[last]) {
            last = i;
        }
    }
    std::vector<int> order;
    while (seen != 0) {
        order.push_back(machines[last]);
        const int previous = before[seen][last];
        seen ^= 1 << last;
        last = previous;
    }
    std::reverse(order.begin(), order.end());
    return order;
}

}  // namespace patrol_drive
