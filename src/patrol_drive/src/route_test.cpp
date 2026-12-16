/**
 * route_test.cpp
 * What:  Proves the map reader and the route planner on maps small enough to check by hand.
 * Core:  draw, and every test
 * Shell: save
 */
#include "patrol_drive/route.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>

namespace patrol_drive {
namespace {

const std::vector<std::string> kSmall{"#S####", "#.A..#", "#.##.#", "#B...#", "####E#", "######"};

/** Purpose: builds a map from a drawing: # wall, S entry, E exit, any other letter a machine. */
FloorPlan draw(const std::vector<std::string>& rows) {
    FloorPlan plan;
    plan.size = static_cast<int>(rows.size());
    plan.cell_size_m = 1.0;
    for (int row = 0; row < plan.size; ++row) {
        for (int col = 0; col < plan.size; ++col) {
            const char mark = rows[row][col];
            plan.free.push_back(mark != '#');
            if (mark == 'S') {
                plan.entry = {row, col};
            } else if (mark == 'E') {
                plan.exit = {row, col};
            } else if (mark != '#' && mark != '.') {
                plan.machines.push_back({std::string(1, mark), {row, col}});
            }
        }
    }
    return plan;
}

/** Purpose: moves from the entry past these machines to the exit. */
int length(const FloorPlan& plan, const std::vector<int>& order) {
    int moves = 0;
    Cell here = plan.entry;
    for (const int index : order) {
        const Cell next = plan.machines[index].cell;
        moves += count_moves(plan, here)[next.row * plan.size + next.col];
        here = next;
    }
    return moves + count_moves(plan, here)[plan.exit.row * plan.size + plan.exit.col];
}

/** Purpose: the numbers 0 to count - 1. */
std::vector<int> first(int count) {
    std::vector<int> all(count);
    std::iota(all.begin(), all.end(), 0);
    return all;
}

/** Purpose: writes the drawing the way Project B does, ten pixels per cell. */
std::string save(const FloorPlan& plan, const std::string& name) {
    constexpr int kPerCell = 10;
    const auto folder = std::filesystem::path(testing::TempDir());
    std::ofstream image(folder / (name + ".pgm"), std::ios::binary);
    image << "P5\n" << plan.size * kPerCell << " " << plan.size * kPerCell << "\n255\n";
    for (int row = 0; row < plan.size * kPerCell; ++row) {
        for (int col = 0; col < plan.size * kPerCell; ++col) {
            image.put(plan.is_free({row / kPerCell, col / kPerCell}) ? '\xfe' : '\x00');
        }
    }
    const auto path = folder / (name + ".yaml");
    std::ofstream(path) << "image: " << name << ".pgm\nresolution: 0.1\nfree_thresh: 0.25\n"
                        << "patrol:\n  cell_size_m: 1.0\n  entry: [0, 1]\n  exit: [4, 4]\n"
                        << "  assets:\n    CNC-F: {cell: [1, 2], x_m: 2.5, y_m: 4.5}\n";
    return path.string();
}

TEST(CountMoves, GoesAroundWalls) {
    const FloorPlan plan = draw(kSmall);
    const auto moves = count_moves(plan, plan.entry);
    EXPECT_EQ(moves[1 * plan.size + 2], 2);
    EXPECT_EQ(moves[3 * plan.size + 1], 3);
    EXPECT_EQ(moves[0], kUnreachable);
}

TEST(BestOrder, VisitsTheDetourFirst) {
    const FloorPlan plan = draw(kSmall);
    EXPECT_EQ(best_order(plan, plan.entry, {0, 1}), (std::vector<int>{0, 1}));
    EXPECT_EQ(best_order(plan, plan.exit, {1, 0}).size(), 2U);
    EXPECT_TRUE(best_order(plan, plan.entry, {}).empty());
}

TEST(BestOrder, NoOtherOrderIsShorter) {
    const std::vector<std::string> hall{"#S######", "#......#", "#......#", "#......#",
                                        "#......#", "#......#", "#......#", "######E#"};
    FloorPlan plan = draw(hall);
    std::mt19937 random(0);
    std::uniform_int_distribution<int> cell(1, plan.size - 2);
    for (int round = 0; round < 20; ++round) {
        plan.machines.clear();
        for (int i = 0; i < 6; ++i) {
            plan.machines.push_back({std::to_string(i), {cell(random), cell(random)}});
        }
        std::vector<int> order = first(6);
        int shortest = length(plan, order);
        while (std::next_permutation(order.begin(), order.end())) {
            shortest = std::min(shortest, length(plan, order));
        }
        EXPECT_EQ(length(plan, best_order(plan, plan.entry, first(6))), shortest);
    }
}

TEST(BestOrder, RefusesWhatItCantSolve) {
    const FloorPlan plan = draw({"#S##", "#.##", "##A#", "##E#"});
    EXPECT_THROW(best_order(plan, plan.entry, {0}), std::invalid_argument);
    EXPECT_THROW(best_order(plan, plan.entry, first(kMostMachines + 1)), std::invalid_argument);
}

TEST(LoadFloorPlan, ReadsBackWhatWasSaved) {
    const FloorPlan drawn = draw(kSmall);
    const FloorPlan plan = load_floor_plan(save(drawn, "small"));
    EXPECT_EQ(plan.size, drawn.size);
    EXPECT_EQ(plan.free, drawn.free);
    ASSERT_EQ(plan.machines.size(), 1U);
    EXPECT_EQ(plan.machines[0].unit, "CNC-F");
    const auto [x_m, y_m] = plan.to_xy(plan.machines[0].cell);
    EXPECT_DOUBLE_EQ(x_m, plan.machines[0].x_m);
    EXPECT_DOUBLE_EQ(y_m, plan.machines[0].y_m);
    const Cell back = plan.to_cell(x_m, y_m);
    EXPECT_EQ(back.row, plan.machines[0].cell.row);
    EXPECT_EQ(back.col, plan.machines[0].cell.col);
}

TEST(LoadFloorPlan, RefusesAMachineInAWall) {
    FloorPlan plan = draw(kSmall);
    plan.free[1 * plan.size + 2] = false;
    EXPECT_THROW(load_floor_plan(save(plan, "broken")), std::runtime_error);
}

}  // namespace
}  // namespace patrol_drive
