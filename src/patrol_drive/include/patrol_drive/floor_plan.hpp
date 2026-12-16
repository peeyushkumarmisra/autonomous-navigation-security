/**
 * floor_plan.hpp
 * What:  Reads the map file of Project B, so the planner sees the same walls and machines as Nav2
 *        and Gazebo.
 * Core:  FloorPlan
 * Shell: load_floor_plan
 */
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace patrol_drive {

// TYPED
/** One grid square. Row 0 is the top row, as in Project B. */
struct Cell {
    int row{};
    int col{};
};

// TYPED
/** A machine and the spot the robot stops at, in the map frame. */
struct Machine {
    std::string unit;
    Cell cell;
    double x_m{};
    double y_m{};
};

// TYPED
/** The grid with everything the route depends on. free holds size * size cells, row by row. */
struct FloorPlan {
    int size{};
    double cell_size_m{};
    std::vector<bool> free;
    Cell entry;
    Cell exit;
    std::vector<Machine> machines;

    /**
     * Purpose:    The one place that knows how cells are stored.
     * Input:      cell, Cell, may lie outside the map.
     * Output:     bool, true when the robot can stand there.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    [[nodiscard]] bool is_free(Cell cell) const;

    /**
     * Purpose:    Turns a cell into a goal for Nav2.
     * Input:      cell, Cell.
     * Output:     (x, y) in metres, the cell's centre in the map frame.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Rows grow downwards, y grows upwards.
     */
    [[nodiscard]] std::pair<double, double> to_xy(Cell cell) const;

    /**
     * Purpose:    Finds the robot on the grid after a failed goal.
     * Input:      x_m, y_m, metres in the map frame.
     * Output:     Cell, may lie outside the map.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    [[nodiscard]] Cell to_cell(double x_m, double y_m) const;
};

/**
 * Purpose:    Reads <map>.yaml and its .pgm image.
 * Input:      yaml_path, path of the YAML file.
 * Output:     FloorPlan.
 * Complexity: O(pixels) time and memory.
 * Hazards:    std::runtime_error when the image can't be read or a machine stands in a wall;
 *             YAML::Exception on a damaged YAML file.
 */
FloorPlan load_floor_plan(const std::string& yaml_path);

}  // namespace patrol_drive
