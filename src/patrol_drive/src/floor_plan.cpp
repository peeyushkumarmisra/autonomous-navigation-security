/**
 * floor_plan.cpp
 * What:  See floor_plan.hpp.
 * Core:  FloorPlan, to_cell_list
 * Shell: read_pixels, load_floor_plan
 */
#include "patrol_drive/floor_plan.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace patrol_drive {
namespace {

struct Image {
    int width{};
    int height{};
    std::vector<std::uint8_t> pixels;
};

/** Purpose: reads a binary .pgm, the only image format that save_map writes. */
Image read_pixels(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::string magic;
    int brightest{};
    Image image;
    file >> magic >> image.width >> image.height >> brightest;
    file.get();
    // CONTRACT
    if (!file || magic != "P5" || brightest != std::numeric_limits<std::uint8_t>::max()) {
        throw std::runtime_error(path.string() + " isn't a map image");
    }
    image.pixels.resize(static_cast<std::size_t>(image.width) * image.height);
    file.read(reinterpret_cast<char*>(image.pixels.data()),
              static_cast<std::streamsize>(image.pixels.size()));
    // NEGATIVE SPACE
    if (!file) {
        throw std::runtime_error(path.string() + " ends too early");
    }
    return image;
}

/** Purpose: a [row, col] pair from the YAML file. */
Cell read_cell(const YAML::Node& node) { return {node[0].as<int>(), node[1].as<int>()}; }

}  // namespace

bool FloorPlan::is_free(Cell cell) const {
    const bool inside = cell.row >= 0 && cell.col >= 0 && cell.row < size && cell.col < size;
    return inside && free[static_cast<std::size_t>(cell.row) * size + cell.col];
}

std::pair<double, double> FloorPlan::to_xy(Cell cell) const {
    const double half = cell_size_m / 2;
    return {cell.col * cell_size_m + half, (size - 1 - cell.row) * cell_size_m + half};
}

Cell FloorPlan::to_cell(double x_m, double y_m) const {
    return {size - 1 - static_cast<int>(std::floor(y_m / cell_size_m)),
            static_cast<int>(std::floor(x_m / cell_size_m))};
}

FloorPlan load_floor_plan(const std::string& yaml_path) {
    const YAML::Node meta = YAML::LoadFile(yaml_path);
    const YAML::Node patrol = meta["patrol"];
    const auto image_path =
        std::filesystem::path(yaml_path).parent_path() / meta["image"].as<std::string>();
    const Image image = read_pixels(image_path);

    FloorPlan plan;
    plan.cell_size_m = patrol["cell_size_m"].as<double>();
    plan.entry = read_cell(patrol["entry"]);
    plan.exit = read_cell(patrol["exit"]);
    const auto per_cell =
        static_cast<int>(std::lround(plan.cell_size_m / meta["resolution"].as<double>()));
    plan.size = image.height / per_cell;
    const double darkest_floor = meta["free_thresh"].as<double>();
    for (int row = 0; row < plan.size; ++row) {
        for (int col = 0; col < plan.size; ++col) {
            const auto corner = static_cast<std::size_t>(row) * per_cell * image.width;
            const std::size_t at = corner + static_cast<std::size_t>(col) * per_cell;
            const double darkness =
                1.0 - image.pixels[at] / double{std::numeric_limits<std::uint8_t>::max()};
            plan.free.push_back(darkness <= darkest_floor);
        }
    }
    for (const auto& entry : patrol["assets"]) {
        const YAML::Node spot = entry.second;
        plan.machines.push_back({entry.first.as<std::string>(), read_cell(spot["cell"]),
                                 spot["x_m"].as<double>(), spot["y_m"].as<double>()});
        // NEGATIVE SPACE
        if (!plan.is_free(plan.machines.back().cell)) {
            throw std::runtime_error(plan.machines.back().unit + " stands in a wall");
        }
    }
    return plan;
}

}  // namespace patrol_drive
