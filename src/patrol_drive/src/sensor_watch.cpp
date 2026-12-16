/**
 * sensor_watch.cpp
 * What:  See sensor_watch.hpp.
 * Core:  every function
 * Shell: none
 */
#include "patrol_drive/sensor_watch.hpp"

#include <algorithm>
#include <stdexcept>

namespace patrol_drive {
namespace {

/** Purpose: seconds since the last message, and 0 for the first one or one that comes late. */
double move_clock(std::optional<double>& clock_s, double time_s) {
    const double since_s = clock_s ? std::max(0.0, time_s - *clock_s) : 0.0;
    clock_s = clock_s ? std::max(*clock_s, time_s) : time_s;
    return since_s;
}

}  // namespace

SensorWatch::SensorWatch(const WatchRules& rules) : rules_(rules), tolerance_(rules.still) {
    // CONTRACT
    if (std::min({rules.lag_s, rules.settle_s, rules.memory_s, rules.still, rules.limit}) <= 0 ||
        rules.slack < 0) {
        throw std::invalid_argument("all times, still and limit must be above 0");
    }
}

void SensorWatch::on_command(double time_s, double speed) {
    advance(time_s);
    command_ = speed;
}

void SensorWatch::on_reading(double time_s, double speed) {
    advance(time_s);
    const double residual = (speed - expected_) / tolerance_;
    const double weight = 1 - std::exp(-move_clock(read_s_, time_s) / rules_.memory_s);
    score_ += weight * (residual - score_);
}

void SensorWatch::advance(double time_s) {
    const double since_s = move_clock(moved_s_, time_s);
    const double keep = std::exp(-since_s / rules_.lag_s);
    // a standing robot must stand still; a fast one may be off by a share of its speed
    const double allowed = rules_.still + rules_.slack * std::abs(command_);
    expected_ = command_ + keep * (expected_ - command_);
    // the tolerance grows at once, but shrinks slowly: after a turn the robot slides on for a
    // moment
    const double settling = allowed + std::exp(-since_s / rules_.settle_s) * (tolerance_ - allowed);
    tolerance_ = std::max(allowed, settling);
}

}  // namespace patrol_drive
