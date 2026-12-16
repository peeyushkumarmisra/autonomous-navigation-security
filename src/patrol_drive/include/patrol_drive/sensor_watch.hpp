/**
 * sensor_watch.hpp
 * What:  Notices when a speed sensor is being faked. It compares every reading with the speed that
 *        the robot was told to drive, and an EWMA adds up differences that stay.
 * Core:  SensorWatch
 * Shell: none
 */
#pragma once

#include <cmath>
#include <optional>

namespace patrol_drive {

// TYPED
/** The numbers for one sensor, in its own unit: m/s for the wheels, rad/s for the gyro. */
struct WatchRules {
    double lag_s{};
    double settle_s{};
    double memory_s{};
    double still{};
    double slack{};
    double limit{};
};

/** Watches one sensor. Feed it commands and readings with their time stamps. */
class SensorWatch {
  public:
    /**
     * Purpose:    Starts with a robot that stands still.
     * Input:      rules, WatchRules.
     * Output:     none.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    std::invalid_argument when a time, still or limit isn't above 0.
     */
    explicit SensorWatch(const WatchRules& rules);

    /**
     * Purpose:    Takes in what the robot was told to do.
     * Input:      time_s, seconds.
     *             speed, m/s or rad/s.
     * Output:     none.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    void on_command(double time_s, double speed);

    /**
     * Purpose:    Compares one reading with the command. Nothing here learns from the sensor, so a
     *             slow drift can't teach the watch that drifting is normal.
     * Input:      time_s, seconds.
     *             speed, m/s or rad/s, as the sensor reports it.
     * Output:     none. Changes score.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    A robot that can't follow its commands, for example because it is being carried,
     *             looks like a faked sensor.
     */
    void on_reading(double time_s, double speed);

    /** Purpose: how far off the sensor has been lately. 1 = all that the robot's lag can explain.
     */
    [[nodiscard]] double score() const { return score_; }

    /** Purpose: the answer. */
    [[nodiscard]] bool is_fake() const { return std::abs(score_) > rules_.limit; }

  private:
    /** Purpose: lets the expected speed follow the command, with the lag of the motors. */
    void advance(double time_s);

    WatchRules rules_;
    double command_{0.0};
    double expected_{0.0};
    double tolerance_;
    double score_{0.0};
    // empty until the first message, which only starts the clock
    std::optional<double> moved_s_;
    std::optional<double> read_s_;
};

}  // namespace patrol_drive
