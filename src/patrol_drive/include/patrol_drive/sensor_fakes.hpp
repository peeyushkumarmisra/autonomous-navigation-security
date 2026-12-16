/**
 * sensor_fakes.hpp
 * What:  The ways in which the trickster can fake the robot's own sensors (step C5).
 * Core:  every function
 * Shell: none
 */
#pragma once

#include <string>

namespace patrol_drive {

// TYPED
/** What is faked, and how. A drift starts at zero and grows; a freeze repeats the last value. */
enum class Fake { kNone, kWheelDrift, kWheelFreeze, kGyroDrift, kGyroFreeze };

/**
 * Purpose:    Reads the attack's name from the launch command.
 * Input:      name, one of none, wheel_drift, wheel_freeze, gyro_drift, gyro_freeze.
 * Output:     Fake.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    std::invalid_argument on an unknown name.
 */
Fake to_fake(const std::string& name);

/**
 * Purpose:    Fakes one speed. Wheels and gyro both report a speed, so one function serves both.
 * Input:      drift, bool, whether it drifts; otherwise it freezes.
 *             truth, the real speed, m/s or rad/s.
 *             frozen, the speed when the attack began.
 *             growth, how fast a drift grows, per second.
 *             since_s, seconds since the attack began.
 * Output:     the speed the robot is told.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    none.
 */
double fake_speed(bool drift, double truth, double frozen, double growth, double since_s);

}  // namespace patrol_drive
