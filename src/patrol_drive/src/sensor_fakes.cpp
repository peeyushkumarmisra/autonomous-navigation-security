/**
 * sensor_fakes.cpp
 * What:  See sensor_fakes.hpp.
 * Core:  every function
 * Shell: none
 */
#include "patrol_drive/sensor_fakes.hpp"

#include <map>
#include <stdexcept>

namespace patrol_drive {

Fake to_fake(const std::string& name) {
    static const std::map<std::string, Fake> kNames{{"none", Fake::kNone},
                                                    {"wheel_drift", Fake::kWheelDrift},
                                                    {"wheel_freeze", Fake::kWheelFreeze},
                                                    {"gyro_drift", Fake::kGyroDrift},
                                                    {"gyro_freeze", Fake::kGyroFreeze}};
    const auto found = kNames.find(name);
    // CONTRACT
    if (found == kNames.end()) {
        throw std::invalid_argument("unknown attack: " + name);
    }
    return found->second;
}

double fake_speed(bool drift, double truth, double frozen, double growth, double since_s) {
    return drift ? truth + growth * since_s : frozen;
}

}  // namespace patrol_drive
