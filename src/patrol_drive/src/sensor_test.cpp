/**
 * sensor_test.cpp
 * What:  Proves that faked sensors are caught and that honest ones aren't accused.
 * Core:  patrol, and every test
 * Shell: none
 */
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "patrol_drive/sensor_fakes.hpp"
#include "patrol_drive/sensor_watch.hpp"

namespace patrol_drive {
namespace {

constexpr double kStep = 0.02;
constexpr double kLag = 0.1;
constexpr double kAttack = 30.0;
constexpr double kEnd = 90.0;
const WatchRules kRules{kLag, 0.5, 3.0, 0.01, 0.1, 1.0};

/** Purpose: what the robot is told: drive ten seconds, stand three, and so on. */
double command(double time_s) { return std::fmod(time_s, 13.0) < 10.0 ? 0.2 : 0.0; }

/** Purpose: one drive with a fake that begins at kAttack. Returns when it was caught, or kEnd. */
double patrol(Fake fake, double growth, double start_s = 0.0) {
    SensorWatch watch(kRules);
    double speed = 0.0;
    double frozen = 0.0;
    for (double time_s = 0.0; time_s < kEnd; time_s += kStep) {
        watch.on_command(start_s + time_s, command(time_s));
        speed += (command(time_s) - speed) * kStep / kLag;
        double told = speed;
        if (fake != Fake::kNone && time_s >= kAttack) {
            told = fake_speed(fake == Fake::kWheelDrift, speed, frozen, growth, time_s - kAttack);
        } else {
            frozen = speed;
        }
        watch.on_reading(start_s + time_s, told);
        if (watch.is_fake()) {
            return time_s;
        }
    }
    return kEnd;
}

TEST(SensorWatch, HonestRobotIsNeverAccused) { EXPECT_EQ(patrol(Fake::kNone, 0.0), kEnd); }

TEST(SensorWatch, StartTimeDoesntMatter) {
    constexpr double kToday = 1.8e9;
    EXPECT_EQ(patrol(Fake::kNone, 0.0, kToday), kEnd);
    EXPECT_NEAR(patrol(Fake::kWheelDrift, 0.01, kToday), patrol(Fake::kWheelDrift, 0.01), kStep);
}

TEST(SensorWatch, SlowDriftIsCaughtBeforeItMatters) {
    for (const double growth : {0.002, 0.005, 0.01}) {
        const double caught = patrol(Fake::kWheelDrift, growth);
        EXPECT_GT(caught, kAttack);
        EXPECT_LT((caught - kAttack) * growth, 0.06) << "m/s wrong, growth " << growth;
    }
}

TEST(SensorWatch, FrozenSensorIsCaughtWhenTheRobotStopsOrStarts) {
    const double caught = patrol(Fake::kWheelFreeze, 0.0);
    EXPECT_GT(caught, kAttack);
    EXPECT_LT(caught, kAttack + 15.0);
}

TEST(SensorWatch, SlidingOnAfterATurnIsForgiven) {
    const auto highest = [](double settle_s) {
        SensorWatch watch({kLag, settle_s, 3.0, 0.02, 0.5, 1.0});
        double speed = -1.0;
        double worst = 0.0;
        for (double time_s = 0.0; time_s < 10.0; time_s += kStep) {
            const double told = time_s < 5.0 ? -1.0 : 0.0;
            watch.on_command(time_s, told);
            // the robot slows down by 2 rad/s every second, however hard the wheels brake
            speed = std::min(told, speed + 2.0 * kStep);
            watch.on_reading(time_s, speed);
            worst = std::max(worst, std::abs(watch.score()));
        }
        return worst;
    };
    EXPECT_GT(highest(0.01), 1.0);
    EXPECT_LT(highest(0.5), 0.5);
}

TEST(SensorWatch, OldMessagesChangeNothing) {
    SensorWatch watch(kRules);
    watch.on_command(10.0, 0.0);
    watch.on_reading(10.0, 0.0);
    watch.on_reading(9.0, 5.0);
    EXPECT_DOUBLE_EQ(watch.score(), 0.0);
}

TEST(SensorWatch, RefusesNumbersThatCantWork) {
    WatchRules rules = kRules;
    rules.memory_s = 0.0;
    EXPECT_THROW(SensorWatch{rules}, std::invalid_argument);
}

TEST(FakeSpeed, DriftGrowsAndFreezeStays) {
    EXPECT_DOUBLE_EQ(fake_speed(true, 0.2, 0.1, 0.01, 5.0), 0.25);
    EXPECT_DOUBLE_EQ(fake_speed(false, 0.2, 0.1, 0.01, 5.0), 0.1);
}

TEST(ToFake, RefusesAMisspeltAttack) {
    EXPECT_EQ(to_fake("gyro_freeze"), Fake::kGyroFreeze);
    EXPECT_THROW(to_fake("giro_freeze"), std::invalid_argument);
}

}  // namespace
}  // namespace patrol_drive
