/**
 * trickster_node.cpp
 * What:  Step C5. Sits between Gazebo and the robot and passes the wheel and gyro messages on.
 *        Some time after the robot's first move it starts to fake one of the two.
 * Core:  none; the fakes come from sensor_fakes.cpp
 * Shell: TricksterNode
 */
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <optional>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <string>

#include "patrol_drive/sensor_fakes.hpp"

namespace patrol_drive {

/** Relays raw/odom to odom and raw/imu to imu, honest until the attack begins. */
class TricksterNode : public rclcpp::Node {
  public:
    /**
     * Purpose:    Reads which sensor to fake, and when.
     * Input:      ROS parameters attack, starts_after_s, wheel_growth and gyro_growth.
     * Output:     none.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    std::invalid_argument on an unknown attack.
     */
    TricksterNode()
        : Node("trickster_node"),
          name_(declare_parameter<std::string>("attack")),
          fake_(to_fake(name_)),
          starts_after_s_(declare_parameter<double>("starts_after_s")),
          wheel_growth_(declare_parameter<double>("wheel_growth")),
          gyro_growth_(declare_parameter<double>("gyro_growth")) {
        const auto quality = rclcpp::SensorDataQoS();
        wheels_out_ = create_publisher<nav_msgs::msg::Odometry>("odom", rclcpp::QoS(10));
        gyro_out_ = create_publisher<sensor_msgs::msg::Imu>("imu", rclcpp::QoS(10));
        // the clock starts with the first move, however long the detectors take to load
        command_in_ = create_subscription<geometry_msgs::msg::TwistStamped>(
            "cmd_vel", quality, [this](const geometry_msgs::msg::TwistStamped& message) {
                const bool moves = message.twist.linear.x != 0 || message.twist.angular.z != 0;
                if (!first_move_ && moves) {
                    first_move_ = rclcpp::Time(message.header.stamp);
                }
            });
        wheels_in_ = create_subscription<nav_msgs::msg::Odometry>(
            "raw/odom", quality, [this](nav_msgs::msg::Odometry message) {
                double& speed = message.twist.twist.linear.x;
                const bool drift = fake_ == Fake::kWheelDrift;
                if (drift || fake_ == Fake::kWheelFreeze) {
                    speed = pass(message.header.stamp, speed, drift, wheel_growth_);
                }
                wheels_out_->publish(message);
            });
        gyro_in_ = create_subscription<sensor_msgs::msg::Imu>(
            "raw/imu", quality, [this](sensor_msgs::msg::Imu message) {
                double& speed = message.angular_velocity.z;
                const bool drift = fake_ == Fake::kGyroDrift;
                if (drift || fake_ == Fake::kGyroFreeze) {
                    speed = pass(message.header.stamp, speed, drift, gyro_growth_);
                }
                gyro_out_->publish(message);
            });
    }

  private:
    /**
     * Purpose:    Honest until the attack starts, faked from then on. Every attack is logged, so
     *             the monitor can be graded.
     * Input:      stamp, time of the message.
     *             speed, the real speed.
     *             drift, bool, whether it drifts; otherwise it freezes.
     *             growth, per second.
     * Output:     the speed to pass on.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    double pass(const rclcpp::Time& stamp, double speed, bool drift, double growth) {
        if (!first_move_ || (stamp - *first_move_).seconds() < starts_after_s_) {
            frozen_ = speed;
            return speed;
        }
        const double since_s = (stamp - *first_move_).seconds() - starts_after_s_;
        RCLCPP_WARN_ONCE(get_logger(), "ATTACK %s begins at %.1f s", name_.c_str(),
                         stamp.seconds());
        return fake_speed(drift, speed, frozen_, growth, since_s);
    }

    std::string name_;
    Fake fake_;
    double starts_after_s_;
    double wheel_growth_;
    double gyro_growth_;
    double frozen_{0.0};
    std::optional<rclcpp::Time> first_move_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr command_in_;
    rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr wheels_out_;
    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr gyro_out_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheels_in_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr gyro_in_;
};

}  // namespace patrol_drive

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<patrol_drive::TricksterNode>());
    rclcpp::shutdown();
    return 0;
}
