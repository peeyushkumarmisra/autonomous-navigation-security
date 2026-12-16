/**
 * monitor_node.cpp
 * What:  Step C5. Watches the wheels and the gyro and stops the patrol when one of them lies.
 * Core:  none; the judgement is in sensor_watch.cpp
 * Shell: MonitorNode
 */
#include <fstream>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <string>

#include "patrol_drive/sensor_watch.hpp"

namespace patrol_drive {

/** One SensorWatch per sensor. Writes their scores to a file and raises the alarm once. */
class MonitorNode : public rclcpp::Node {
  public:
    /**
     * Purpose:    Connects the topics.
     * Input:      ROS parameters log_file (path), lag_s, settle_s and memory_s.
     *             still, slack and limit, once for "wheel" and once for "gyro".
     * Output:     none.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    std::invalid_argument on a bad number in params.yaml.
     */
    MonitorNode()
        : Node("monitor_node"),
          log_(declare_parameter<std::string>("log_file")),
          lag_s_(declare_parameter<double>("lag_s")),
          settle_s_(declare_parameter<double>("settle_s")),
          memory_s_(declare_parameter<double>("memory_s")),
          wheels_(read_rules("wheel")),
          gyro_(read_rules("gyro")) {
        log_ << "time_s,wheel_score,gyro_score\n";
        const auto quality = rclcpp::SensorDataQoS();
        // transient_local: the planner gets the alarm even when it starts later
        alarm_ =
            create_publisher<std_msgs::msg::String>("nav_alarm", rclcpp::QoS(1).transient_local());
        command_in_ = create_subscription<geometry_msgs::msg::TwistStamped>(
            "cmd_vel", quality, [this](const geometry_msgs::msg::TwistStamped& message) {
                const double time_s = rclcpp::Time(message.header.stamp).seconds();
                wheels_.on_command(time_s, message.twist.linear.x);
                gyro_.on_command(time_s, message.twist.angular.z);
            });
        wheels_in_ = create_subscription<nav_msgs::msg::Odometry>(
            "odom", quality, [this](const nav_msgs::msg::Odometry& message) {
                const double time_s = rclcpp::Time(message.header.stamp).seconds();
                wheels_.on_reading(time_s, message.twist.twist.linear.x);
                log_ << time_s << ',' << wheels_.score() << ',' << gyro_.score() << '\n';
                check(time_s);
            });
        gyro_in_ = create_subscription<sensor_msgs::msg::Imu>(
            "imu", quality, [this](const sensor_msgs::msg::Imu& message) {
                const double time_s = rclcpp::Time(message.header.stamp).seconds();
                gyro_.on_reading(time_s, message.angular_velocity.z);
                check(time_s);
            });
    }

  private:
    /**
     * Purpose:    The numbers of one sensor, handed over by the launch file.
     * Input:      name, "wheel" or "gyro".
     * Output:     WatchRules.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    rclcpp raises an exception when params.yaml misses one of them.
     */
    WatchRules read_rules(const std::string& name) {
        return {lag_s_,
                settle_s_,
                memory_s_,
                declare_parameter<double>(name + "_still"),
                declare_parameter<double>(name + "_slack"),
                declare_parameter<double>(name + "_limit")};
    }

    /**
     * Purpose:    Raises the alarm the first time a sensor is caught.
     * Input:      time_s, seconds.
     * Output:     none. Publishes nav_alarm at most once.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    void check(double time_s) {
        if (raised_ || (!wheels_.is_fake() && !gyro_.is_fake())) {
            return;
        }
        raised_ = true;
        std_msgs::msg::String alarm;
        alarm.data = std::string("the ") + (wheels_.is_fake() ? "wheels" : "gyro") +
                     " can't be trusted any more";
        alarm_->publish(alarm);
        RCLCPP_ERROR(get_logger(), "ALARM at %.1f s: %s", time_s, alarm.data.c_str());
    }

    std::ofstream log_;
    double lag_s_;
    double settle_s_;
    double memory_s_;
    SensorWatch wheels_;
    SensorWatch gyro_;
    bool raised_{false};
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr alarm_;
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr command_in_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr wheels_in_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr gyro_in_;
};

}  // namespace patrol_drive

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<patrol_drive::MonitorNode>());
    rclcpp::shutdown();
    return 0;
}
