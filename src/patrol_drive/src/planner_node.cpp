/**
 * planner_node.cpp
 * What:  Step C3. Drives the patrol: picks the best order of the machines, sends each one to Nav2,
 *        asks the inspection node at every stop, and leaves through the exit.
 * Core:  none; the route comes from route.cpp
 * Shell: PlannerNode
 */
#include <functional>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <memory>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav_msgs/msg/path.hpp>
#include <patrol_interfaces/srv/inspect.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <std_msgs/msg/string.hpp>
#include <string>
#include <vector>

#include "patrol_drive/floor_plan.hpp"
#include "patrol_drive/route.hpp"

namespace patrol_drive {

using Drive = nav2_msgs::action::NavigateToPose;
using DriveHandle = rclcpp_action::ClientGoalHandle<Drive>;
using Inspect = patrol_interfaces::srv::Inspect;

/** Runs one patrol, one stop after the other. Everything happens in callbacks, nothing waits. */
class PlannerNode : public rclcpp::Node {
  public:
    /**
     * Purpose:    Loads the map and waits for Nav2 and the inspection node.
     * Input:      ROS parameters map_file (path) and retry_s (seconds between two looks).
     * Output:     none.
     * Complexity: as load_floor_plan.
     * Hazards:    std::runtime_error when the map can't be read.
     */
    PlannerNode()
        : Node("planner_node"),
          plan_(load_floor_plan(declare_parameter<std::string>("map_file"))),
          here_(plan_.entry),
          drive_(rclcpp_action::create_client<Drive>(this, "navigate_to_pose")),
          inspect_(create_client<Inspect>("inspect")) {
        for (int i = 0; i < static_cast<int>(plan_.machines.size()); ++i) {
            left_.push_back(i);
        }
        // transient_local: RViz gets the route even when it opens later
        route_ =
            create_publisher<nav_msgs::msg::Path>("patrol_route", rclcpp::QoS(1).transient_local());
        alarm_ = create_subscription<std_msgs::msg::String>(
            "nav_alarm", rclcpp::QoS(1).transient_local(),
            [this](const std_msgs::msg::String& alarm) { stop(alarm.data); });
        retry_ =
            create_wall_timer(std::chrono::duration<double>(declare_parameter<double>("retry_s")),
                              [this] { start_when_ready(); });
    }

  private:
    /**
     * Purpose:    Nav2 and the inspection node need seconds to start, so this keeps looking.
     * Input:      none.
     * Output:     none. Starts the patrol once.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    void start_when_ready() {
        if (!drive_->action_server_is_ready() || !inspect_->service_is_ready()) {
            RCLCPP_INFO_ONCE(get_logger(), "waiting for Nav2 and the inspection node");
            return;
        }
        retry_->cancel();
        began_ = now();
        drive_next();
    }

    /**
     * Purpose:    Plans the rest of the patrol and sends the robot to the next stop.
     * Input:      none; here_ and left_.
     * Output:     none. Publishes the route and sends one goal.
     * Complexity: as best_order.
     * Hazards:    none.
     */
    void drive_next() {
        left_ = best_order(plan_, here_, left_);
        publish_route();
        const bool leaving = left_.empty();
        const Cell target = leaving ? plan_.exit : plan_.machines[left_.front()].cell;
        RCLCPP_INFO(get_logger(), "driving to %s, %zu machines left",
                    leaving ? "the exit" : plan_.machines[left_.front()].unit.c_str(),
                    left_.size());

        Drive::Goal goal;
        goal.pose = to_pose(target);
        auto options = rclcpp_action::Client<Drive>::SendGoalOptions();
        options.goal_response_callback = [this](const DriveHandle::SharedPtr& handle) {
            if (!handle) {
                RCLCPP_WARN(get_logger(), "Nav2 isn't awake yet, trying again");
                retry_->reset();
            }
        };
        options.feedback_callback = [this](const DriveHandle::SharedPtr&,
                                           const std::shared_ptr<const Drive::Feedback>& feedback) {
            const auto& spot = feedback->current_pose.pose.position;
            here_ = plan_.to_cell(spot.x, spot.y);
        };
        options.result_callback = [this, target](const DriveHandle::WrappedResult& result) {
            arrived(result.code == rclcpp_action::ResultCode::SUCCEEDED, target);
        };
        drive_->async_send_goal(goal, options);
    }

    /**
     * Purpose:    Decides what happens after a drive: inspect, skip the machine, or finish.
     * Input:      success, bool, whether Nav2 reached the goal.
     *             target, Cell of the goal.
     * Output:     none.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    A machine that can't be reached is skipped and named at the end. The rest of the
     *             route is planned again from where the robot stands.
     */
    void arrived(bool success, Cell target) {
        if (stopped_) {
            return;
        }
        if (success) {
            here_ = target;
        }
        if (left_.empty()) {
            finish(success);
            return;
        }
        const std::string unit = plan_.machines[left_.front()].unit;
        left_.erase(left_.begin());
        if (success) {
            ask_about(unit);
            return;
        }
        RCLCPP_WARN(get_logger(), "%s can't be reached, skipping it", unit.c_str());
        missed_ += " " + unit;
        // Nav2 could have failed while the robot was touching a wall cell
        here_ = plan_.is_free(here_) ? here_ : target;
        drive_next();
    }

    /**
     * Purpose:    Waits at the machine until the inspection node has an answer.
     * Input:      unit, name of the machine.
     * Output:     none. Drives on afterwards.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    If the inspection node dies here, the robot waits forever.
     */
    void ask_about(const std::string& unit) {
        auto question = std::make_shared<Inspect::Request>();
        question->unit = unit;
        inspect_->async_send_request(question,
                                     [this, unit](rclcpp::Client<Inspect>::SharedFuture answer) {
                                         ++inspected_;
                                         if (!answer.get()->trusted) {
                                             suspicious_ += " " + unit;
                                         }
                                         if (!stopped_) {
                                             drive_next();
                                         }
                                     });
    }

    /**
     * Purpose:    Ends the patrol with one line that says it all.
     * Input:      success, bool, whether the robot reached the exit.
     * Output:     none. Closes the node.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    void finish(bool success) {
        RCLCPP_INFO(get_logger(),
                    "PATROL %s: %d of %zu machines in %.0f s | suspicious:%s | not reached:%s",
                    success ? "DONE" : "ENDED BEFORE THE EXIT", inspected_, plan_.machines.size(),
                    (now() - began_).seconds(), suspicious_.empty() ? " none" : suspicious_.c_str(),
                    missed_.empty() ? " none" : missed_.c_str());
        rclcpp::shutdown();
    }

    /**
     * Purpose:    A robot that doesn't know where it is must not drive on.
     * Input:      reason, str, from the navigation monitor (step C5).
     * Output:     none. Cancels the goal; the patrol doesn't start again by itself.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    void stop(const std::string& reason) {
        if (stopped_) {
            return;
        }
        stopped_ = true;
        retry_->cancel();
        drive_->async_cancel_all_goals();
        RCLCPP_ERROR(get_logger(), "PATROL STOPPED after %d machines: %s", inspected_,
                     reason.c_str());
    }

    /**
     * Purpose:    Turns a cell into a Nav2 goal.
     * Input:      cell, Cell.
     * Output:     PoseStamped in the map frame, metres. The direction doesn't matter to Nav2 here.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    none.
     */
    geometry_msgs::msg::PoseStamped to_pose(Cell cell) const {
        geometry_msgs::msg::PoseStamped pose;
        pose.header.frame_id = "map";
        pose.header.stamp = now();
        std::tie(pose.pose.position.x, pose.pose.position.y) = plan_.to_xy(cell);
        pose.pose.orientation.w = 1.0;
        return pose;
    }

    /**
     * Purpose:    Shows the remaining stops as a line in RViz.
     * Input:      none; here_ and left_.
     * Output:     none. Publishes patrol_route.
     * Complexity: O(machines) time, O(machines) memory.
     * Hazards:    The line joins the stops directly, so it crosses walls. Nav2 shows the real path.
     */
    void publish_route() {
        nav_msgs::msg::Path route;
        route.poses.push_back(to_pose(here_));
        for (const int index : left_) {
            route.poses.push_back(to_pose(plan_.machines[index].cell));
        }
        route.poses.push_back(to_pose(plan_.exit));
        route.header = route.poses.front().header;
        route_->publish(route);
    }

    FloorPlan plan_;
    Cell here_;
    std::vector<int> left_;
    int inspected_{0};
    bool stopped_{false};
    std::string suspicious_;
    std::string missed_;
    rclcpp::Time began_;
    rclcpp_action::Client<Drive>::SharedPtr drive_;
    rclcpp::Client<Inspect>::SharedPtr inspect_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr route_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr alarm_;
    rclcpp::TimerBase::SharedPtr retry_;
};

}  // namespace patrol_drive

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<patrol_drive::PlannerNode>());
    rclcpp::shutdown();
    return 0;
}
