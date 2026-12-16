# CMakeLists.txt: builds the C++ nodes: the patrol planner, the trickster and the nav monitor.
cmake_minimum_required(VERSION 3.22)
project(patrol_drive CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(patrol_interfaces REQUIRED)
find_package(yaml-cpp REQUIRED)

# --- Libraries: plain C++, no ROS, so they can be tested alone ---
add_library(patrol_route STATIC src/floor_plan.cpp src/route.cpp)
target_include_directories(patrol_route PUBLIC include)
target_link_libraries(patrol_route PUBLIC yaml-cpp::yaml-cpp)
add_library(patrol_sensors STATIC src/sensor_fakes.cpp src/sensor_watch.cpp)
target_include_directories(patrol_sensors PUBLIC include)

# --- Nodes ---
add_executable(planner_node src/planner_node.cpp)
target_link_libraries(planner_node patrol_route)
ament_target_dependencies(planner_node rclcpp rclcpp_action nav2_msgs nav_msgs geometry_msgs
                          std_msgs patrol_interfaces)

add_executable(trickster_node src/trickster_node.cpp)
target_link_libraries(trickster_node patrol_sensors)
ament_target_dependencies(trickster_node rclcpp nav_msgs sensor_msgs geometry_msgs)

add_executable(monitor_node src/monitor_node.cpp)
target_link_libraries(monitor_node patrol_sensors)
ament_target_dependencies(monitor_node rclcpp nav_msgs sensor_msgs geometry_msgs std_msgs)

install(TARGETS planner_node trickster_node monitor_node DESTINATION lib/${PROJECT_NAME})

# --- Tests ---
if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(route_test src/route_test.cpp)
    target_link_libraries(route_test patrol_route)
    ament_add_gtest(sensor_test src/sensor_test.cpp)
    target_link_libraries(sensor_test patrol_sensors)
endif()

ament_package()
