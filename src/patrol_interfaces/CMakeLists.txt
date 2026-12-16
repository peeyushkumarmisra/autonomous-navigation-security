# CMakeLists.txt: turns Inspect.srv into code for the C++ and the Python nodes.
cmake_minimum_required(VERSION 3.22)
project(patrol_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME} "srv/Inspect.srv")

ament_package()
