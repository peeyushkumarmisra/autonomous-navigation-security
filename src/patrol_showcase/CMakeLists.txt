# CMakeLists.txt: installs the Python package, its node, the launch files and the settings.
cmake_minimum_required(VERSION 3.22)
project(patrol_showcase NONE)

# --- Dependencies ---
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# --- Python package and programs ---
ament_python_install_package(${PROJECT_NAME})
install(PROGRAMS ${PROJECT_NAME}/inspect_node.py ${PROJECT_NAME}/grade_visits.py
        DESTINATION lib/${PROJECT_NAME})

# --- Launch files and settings ---
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
