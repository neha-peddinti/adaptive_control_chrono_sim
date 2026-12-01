cmake_minimum_required(VERSION 3.18)
cmake_policy(SET CMP0091 NEW)
project(adaptive_control_chrono_sim)

# Chrono says it's important to use the same CXX standard as what it was built on
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Add these directories to the search path which are needed to find the package files
list(APPEND CMAKE_PREFIX_PATH "/usr/local/lib/cmake/Chrono")

# Find all the packages, for Chrono this includes the 4 submodules we build
find_package(Chrono
             COMPONENTS Irrlicht Vehicle Parsers Ros
             CONFIG
             REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# "sim tools" library: all the custom class files
# neha-adaptive-control branch: all sources in src/sim_tools
# (GroundStiffness.h is header-only, so it has no .cpp here)
add_library(sim_tools SHARED
  src/sim_tools/Rover.cpp
  src/sim_tools/ROSRover.cpp
  src/sim_tools/RoverFactory.cpp
  src/sim_tools/PIDController.cpp
  src/sim_tools/Truss.cpp
  src/sim_tools/KDTree.cpp
  src/sim_tools/VariableSoilParams.cpp)

target_include_directories(sim_tools
  PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# Chrono imported targets carry their own include paths (Chrono, Bullet, Eigen, yaml-cpp, Irrlicht).
# Plain (keyword-less) signature to match ament_target_dependencies; still propagates to executables.
target_link_libraries(sim_tools ${CHRONO_TARGETS} Eigen3::Eigen)
ament_target_dependencies(sim_tools rclcpp std_msgs std_srvs geometry_msgs tf2_ros)
target_compile_definitions(sim_tools PUBLIC "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"")

# sim_tools is installed in ros2_ws/install/chrono_sim/lib as a .so file.
# This is why it is necessary to source the workspace before running the executables.
set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
install(TARGETS sim_tools DESTINATION lib)

# One macro for all three source folders: examples, active_development, experiments
macro(add_chrono_sim_executable target folder)
  add_executable(${target} src/${folder}/${target}.cpp)
  target_link_libraries(${target} sim_tools ${CHRONO_TARGETS} Eigen3::Eigen)
  ament_target_dependencies(${target} rclcpp std_msgs std_srvs geometry_msgs tf2_ros)
  target_compile_definitions(${target} PUBLIC "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"")
  install(TARGETS ${target} DESTINATION lib/${PROJECT_NAME})
endmacro()

macro(add_example_executable_file target)
  add_chrono_sim_executable(${target} examples)
endmacro()

macro(add_active_dev_executable_file target)
  add_chrono_sim_executable(${target} active_development)
endmacro()

macro(add_experiment_executable_file target)
  add_chrono_sim_executable(${target} experiments)
endmacro()

macro(add_data_collection_executable_file target)
  add_chrono_sim_executable(${target} data_collection)
endmacro()

macro(add_baseline_executable_file target)
  add_chrono_sim_executable(${target} baselines)
endmacro()


# --- examples ---
add_example_executable_file(rover_example)
add_example_executable_file(variable_stiffness_example)
#add_example_executable_file(reactive_planner_example)
#add_example_executable_file(spirit_example)   # needs Spirit, not on this branch

# --- data_collection (rover experiments) ---
add_data_collection_executable_file(exp0_straight_line)
add_data_collection_executable_file(exp1_circle_sinkage)
add_data_collection_executable_file(exp2_sinkage_vs_kphi)
add_data_collection_executable_file(exp3_alternating_stiffness)
add_data_collection_executable_file(exp3_alternating_stiffness_curve)
add_data_collection_executable_file(exp4_concentric_stiffness)
add_data_collection_executable_file(straight_line_experiment)
add_data_collection_executable_file(circle_experiment)

# --- baselines (headless lockstep sim driven by the Python baselines/ package) ---
add_baseline_executable_file(baseline_sim)

# This is a ROS2 CMakeLists.txt required line
ament_package()
