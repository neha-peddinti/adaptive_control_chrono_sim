cmake_minimum_required(VERSION 3.22)
cmake_policy(SET CMP0091 NEW)
project(adaptive_control_chrono_sim)

# Package root used by sim_tools/Paths.h for meshes, maps and logs
# (overridable at runtime with the CHRONO_SIM_PKG_DIR environment variable).
add_compile_definitions(CHRONO_SIM_PKG_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

#Add these directories to the search path which are needed find the package files
LIST(APPEND CMAKE_PREFIX_PATH "${CMAKE_INSTALL_PREFIX}/../Chrono/lib")
LIST(APPEND CMAKE_PREFIX_PATH "$ENV{HOME}/chrono_workspace/lib/urdf/CMake")
LIST(APPEND CMAKE_PREFIX_PATH "/usr/local/lib/cmake/Chrono")

#Find all the packages, for Chrono this includes the 4 submodules we build
find_package(Chrono
	     COMPONENTS Irrlicht Vehicle Parsers Ros
             CONFIG
	     REQUIRED)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

#Chrono says it's important to use the same CXX standard as what it was built on
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

#These lines create and include a "sim tools" library which is all the custom class files we built.
include_directories(${CHRONO_INCLUDE_DIRS})
include_directories(include
	${rclcpp_INCLUDE_DIRS}
	${std_msgs_INCLUDE_DIRS}
	${geometry_msgs_INCLUDE_DIRS}
	${std_srvs_INCLUDE_DIRS}
)

add_library(sim_tools SHARED
src/sim_tools/PIDController.cpp
src/sim_tools/Rover.cpp
src/sim_tools/ROSRover.cpp
src/sim_tools/VariableSoilParams.cpp
src/sim_tools/KDTree.cpp
src/sim_tools/Truss.cpp
src/sim_tools/RoverFactory.cpp)

target_include_directories(sim_tools
    PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(sim_tools ${CHRONO_TARGETS})
ament_target_dependencies(sim_tools rclcpp std_msgs std_srvs geometry_msgs tf2_ros)

#sim_tools is installed in <workspace>/install/adaptive_control_chrono_sim/lib as a .so file. This is why it is necessary to source the workspace before running the exectuables.
set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")
install(TARGETS
	sim_tools
	DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)

macro(add_example_executable_file target)
  add_executable(${target} src/examples/${target}.cpp)
  ament_target_dependencies(${target} rclcpp std_msgs std_srvs tf2_ros)
  install(TARGETS
  ${target}
  DESTINATION $ENV{HOME}/chrono_workspace/src/adaptive_control_chrono_sim/bin)
  target_compile_definitions(${target} PUBLIC "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"") 
  target_compile_options(${target} PUBLIC ${CHRONO_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${CHRONO_LINKER_FLAGS})
  target_link_libraries(${target} sim_tools ${CHRONO_TARGETS})
endmacro(add_example_executable_file target)

macro(add_active_dev_executable_file target)
  add_executable(${target} src/active_development/${target}.cpp)
  ament_target_dependencies(${target} rclcpp std_msgs std_srvs tf2_ros)
  install(TARGETS
	${target}
	DESTINATION $ENV{HOME}/chrono_workspace/src/adaptive_control_chrono_sim/bin)
  target_compile_definitions(${target} PUBLIC "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"") 
  target_compile_options(${target} PUBLIC ${CHRONO_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${CHRONO_LINKER_FLAGS})
  target_link_libraries(${target} sim_tools ${CHRONO_TARGETS})
endmacro(add_active_dev_executable_file target)

macro(add_experiment_executable_file target)
  add_executable(${target} src/experiments/${target}.cpp)
  ament_target_dependencies(${target} rclcpp std_msgs std_srvs tf2_ros)
  install(TARGETS
	${target}
	DESTINATION $ENV{HOME}/chrono_workspace/src/adaptive_control_chrono_sim/bin)
  target_compile_definitions(${target} PUBLIC "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"") 
  target_compile_options(${target} PUBLIC ${CHRONO_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${CHRONO_LINKER_FLAGS})
  target_link_libraries(${target} sim_tools ${CHRONO_TARGETS})
endmacro(add_experiment_executable_file target)

macro(add_data_collection_executable_file target)
  add_executable(${target} src/data_collection/${target}.cpp)
  ament_target_dependencies(${target} rclcpp std_msgs std_srvs tf2_ros)
  install(TARGETS
	${target}
	DESTINATION $ENV{HOME}/chrono_workspace/src/adaptive_control_chrono_sim/bin)
  target_compile_definitions(${target} PUBLIC "CHRONO_DATA_DIR=\"${CHRONO_DATA_DIR}\"") 
  target_compile_options(${target} PUBLIC ${CHRONO_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${CHRONO_LINKER_FLAGS})
  target_link_libraries(${target} sim_tools ${CHRONO_TARGETS})
endmacro(add_data_collection_executable_file target)

add_data_collection_executable_file(straight_line_experiment)
add_data_collection_executable_file(circle_experiment)
add_data_collection_executable_file(exp0_straight_line)
add_data_collection_executable_file(exp1_circle_sinkage)
add_data_collection_executable_file(exp2_sinkage_vs_kphi)
add_data_collection_executable_file(exp3_alternating_stiffness)
add_data_collection_executable_file(exp3_alternating_stiffness_curve)
add_data_collection_executable_file(exp4_concentric_stiffness)
add_data_collection_executable_file(exp5_random_excitation)
add_data_collection_executable_file(exp6_map_trajectories)
add_data_collection_executable_file(exp7_shape_paths)
add_experiment_executable_file(exp8_mpc_shapes)
target_compile_options(exp8_mpc_shapes PRIVATE -O3)   # MPC rollouts are the bottleneck
add_experiment_executable_file(exp9_mpc_corrector)
target_compile_options(exp9_mpc_corrector PRIVATE -O3)

add_example_executable_file(reactive_planner_example)

#This is a ROS2 CMakeLists.txt required line
ament_package()
