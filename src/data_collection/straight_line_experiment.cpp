// Chrono Packages
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

// Standard Packages
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <csignal>
#include <atomic>
#include <chrono>
#include "rclcpp/rclcpp.hpp"

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/VariableSoilParams.h"

using namespace chrono;

// =============================================================================
// Constants
// =============================================================================

// Terrain dimensions
static const double TERRAIN_LENGTH = 10.0;   // m, along y axis (rover travel direction)
static const double TERRAIN_WIDTH  = 5.0;    // m, along x axis
static const double MESH_RESOLUTION = 0.02;  // m

// Stiffness values (N/m^3, i.e. Pa/m^2)
// 4 N/cm^3 = 4e6 N/m^3
// 2 N/cm^3 = 2e6 N/m^3
static const double STIFFNESS_HIGH = 4e3;
static const double STIFFNESS_LOW  = 2e3;

// Other Bekker parameters (fixed)
static const double BEKKER_KC      = 0.0;
static const double BEKKER_N       = 1.1;
static const double MOHR_COHESION  = 0.0;
static const double MOHR_FRICTION  = 30.0;
static const double JANOSI_SHEAR   = 0.01;
static const double ELASTIC_K      = 4e9;
static const double DAMPING_R      = 3e4;

// Rover geometry
static const double WHEEL_RADIUS   = 0.305;  // m
static const double FRONT_AXLE_X   = 0.28;   // m from body center to front axle (y direction)
static const double REAR_AXLE_X    = -0.28;  // m from body center to rear axle (y direction)

// Stiffness change line
static const double CHANGE_LINE_X  = 3.0;    // m, imaginary line in y direction

// Goal distance
static const double GOAL_X         = 6.0;    // m

// Wheel velocity command (rad/s)
static const double WHEEL_VEL      = 10.0;   // rad/s, all four wheels

// Logging
static const double LOG_INTERVAL   = 0.1;    // s

// Simulation
static const double STEP_SIZE      = 0.001;  // s

// =============================================================================
// Variable soil parameters callback
// =============================================================================

// Custom soil callback that switches stiffness based on y position
class StiffnessChangeCallback : public vehicle::SCMTerrain::SoilParametersCallback {
public:
    StiffnessChangeCallback() : m_stiffness_changed(false) {}

    void TriggerChange() {
        m_stiffness_changed = true;
        std::cout << "[Terrain] Stiffness changed to LOW behind x=3m" << std::endl;
    }

    virtual void Set(const ChVector3d& loc,
                     double& Bekker_Kphi,
                     double& Bekker_Kc,
                     double& Bekker_n,
                     double& Mohr_cohesion,
                     double& Mohr_friction,
                     double& Janosi_shear,
                     double& elastic_K,
                     double& damping_R) override {

        // If stiffness has been triggered and this node is behind the line, use low stiffness
        if (m_stiffness_changed && loc.x() < CHANGE_LINE_X) {
            Bekker_Kphi = STIFFNESS_LOW;
        } else {
            Bekker_Kphi = STIFFNESS_HIGH;
        }

        Bekker_Kc     = BEKKER_KC;
        Bekker_n      = BEKKER_N;
        Mohr_cohesion = MOHR_COHESION;
        Mohr_friction = MOHR_FRICTION;
        Janosi_shear  = JANOSI_SHEAR;
        elastic_K     = ELASTIC_K;
        damping_R     = DAMPING_R;
    }

private:
    bool m_stiffness_changed;
};

// =============================================================================
// Signal handler
// =============================================================================

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) {
        g_terminate_requested.store(true);
    }
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);

    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    // ------------------------------------------------------------------
    // Create physical system
    // ------------------------------------------------------------------
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    sys.SetNumThreads(4, 8, 1);
    collsys->SetNumThreads(4);
    sys.SetCollisionSystem(collsys);
    sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);

    // ------------------------------------------------------------------
    // Create SCM terrain
    // Note: terrain uses Z-up ISO frame by default. Our sim is also Z-up
    // so no plane rotation needed here.
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(TERRAIN_LENGTH, TERRAIN_WIDTH, MESH_RESOLUTION);

    // Register soil callback
    auto soil_callback = chrono_types::make_shared<StiffnessChangeCallback>();
    mterrain.RegisterSoilParametersCallback(soil_callback);

    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Create rover
    // Rover starts at origin, facing positive y direction
    // ------------------------------------------------------------------
    ChVector3d rover_start(0.0, 0.0, 0.6);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(rover_start, QUNIT, {});
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::string output_path = std::string(getenv("HOME")) +
        "/ros2_ws/src/chrono_sim/data_collection/logs/straight_line_log.csv";
    std::ofstream log_file(output_path);
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << output_path << std::endl;
        return 1;
    }

    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,vel_z,"
             << "cmd_vel_x,"
             << "vel_error_x,"
             << "wheel0_ang_vel,wheel1_ang_vel,wheel2_ang_vel,wheel3_ang_vel,"
             << "wheel0_torque,wheel1_torque,wheel2_torque,wheel3_torque,"
             << "wheel0_sinkage,wheel1_sinkage,wheel2_sinkage,wheel3_sinkage,"
             << "stiffness_zone\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double time           = 0.0;
    double last_log_time  = -1.0;
    bool   stiffness_changed = false;

    // Compute expected linear velocity from wheel angular velocity
    // v = omega * r
    double cmd_linear_vel = WHEEL_VEL * WHEEL_RADIUS;

    std::cout << "Starting simulation. Goal: x = " << GOAL_X << "m" << std::endl;
    std::cout << "Expected linear velocity: " << cmd_linear_vel << " m/s" << std::endl;
    std::cout << "Stiffness change line: x = " << CHANGE_LINE_X << "m" << std::endl;

    while (!g_terminate_requested.load()) {
        time = sys.GetChTime();

        // Current rover state
        ChVector3d    pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();
        ChVector3d    vel = rover->m_body->GetPosDt();

        // Heading: extract yaw from quaternion
        ChVector3d euler = rot.GetCardanAnglesXYZ();
        double heading = euler.z();

        // Front wheel x position = rover body x + FRONT_AXLE_X
        double front_wheel_x = pos.x() + FRONT_AXLE_X + WHEEL_RADIUS;
        // Rear wheel y position = rover body y + REAR_AXLE_X
        double rear_wheel_x  = pos.x() + REAR_AXLE_X;

        // Trigger stiffness change when front wheels have fully crossed the line
        // i.e. front wheel leading edge is past 3m
        if (!stiffness_changed && front_wheel_x >= CHANGE_LINE_X) {
            soil_callback->TriggerChange();
            stiffness_changed = true;
            std::cout << "[t=" << time << "s] Front wheels crossed line at x="
                      << front_wheel_x << "m. Rear wheels at x=" << rear_wheel_x << "m" << std::endl;
        }

        // Command all four wheels at constant velocity
        for (int i = 0; i < 4; i++) {
            rover->SetWheelDesiredVelocity(i, WHEEL_VEL);
        }

        // Get wheel states
        std::vector<double> wheel_ang_vel(4), wheel_torque(4);
        for (int i = 0; i < 4; i++) {
            wheel_ang_vel[i] = rover->m_wheel_motors[i]->GetMotorAngleDt();
            wheel_torque[i]  = rover->m_wheel_motors[i]->GetMotorTorque();
        }

        // Approximate sinkage per wheel: query terrain height at wheel position
        // Wheel positions in world frame
        std::vector<double> wheel_sinkage(4, 0.0);
        std::vector<ChVector3d> wheel_world_pos(4);
        for (int i = 0; i < 4; i++) {
            wheel_world_pos[i] = rover->m_wheels[i]->GetPos();
            // Sinkage = wheel center height - terrain height - wheel radius
            double terrain_h = mterrain.GetHeight(wheel_world_pos[i]);
            double wheel_h   = wheel_world_pos[i].z();
            wheel_sinkage[i] = std::max(0.0, (terrain_h + WHEEL_RADIUS) - wheel_h);
        }

        // Velocity error: actual x velocity vs commanded
        double vel_error_x = vel.x() - cmd_linear_vel;

        // Log at LOG_INTERVAL
        if (time - last_log_time >= LOG_INTERVAL - 1e-9) {
            last_log_time = time;

            log_file << time << ","
                     << pos.x() << "," << pos.x() << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.x() << "," << vel.z() << ","
                     << cmd_linear_vel << ","
                     << vel_error_x << ","
                     << wheel_ang_vel[0] << "," << wheel_ang_vel[1] << ","
                     << wheel_ang_vel[2] << "," << wheel_ang_vel[3] << ","
                     << wheel_torque[0] << "," << wheel_torque[1] << ","
                     << wheel_torque[2] << "," << wheel_torque[3] << ","
                     << wheel_sinkage[0] << "," << wheel_sinkage[1] << ","
                     << wheel_sinkage[2] << "," << wheel_sinkage[3] << ","
                     << (stiffness_changed ? "LOW" : "HIGH") << "\n";
            log_file.flush();

            std::cout << "[t=" << time << "s] x=" << pos.x()
                      << " vel_x=" << vel.x()
                      << " zone=" << (stiffness_changed ? "LOW" : "HIGH") << std::endl;
        }

        // Step simulation
        sys.DoStepDynamics(STEP_SIZE);

        // Check goal
        if (pos.x() >= GOAL_X) {
            std::cout << "Reached goal at x=" << pos.x() << " t=" << time << "s" << std::endl;
            break;
        }
    }

    log_file.close();
    std::cout << "Simulation complete. Log saved to: " << output_path << std::endl;

    rclcpp::shutdown();

    return 0;
}