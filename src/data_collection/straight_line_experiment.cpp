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
#include "sim_tools/ExperimentLogger.h"

using namespace chrono;

// =============================================================================
// Constants
// =============================================================================

// Terrain dimensions
static const double TERRAIN_LENGTH = 10.0;   // m, along x axis (rover travel direction)
static const double TERRAIN_WIDTH  = 5.0;    // m, along y axis
static const double MESH_RESOLUTION = 0.02;  // m

// Bekker Kphi values (Pa/m^n). These are the values actually simulated; an
// earlier comment said 4e6 / 2e6, which with Kc = 0 would be near-rigid and
// far outside the 5e3-5e4 range used by the other experiments.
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
// Axle offsets along body x (RoverFactory wheel positions are +/-0.40365 in x,
// +/-0.28 in y; 0.28 is the half-track, not the axle offset).
static const double FRONT_AXLE_X   = 0.40365;   // m from body center to front axle
static const double REAR_AXLE_X    = -0.40365;  // m from body center to rear axle

// Stiffness change line
static const double CHANGE_LINE_X  = 3.0;    // m, line x = 3 (parallel to y axis)

// Goal distance
static const double GOAL_X         = 6.0;    // m

// Wheel velocity command (rad/s)
static const double WHEEL_VEL      = 10.0;   // rad/s, all four wheels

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
    sim_tools::CommonArgs args = sim_tools::ParseCommonArgs(argc, argv);
    rclcpp::init(argc, argv);

    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    // ------------------------------------------------------------------
    // Create physical system
    // ------------------------------------------------------------------
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    sys.SetNumThreads(4, 1, 1);   // 4 Chrono threads (SCM ray casting); 1 collision thread: 2 parallel runs fit 8 cores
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
    // Rover starts at origin, facing positive x direction
    // ------------------------------------------------------------------
    ChVector3d rover_start(0.0, 0.0, 0.6);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(rover_start, QUNIT, {});
    rover->AddActiveDomainesAndCollisions(mterrain);
    sim_tools::CheckWheelOrder(*rover);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    sim_tools::ExperimentLogger logger("straight_line_log", args,
                                       {"vel_error_x", "stiffness_zone"});
    if (!logger.IsOpen()) return 1;

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double time              = 0.0;
    bool   stiffness_changed = false;
    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer   print_timer(1.0);
    const std::array<double, 4> wheel_cmd = {WHEEL_VEL, WHEEL_VEL, WHEEL_VEL, WHEEL_VEL};

    // Compute expected linear velocity from wheel angular velocity
    // v = omega * r
    double cmd_linear_vel = WHEEL_VEL * WHEEL_RADIUS;

    std::cout << "Starting simulation. Goal: x = " << GOAL_X << "m" << std::endl;
    std::cout << "Expected linear velocity: " << cmd_linear_vel << " m/s" << std::endl;
    std::cout << "Stiffness change line: x = " << CHANGE_LINE_X << "m" << std::endl;

    while (!g_terminate_requested.load()) {
        time = sys.GetChTime();

        // Current rover state
        sim_tools::RoverSample s = sampler.Sample();
        const ChVector3d& pos = s.pos;
        const ChVector3d& vel = s.vel;

        // Front wheel leading edge x = rover body x + FRONT_AXLE_X + R
        double front_wheel_x = pos.x() + FRONT_AXLE_X + WHEEL_RADIUS;
        // Rear axle x = rover body x + REAR_AXLE_X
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
            rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);
        }

        // Velocity error: actual x velocity vs commanded
        double vel_error_x = vel.x() - cmd_linear_vel;

        if (logger.Due(time))
            logger.Write(time, s, cmd_linear_vel, 0.0, wheel_cmd,
                         {vel_error_x, stiffness_changed ? "LOW" : "HIGH"});

        if (print_timer.Due(time))
            std::cout << "[t=" << time << "s] x=" << pos.x()
                      << " vel_x=" << vel.x()
                      << " zone=" << (stiffness_changed ? "LOW" : "HIGH") << std::endl;

        // Step simulation
        sys.DoStepDynamics(STEP_SIZE);

        // Check goal
        if (pos.x() >= GOAL_X) {
            std::cout << "Reached goal at x=" << pos.x() << " t=" << time << "s" << std::endl;
            break;
        }
    }

    std::cout << "Simulation complete. Log saved to: " << logger.Path() << std::endl;

    rclcpp::shutdown();

    return 0;
}