// Experiment 0 — Straight-line driving on stiff terrain
//
// Sends a constant equal wheel velocity command to all four wheels on
// uniform, near-rigid terrain.  Serves as a sanity check that the rover
// tracks a straight line and that logged signals (velocity, torque, sinkage)
// look reasonable before running the sinkage-asymmetry experiments.
//
// Usage:
//   ./exp0_straight_line [wheel_vel_rad_s] [kphi] [--run-id ID] [--estimator NAME] [--log-hz HZ]
//
//   wheel_vel_rad_s — commanded wheel angular velocity (rad/s). Default: 1.0
//   kphi            — Bekker Kphi (Pa/m^n).               Default: 50000
//
// Output (base columns: see sim_tools/ExperimentLogger.h):
//   data_collection/logs/exp0_vel<vel>_kphi<kphi>[_<run_id>].csv

// Chrono
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

// ROS
#include "rclcpp/rclcpp.hpp"

// Standard
#include <cstdlib>
#include <cmath>
#include <csignal>
#include <atomic>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/ExperimentLogger.h"

using namespace chrono;

// =============================================================================
// Defaults (overridable via CLI)
// =============================================================================

static double WHEEL_VEL  = 1.0;     // rad/s
static double BEKKER_KPHI = 50000.0; // Pa/m^n  (stiff — near rigid)

// Fixed Bekker / terrain params
static const double BEKKER_KC     = 0.0;
static const double BEKKER_N      = 1.1;
static const double MOHR_COHESION = 0.0;
static const double MOHR_FRICTION = 30.0;
static const double JANOSI_SHEAR  = 0.01;
static const double ELASTIC_K     = 4e7;
static const double DAMPING_R     = 3e4;

static const double MESH_RESOLUTION = 0.02; // m
static const double TERRAIN_LENGTH  = 20.0; // m  (travel direction)
static const double TERRAIN_WIDTH   = 5.0;  // m

static const double WHEEL_RADIUS    = 0.305; // m
static const double GOAL_DISTANCE   = 8.0;   // m  stop when rover travels this far

static const double STEP_SIZE       = 0.001; // s

// =============================================================================
// Signal handler
// =============================================================================

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char* argv[]) {
    sim_tools::CommonArgs args = sim_tools::ParseCommonArgs(argc, argv);
    if (args.positional.size() > 0) WHEEL_VEL   = std::stod(args.positional[0]);
    if (args.positional.size() > 1) BEKKER_KPHI = std::stod(args.positional[1]);

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    const double cmd_linear_vel = WHEEL_VEL * WHEEL_RADIUS;

    std::cout << "Exp0 — straight-line on stiff terrain\n"
              << "  Wheel vel:  " << WHEEL_VEL << " rad/s\n"
              << "  Linear vel: " << cmd_linear_vel << " m/s\n"
              << "  Kphi:       " << BEKKER_KPHI << " Pa/m^n\n"
              << "  Stop at:    " << GOAL_DISTANCE << " m\n";

    // ------------------------------------------------------------------
    // Physical system  (Z-up)
    // ------------------------------------------------------------------
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    sys.SetNumThreads(4, 1, 1);   // 4 Chrono threads (SCM ray casting); 1 collision thread: 2 parallel runs fit 8 cores
    collsys->SetNumThreads(4);
    sys.SetCollisionSystem(collsys);
    sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);

    // ------------------------------------------------------------------
    // Uniform stiff terrain
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(TERRAIN_LENGTH, TERRAIN_WIDTH, MESH_RESOLUTION);
    mterrain.SetSoilParameters(
        BEKKER_KPHI, BEKKER_KC, BEKKER_N,
        MOHR_COHESION, MOHR_FRICTION, JANOSI_SHEAR,
        ELASTIC_K, DAMPING_R
    );
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover — starts at origin, facing +x (default orientation)
    // ------------------------------------------------------------------
    ChVector3d rover_start(0.0, 0.0, 0.35);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(rover_start, QUNIT, {});
    rover->AddActiveDomainesAndCollisions(mterrain);
    sim_tools::CheckWheelOrder(*rover);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream stem;
    stem << "exp0_vel" << std::fixed << std::setprecision(2) << WHEEL_VEL
         << "_kphi" << std::setprecision(0) << BEKKER_KPHI;

    sim_tools::ExperimentLogger logger(stem.str(), args, {"wheel_vel", "kphi"});
    if (!logger.IsOpen()) return 1;

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer   print_timer(1.0);
    const std::array<double, 4> wheel_cmd = {WHEEL_VEL, WHEEL_VEL, WHEEL_VEL, WHEEL_VEL};

    while (!g_terminate_requested.load()) {
        double time = sys.GetChTime();
        sim_tools::RoverSample s = sampler.Sample();

        // Constant equal velocity on all four wheels
        for (int i = 0; i < 4; i++)
            rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        if (logger.Due(time))
            logger.Write(time, s, cmd_linear_vel, 0.0, wheel_cmd,
                         {WHEEL_VEL, BEKKER_KPHI});

        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " x=" << std::setprecision(2) << s.pos.x()
                      << " y=" << s.pos.y()
                      << " cmd_v=" << cmd_linear_vel
                      << " act_v=" << s.speed
                      << " sinkage=" << std::setprecision(4) << s.wheel_sinkage[0]
                      << "\n";

        if (s.pos.x() >= GOAL_DISTANCE) {
            std::cout << "Reached goal at x=" << s.pos.x() << " t=" << time << "s\n";
            break;
        }

        sys.DoStepDynamics(STEP_SIZE);
    }

    std::cout << "Done. Log saved to: " << logger.Path() << "\n";

    rclcpp::shutdown();
    return 0;
}
