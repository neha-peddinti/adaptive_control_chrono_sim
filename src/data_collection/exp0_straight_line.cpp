// Experiment 0 — Straight-line driving on stiff terrain
//
// Sends a constant equal wheel velocity command to all four wheels on
// uniform, near-rigid terrain.  Serves as a sanity check that the rover
// tracks a straight line and that logged signals (velocity, torque, sinkage)
// look reasonable before running the sinkage-asymmetry experiments.
//
// Usage:
//   ./exp0_straight_line [wheel_vel_rad_s] [kphi]
//
//   wheel_vel_rad_s — commanded wheel angular velocity (rad/s). Default: 1.0
//   kphi            — Bekker Kphi (Pa/m^n).               Default: 50000
//
// Output:
//   data_collection/logs/exp0_vel<vel>_kphi<kphi>.csv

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
static const double LOG_INTERVAL    = 0.1;   // s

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
    if (argc > 1) WHEEL_VEL   = std::stod(argv[1]);
    if (argc > 2) BEKKER_KPHI = std::stod(argv[2]);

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
    sys.SetNumThreads(4, 8, 1);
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
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream fname;
    fname << std::string(getenv("HOME"))
          << "/ros2_ws/src/chrono_sim/data_collection/logs/exp0_vel"
          << std::fixed << std::setprecision(2) << WHEEL_VEL
          << "_kphi" << std::setprecision(0) << BEKKER_KPHI
          << ".csv";

    std::ofstream log_file(fname.str());
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << fname.str() << "\n";
        return 1;
    }

    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,"
             << "actual_linear_vel,"
             << "cmd_linear_vel,"
             << "w0_ang_vel,w1_ang_vel,w2_ang_vel,w3_ang_vel,"
             << "w0_torque,w1_torque,w2_torque,w3_torque,"
             << "w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
             << "wheel_vel,kphi\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double last_log_t = -1.0;

    while (!g_terminate_requested.load()) {
        double time = sys.GetChTime();

        ChVector3d     pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();
        ChVector3d     vel = rover->m_body->GetPosDt();

        double heading        = rot.GetCardanAnglesXYZ().z();
        double actual_lin_vel = std::sqrt(vel.x()*vel.x() + vel.y()*vel.y());

        // Constant equal velocity on all four wheels
        for (int i = 0; i < 4; i++)
            rover->SetWheelDesiredVelocity(i, WHEEL_VEL);

        double w_ang_vel[4], w_torque[4], w_sinkage[4];
        for (int i = 0; i < 4; i++) {
            w_ang_vel[i] = rover->m_wheel_motors[i]->GetMotorAngleDt();
            w_torque[i]  = rover->m_wheel_motors[i]->GetMotorTorque();

            double terrain_h = mterrain.GetHeight(rover->m_wheels[i]->GetPos());
            double wheel_z   = rover->m_wheels[i]->GetPos().z();
            w_sinkage[i]     = std::max(0.0, (terrain_h + WHEEL_RADIUS) - wheel_z);
        }

        if (time - last_log_t >= LOG_INTERVAL - 1e-9) {
            last_log_t = time;

            log_file << time << ","
                     << pos.x() << "," << pos.y() << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << ","
                     << actual_lin_vel << ","
                     << cmd_linear_vel << ","
                     << w_ang_vel[0] << "," << w_ang_vel[1] << ","
                     << w_ang_vel[2] << "," << w_ang_vel[3] << ","
                     << w_torque[0] << "," << w_torque[1] << ","
                     << w_torque[2] << "," << w_torque[3] << ","
                     << w_sinkage[0] << "," << w_sinkage[1] << ","
                     << w_sinkage[2] << "," << w_sinkage[3] << ","
                     << WHEEL_VEL << "," << BEKKER_KPHI << "\n";
            log_file.flush();

            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " x=" << std::setprecision(2) << pos.x()
                      << " y=" << pos.y()
                      << " cmd_v=" << cmd_linear_vel
                      << " act_v=" << actual_lin_vel
                      << " sinkage=" << std::setprecision(4) << w_sinkage[0]
                      << "\n";
        }

        if (pos.x() >= GOAL_DISTANCE) {
            std::cout << "Reached goal at x=" << pos.x() << " t=" << time << "s\n";
            break;
        }

        sys.DoStepDynamics(STEP_SIZE);
    }

    log_file.close();
    std::cout << "Done. Log saved to: " << fname.str() << "\n";

    rclcpp::shutdown();
    return 0;
}
