// Experiment 1 — Geometry-induced sinkage asymmetry during circular driving
//
// Commands the rover with ideal rigid-terrain diff-drive twist for a circle of
// radius R.  Because inner and outer wheels travel at different speeds, they
// create different sinkage on deformable terrain, causing the actual trajectory
// to drift from the commanded one.
//
// Usage:
//   ./exp1_circle_sinkage [kphi] [radius_m]
//
//   kphi     — Bekker Kphi (Pa/m^n).  Default: 8000
//   radius_m — commanded circle radius (m).  Default: 2.0
//
// Outputs:
//   data_collection/logs/exp1_kphi<kphi>_R<radius>.csv
//
// Suggested runs (vary kphi to sweep terrain softness):
//   ./exp1_circle_sinkage 2000  2.0
//   ./exp1_circle_sinkage 8000  2.0
//   ./exp1_circle_sinkage 20000 2.0
//   ./exp1_circle_sinkage 50000 2.0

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

static double BEKKER_KPHI   = 8000.0; // Pa/m^n
static double CIRCLE_RADIUS = 2.0;    // m

// Fixed Bekker / terrain params
static const double BEKKER_KC     = 0.0;
static const double BEKKER_N      = 1.0;
static const double MOHR_COHESION = 0.0;
static const double MOHR_FRICTION = 50.0;
static const double JANOSI_SHEAR  = 0.01;
static const double ELASTIC_K     = 4e7;   // must be > Kphi
static const double DAMPING_R     = 3e4;

// Mesh
static const double MESH_RESOLUTION = 0.02; // m

// Rover kinematics
static const double CMD_LINEAR_VEL = 0.2;   // m/s  body forward speed
static const double WHEEL_RADIUS   = 0.305; // m
static const double TRACK_WIDTH    = 0.56;  // m  (left-right separation)

// Simulation
static const double STEP_SIZE    = 0.001; // s
static const double LOG_INTERVAL = 0.1;   // s
static const double SIM_DURATION = 200.0; // s  safety cutoff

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
    // Parse optional CLI args
    if (argc > 1) BEKKER_KPHI   = std::stod(argv[1]);
    if (argc > 2) CIRCLE_RADIUS = std::stod(argv[2]);

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    const double lap_length = 2.0 * M_PI * CIRCLE_RADIUS;

    // Commanded angular velocity for the circle (rigid-terrain assumption)
    const double CMD_OMEGA  = CMD_LINEAR_VEL / CIRCLE_RADIUS;

    // Diff-drive wheel velocities (constant throughout the run)
    const double v_right = (CMD_LINEAR_VEL + CMD_OMEGA * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
    const double v_left  = (CMD_LINEAR_VEL - CMD_OMEGA * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;

    std::cout << "Exp1 — geometry-induced sinkage asymmetry\n"
              << "  Kphi:   " << BEKKER_KPHI << " Pa/m^n\n"
              << "  Radius: " << CIRCLE_RADIUS << " m\n"
              << "  cmd_v:  " << CMD_LINEAR_VEL << " m/s\n"
              << "  cmd_omega: " << CMD_OMEGA << " rad/s\n"
              << "  v_left:  " << v_left  << " rad/s\n"
              << "  v_right: " << v_right << " rad/s\n"
              << "  Lap length: " << lap_length << " m\n";

    // ------------------------------------------------------------------
    // Physical system  (Z-up, gravity along -Z)
    // ------------------------------------------------------------------
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    sys.SetNumThreads(4, 8, 1);
    collsys->SetNumThreads(4);
    sys.SetCollisionSystem(collsys);
    sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);

    // ------------------------------------------------------------------
    // Uniform SCM terrain
    // Terrain size gives at least 3 m margin around the circle.
    // ------------------------------------------------------------------
    const double terrain_size = 2.0 * CIRCLE_RADIUS + 8.0;
    vehicle::SCMTerrain mterrain(&sys);
    // Z-up: SCMTerrain default frame is also Z-up, no plane rotation needed.
    mterrain.Initialize(terrain_size, terrain_size, MESH_RESOLUTION);
    mterrain.SetSoilParameters(
        BEKKER_KPHI,
        BEKKER_KC,
        BEKKER_N,
        MOHR_COHESION,
        MOHR_FRICTION,
        JANOSI_SHEAR,
        ELASTIC_K,
        DAMPING_R
    );
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover — start at (R, 0) facing CCW (+y direction = heading π/2)
    // ------------------------------------------------------------------
    ChVector3d rover_start(CIRCLE_RADIUS, 0.0, 0.35);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(
        rover_start, QuatFromAngleZ(M_PI / 2.0), {});
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream fname;
    fname << std::string(getenv("HOME"))
          << "/ros2_ws/src/chrono_sim/data_collection/logs/exp1_kphi"
          << std::fixed << std::setprecision(0) << BEKKER_KPHI
          << "_R" << std::setprecision(1) << CIRCLE_RADIUS
          << ".csv";

    std::ofstream log_file(fname.str());
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << fname.str() << "\n";
        return 1;
    }

    // Wheel layout: 0=front-left(inner), 1=front-right(outer),
    //               2=rear-left(inner),  3=rear-right(outer)  [for CCW circle]
    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,"
             << "actual_linear_vel,actual_angular_vel,"
             << "cmd_linear_vel,cmd_angular_vel,"
             << "ideal_x,ideal_y,"
             << "trajectory_error,"
             << "arc_length,"
             // inner = left wheels (0,2); outer = right wheels (1,3)
             << "w0_ang_vel,w1_ang_vel,w2_ang_vel,w3_ang_vel,"
             << "w0_torque,w1_torque,w2_torque,w3_torque,"
             << "w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
             << "kphi,radius\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double arc_length   = 0.0;
    double prev_x       = rover_start.x();
    double prev_y       = rover_start.y();
    double last_log_t   = -1.0;
    int    laps_done    = 0;

    while (!g_terminate_requested.load() && sys.GetChTime() < SIM_DURATION) {
        double time = sys.GetChTime();

        // ---- rover state ----
        ChVector3d     pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();
        ChVector3d     vel = rover->m_body->GetPosDt();

        double heading          = rot.GetCardanAnglesXYZ().z();
        double actual_lin_vel   = std::sqrt(vel.x()*vel.x() + vel.y()*vel.y());
        // Z-up: yaw rate is the z-component of angular velocity in world frame
        double actual_ang_vel   = rover->m_body->GetAngVelParent().z();

        // ---- arc length ----
        double dx = pos.x() - prev_x;
        double dy = pos.y() - prev_y;
        arc_length += std::sqrt(dx*dx + dy*dy);
        prev_x = pos.x();
        prev_y = pos.y();

        // ---- ideal position ----
        // Circle centered at origin, starting at (R, 0), going CCW.
        // At arc s: angle = s/R, position = (R*cos(s/R), R*sin(s/R))
        double ideal_angle = arc_length / CIRCLE_RADIUS;
        double ideal_x     = CIRCLE_RADIUS * std::cos(ideal_angle);
        double ideal_y     = CIRCLE_RADIUS * std::sin(ideal_angle);
        double traj_error  = std::hypot(pos.x() - ideal_x, pos.y() - ideal_y);

        // ---- commands ----
        // Wheel 0,2 = left (inner for CCW);  1,3 = right (outer for CCW)
        rover->SetWheelDesiredVelocity(0, v_left);
        rover->SetWheelDesiredVelocity(1, v_right);
        rover->SetWheelDesiredVelocity(2, v_left);
        rover->SetWheelDesiredVelocity(3, v_right);


        // ---- wheel states ----
        double w_ang_vel[4], w_torque[4], w_sinkage[4];
        for (int i = 0; i < 4; i++) {
            w_ang_vel[i] = rover->m_wheel_motors[i]->GetMotorAngleDt();
            w_torque[i]  = rover->m_wheel_motors[i]->GetMotorTorque();

            // Sinkage: how far the wheel has penetrated below un-deformed surface
            double terrain_h = mterrain.GetHeight(rover->m_wheels[i]->GetPos());
            double wheel_z   = rover->m_wheels[i]->GetPos().z();
            w_sinkage[i]     = std::max(0.0, (terrain_h + WHEEL_RADIUS) - wheel_z);
        }

        // ---- log ----
        if (time - last_log_t >= LOG_INTERVAL - 1e-9) {
            last_log_t = time;

            log_file << time << ","
                     << pos.x() << "," << pos.y() << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << ","
                     << actual_lin_vel << "," << actual_ang_vel << ","
                     << CMD_LINEAR_VEL << "," << CMD_OMEGA << ","
                     << ideal_x << "," << ideal_y << ","
                     << traj_error << ","
                     << arc_length << ","
                     << w_ang_vel[0] << "," << w_ang_vel[1] << ","
                     << w_ang_vel[2] << "," << w_ang_vel[3] << ","
                     << w_torque[0] << "," << w_torque[1] << ","
                     << w_torque[2] << "," << w_torque[3] << ","
                     << w_sinkage[0] << "," << w_sinkage[1] << ","
                     << w_sinkage[2] << "," << w_sinkage[3] << ","
                     << BEKKER_KPHI << "," << CIRCLE_RADIUS << "\n";
            log_file.flush();

            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " arc=" << std::setprecision(2) << arc_length << "m"
                      << " err=" << traj_error << "m"
                      << " cmd_v=" << CMD_LINEAR_VEL << " act_v=" << actual_lin_vel
                      << " cmd_w=" << std::setprecision(3) << CMD_OMEGA
                      << " act_w=" << actual_ang_vel
                      << " inner_sink=" << std::setprecision(4) << (w_sinkage[0]+w_sinkage[2])/2.0
                      << " outer_sink=" << (w_sinkage[1]+w_sinkage[3])/2.0
                      << "\n";
        }

        // ---- lap check ----
        if (arc_length >= lap_length * (laps_done + 1)) {
            laps_done++;
            std::cout << "Lap " << laps_done << " complete at t=" << time << "s\n";
            if (laps_done >= 1) break;
        }

        sys.DoStepDynamics(STEP_SIZE);
    }

    log_file.close();
    std::cout << "Done. Log saved to: " << fname.str() << "\n";

    rclcpp::shutdown();
    return 0;
}
