// Experiment 2 — Sinkage asymmetry vs soil softness
//
// The rover starts at the origin facing +Y.  A reactive path planner steers it
// to a goal point on the -X axis, forcing a sustained left turn.  During the
// turn, outer (right) wheels travel a longer arc than inner (left) wheels, so
// they sink more.  This experiment sweeps Kphi to separate geometry-induced
// asymmetry (fixed) from terrain-softness-induced asymmetry (Kphi-dependent).
//
// Usage:
//   ./exp2_sinkage_vs_kphi [kphi]
//
//   kphi — Bekker Kphi (Pa/m^n).  Default: 8000
//
// Outputs:
//   data_collection/logs/exp2_kphi<kphi>.csv
//
// Suggested runs (for varied terrain stiffness):
//   ./exp2_sinkage_vs_kphi 2000
//   ./exp2_sinkage_vs_kphi 5000
//   ./exp2_sinkage_vs_kphi 8000
//   ./exp2_sinkage_vs_kphi 20000
//   ./exp2_sinkage_vs_kphi 50000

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

static double BEKKER_KPHI = 8000.0; // Pa/m^n

// Fixed Bekker / terrain params
static const double BEKKER_KC     = 0.0;
static const double BEKKER_N      = 1.0;
static const double MOHR_COHESION = 0.0;
static const double MOHR_FRICTION = 30.0;
static const double JANOSI_SHEAR  = 0.01;
static const double ELASTIC_K     = 4e7;
static const double DAMPING_R     = 3e4;

// Mesh
static const double MESH_RESOLUTION = 0.02; // m

// Start pose: origin, facing +Y
static const double START_X       = 0.0;
static const double START_Y       = 0.0;
static const double START_HEADING = M_PI / 2.0; // rad, facing +Y

// Goal: on the negative X axis
static const double GOAL_X        = -3.0;
static const double GOAL_Y        =  0.0;

// Reactive planner
static const double LOOKAHEAD_RADIUS = 1.0;  // m
static const double GOAL_TOLERANCE   = 0.15; // m

// Rover kinematics
static const double CMD_LINEAR_VEL  = 0.2;   // m/s
static const double MAX_STEER_OMEGA = 1.0;   // rad/s
static const double WHEEL_RADIUS    = 0.305; // m
static const double TRACK_WIDTH     = 0.56;  // m

// Simulation
static const double STEP_SIZE    = 0.001; // s
static const double LOG_INTERVAL = 0.1;   // s
static const double SIM_DURATION = 120.0; // s safety cutoff

// =============================================================================
// Signal handler
// =============================================================================

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

// =============================================================================
// Reactive planner helpers
// =============================================================================

// Project goal onto the lookahead circle.
// If the goal is already within the circle, return the goal itself.
std::pair<double, double> LocalTarget(double px, double py,
                                      double gx, double gy,
                                      double lookahead) {
    double dx   = gx - px;
    double dy   = gy - py;
    double dist = std::sqrt(dx * dx + dy * dy);
    if (dist <= lookahead) return {gx, gy};
    double angle = std::atan2(dy, dx);
    return {px + lookahead * std::cos(angle),
            py + lookahead * std::sin(angle)};
}

// Pure pursuit: kappa = 2*sin(alpha)/L, omega = v*kappa
// alpha is the bearing to the local target expressed in the rover frame.
double PurePursuitOmega(double px, double py, double heading,
                        double tx, double ty,
                        double v, double L) {
    double dx    = tx - px;
    double dy    = ty - py;
    double alpha = std::atan2(dy, dx) - heading;
    while (alpha >  M_PI) alpha -= 2.0 * M_PI;
    while (alpha < -M_PI) alpha += 2.0 * M_PI;
    return v * (2.0 * std::sin(alpha) / L);
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char* argv[]) {
    if (argc > 1) BEKKER_KPHI = std::stod(argv[1]);

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    std::cout << "Exp2 — sinkage asymmetry vs soil softness\n"
              << "  Kphi:  " << BEKKER_KPHI << " Pa/m^n\n"
              << "  Start: (" << START_X << ", " << START_Y
              << ")  heading=" << START_HEADING << " rad (+Y)\n"
              << "  Goal:  (" << GOAL_X << ", " << GOAL_Y << ")\n";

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
    // Uniform SCM terrain — large enough to cover start→goal with margin
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(14.0, 10.0, MESH_RESOLUTION);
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
    // Rover — start at origin facing +Y
    // ------------------------------------------------------------------
    ChVector3d rover_start(START_X, START_Y, 0.35);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(
        rover_start, QuatFromAngleZ(START_HEADING), {});
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream fname;
    fname << std::string(getenv("HOME"))
          << "/ros2_ws/src/chrono_sim/data_collection/logs/exp2_kphi"
          << std::fixed << std::setprecision(0) << BEKKER_KPHI
          << ".csv";

    std::ofstream log_file(fname.str());
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << fname.str() << "\n";
        return 1;
    }

    // Wheel layout: 0=front-left, 1=front-right, 2=rear-left, 3=rear-right
    // For a left turn (toward -X from +Y heading):
    //   inner wheels = left (0, 2), outer wheels = right (1, 3)
    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,"
             << "actual_linear_vel,actual_angular_vel,"
             << "cmd_linear_vel,cmd_angular_vel,"
             << "dist_to_goal,"
             << "local_target_x,local_target_y,"
             << "w0_ang_vel,w1_ang_vel,w2_ang_vel,w3_ang_vel,"
             << "w0_torque,w1_torque,w2_torque,w3_torque,"
             << "w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
             << "left_avg_sinkage,right_avg_sinkage,sinkage_asymmetry,"
             << "kphi\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double last_log_t  = -1.0;
    bool   goal_reached = false;

    while (!g_terminate_requested.load() && sys.GetChTime() < SIM_DURATION) {
        double time = sys.GetChTime();

        // ---- rover state ----
        ChVector3d     pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();
        ChVector3d     vel = rover->m_body->GetPosDt();

        double px      = pos.x();
        double py      = pos.y();
        double heading = rot.GetCardanAnglesXYZ().z();

        double actual_lin_vel = std::sqrt(vel.x()*vel.x() + vel.y()*vel.y());
        double actual_ang_vel = rover->m_body->GetAngVelParent().z();

        // ---- distance to goal ----
        double dist_to_goal = std::hypot(px - GOAL_X, py - GOAL_Y);

        if (!goal_reached && dist_to_goal < GOAL_TOLERANCE) {
            goal_reached = true;
            std::cout << "[t=" << time << "s] Goal reached! dist="
                      << dist_to_goal << "m\n";
        }

        // ---- commands ----
        double cmd_v     = CMD_LINEAR_VEL;
        double cmd_omega = 0.0;
        double tx        = GOAL_X;
        double ty        = GOAL_Y;

        if (goal_reached) {
            cmd_v = 0.0;
        } else {
            // 1. Project goal onto lookahead circle
            auto [ltx, lty] = LocalTarget(px, py, GOAL_X, GOAL_Y,
                                          LOOKAHEAD_RADIUS);
            tx = ltx;
            ty = lty;

            // 2. Pure pursuit angular velocity
            cmd_omega = PurePursuitOmega(px, py, heading,
                                         tx, ty, cmd_v, LOOKAHEAD_RADIUS);
            cmd_omega = std::max(-MAX_STEER_OMEGA,
                                  std::min(MAX_STEER_OMEGA, cmd_omega));
        }

        // 3. Diff-drive kinematics
        double v_right = (cmd_v + cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd_v - cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;

        // Wheel order: 0=front-left, 1=front-right, 2=rear-left, 3=rear-right
        rover->SetWheelDesiredVelocity(0, v_left);
        rover->SetWheelDesiredVelocity(1, v_right);
        rover->SetWheelDesiredVelocity(2, v_left);
        rover->SetWheelDesiredVelocity(3, v_right);

        // ---- wheel states ----
        double w_ang_vel[4], w_torque[4], w_sinkage[4];
        for (int i = 0; i < 4; i++) {
            w_ang_vel[i] = rover->m_wheel_motors[i]->GetMotorAngleDt();
            w_torque[i]  = rover->m_wheel_motors[i]->GetMotorTorque();

            double terrain_h = mterrain.GetHeight(rover->m_wheels[i]->GetPos());
            double wheel_z   = rover->m_wheels[i]->GetPos().z();
            w_sinkage[i]     = std::max(0.0, (terrain_h + WHEEL_RADIUS) - wheel_z);
        }

        double left_avg  = (w_sinkage[0] + w_sinkage[2]) / 2.0;
        double right_avg = (w_sinkage[1] + w_sinkage[3]) / 2.0;
        double asymmetry = right_avg - left_avg; // positive = outer sinks more

        // ---- log ----
        if (time - last_log_t >= LOG_INTERVAL - 1e-9) {
            last_log_t = time;

            log_file << time << ","
                     << pos.x() << "," << pos.y() << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << ","
                     << actual_lin_vel << "," << actual_ang_vel << ","
                     << cmd_v << "," << cmd_omega << ","
                     << dist_to_goal << ","
                     << tx << "," << ty << ","
                     << w_ang_vel[0] << "," << w_ang_vel[1] << ","
                     << w_ang_vel[2] << "," << w_ang_vel[3] << ","
                     << w_torque[0] << "," << w_torque[1] << ","
                     << w_torque[2] << "," << w_torque[3] << ","
                     << w_sinkage[0] << "," << w_sinkage[1] << ","
                     << w_sinkage[2] << "," << w_sinkage[3] << ","
                     << left_avg << "," << right_avg << "," << asymmetry << ","
                     << BEKKER_KPHI << "\n";
            log_file.flush();

            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " pos=(" << std::setprecision(2) << px << "," << py << ")"
                      << " dist=" << dist_to_goal << "m"
                      << " heading=" << std::setprecision(3) << heading
                      << " cmd_v=" << cmd_v << " cmd_w=" << cmd_omega
                      << " left_sink=" << std::setprecision(4) << left_avg
                      << " right_sink=" << right_avg
                      << " asym=" << asymmetry << "\n";
        }

        if (goal_reached) break;

        sys.DoStepDynamics(STEP_SIZE);
    }

    log_file.close();
    if (!goal_reached) {
        std::cout << "Simulation ended without reaching goal.\n";
    }
    std::cout << "Done. Log saved to: " << fname.str() << "\n";

    rclcpp::shutdown();
    return 0;
}
