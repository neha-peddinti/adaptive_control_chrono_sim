// Experiment 4 — Concentric stiffness rings with inward spiral path
//
// The rover starts at the outer edge of a set of concentric stiffness rings,
// facing +Y, and navigates toward the center using pure pursuit with a 1m
// lookahead radius.  As it spirals inward it crosses progressively softer
// terrain, inducing changing sinkage and slip dynamics.
//
// Ring layout (radii from center, stiffness decreasing inward):
//   r in [2.0, 2.5] m  →  Kphi = 40000  Pa/m^n  (stiffest)
//   r in [1.5, 2.0] m  →  Kphi = 30000  Pa/m^n
//   r in [1.0, 1.5] m  →  Kphi = 20000  Pa/m^n
//   r in [0.5, 1.0] m  →  Kphi =  5000  Pa/m^n
//   r in [0.0, 0.5] m  →  Kphi =  2000  Pa/m^n  (softest, center)
//
// Start: (2.5, 0) facing +Y
// Goal:  (0, 0)   — center of rings
//
// Usage:
//   ./exp4_concentric_stiffness
//
// Outputs:
//   data_collection/logs/exp4_concentric.csv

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
// Terrain / ring parameters (fixed)
// =============================================================================

static const double RING_WIDTH    = 0.5;   // m — width of each ring
static const double RING_COUNT    = 5;

// Kphi values from outermost to innermost ring
static const double RING_KPHI[5] = {40000.0, 20000.0, 10000.0, 5000.0, 2000.0};
static const double RING_KPHI_REF = 40000.0;  // reference for scaling elastic_K, damping_R

// Fixed Bekker / terrain params
static const double BEKKER_KC     =  0.0;
static const double BEKKER_N      =  1.0;
static const double MOHR_COHESION =  0.0;
static const double MOHR_FRICTION = 30.0;
static const double JANOSI_SHEAR  =  0.01;
static const double ELASTIC_K_REF =  4e7;
static const double DAMPING_R_REF =  3e4;
static const double MESH_RESOLUTION = 0.02;  // m

// =============================================================================
// Start / goal
// =============================================================================

static const double START_X       =  2.5;
static const double START_Y       =  0.0;
static const double START_HEADING =  M_PI * 3.0 / 4.0;  // facing +Y
static const double GOAL_X        =  0.0;
static const double GOAL_Y        =  0.0;
static const double GOAL_TOLERANCE = 0.1;  // m

// =============================================================================
// Controller
// =============================================================================

static const double CMD_LINEAR_VEL   = 0.2;   // m/s
static const double MAX_STEER_OMEGA  = 5.0;   // rad/s
static const double LOOKAHEAD_RADIUS = 1.0;   // m

// Rover kinematics
static const double WHEEL_RADIUS = 0.305;  // m
static const double TRACK_WIDTH  = 0.56;   // m

// Simulation
static const double STEP_SIZE    = 0.001;  // s
static const double LOG_INTERVAL = 0.1;    // s
static const double SIM_DURATION = 180.0;  // s safety cutoff

// =============================================================================
// Concentric rings terrain callback
// =============================================================================

class ConcentricRingsCallback : public vehicle::SCMTerrain::SoilParametersCallback {
public:
    // Returns ring index (0 = outermost stiff, 4 = innermost soft)
    // for a given radius from center.
    int RingIdx(double r) const {
        // Clamp to valid range
        double r_clamped = std::max(0.0, r);
        int idx = (int)std::floor(r_clamped / RING_WIDTH);
        // Outermost ring and beyond: use outermost Kphi
        idx = std::min(idx, (int)RING_COUNT - 1);
        // Ring 0 is outermost (r in [2.0, 2.5]), ring 4 is innermost
        // So we invert: ring_idx = (RING_COUNT - 1) - floor(r / RING_WIDTH)
        return (int)(RING_COUNT - 1) - idx;
    }

    double KphiAt(double x, double y) const {
        double r = std::hypot(x, y);
        int idx  = RingIdx(r);
        return RING_KPHI[idx];
    }

    virtual void Set(const ChVector3d& loc,
                     double& Bekker_Kphi, double& Bekker_Kc,  double& Bekker_n,
                     double& Mohr_cohesion, double& Mohr_friction,
                     double& Janosi_shear,  double& elastic_K, double& damping_R) override {
        double kphi  = KphiAt(loc.x(), loc.y());
        double scale = kphi / RING_KPHI_REF;

        Bekker_Kphi   = kphi;
        Bekker_Kc     = BEKKER_KC;
        Bekker_n      = BEKKER_N;
        Mohr_cohesion = MOHR_COHESION;
        Mohr_friction = MOHR_FRICTION;
        Janosi_shear  = JANOSI_SHEAR;
        elastic_K     = ELASTIC_K_REF * scale;
        damping_R     = DAMPING_R_REF * std::sqrt(scale);
    }
};

// =============================================================================
// Signal handler
// =============================================================================

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

// =============================================================================
// Pure pursuit helpers (same as exp2/exp3)
// =============================================================================

std::pair<double, double> LocalTarget(double px, double py,
                                      double gx, double gy,
                                      double lookahead) {
    double dx   = gx - px;
    double dy   = gy - py;
    double dist = std::hypot(dx, dy);
    if (dist <= lookahead) return {gx, gy};
    double angle = std::atan2(dy, dx);
    return {px + lookahead * std::cos(angle),
            py + lookahead * std::sin(angle)};
}

double PurePursuitOmega(double px, double py, double heading,
                        double tx, double ty,
                        double v, double L) {
    double alpha = std::atan2(ty - py, tx - px) - heading;
    while (alpha >  M_PI) alpha -= 2.0 * M_PI;
    while (alpha < -M_PI) alpha += 2.0 * M_PI;
    return v * (2.0 * std::sin(alpha) / L);
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    std::cout << "Exp4 — concentric stiffness rings, inward spiral\n"
              << "  Start: (" << START_X << ", " << START_Y << ") heading=+Y\n"
              << "  Goal:  (" << GOAL_X  << ", " << GOAL_Y  << ")\n"
              << "  Rings (outer->inner): ";
    for (int i = 0; i < (int)RING_COUNT; i++)
        std::cout << RING_KPHI[i] << (i < (int)RING_COUNT - 1 ? " -> " : "\n");

    // ------------------------------------------------------------------
    // Physical system
    // ------------------------------------------------------------------
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    sys.SetNumThreads(4, 8, 1);
    collsys->SetNumThreads(4);
    sys.SetCollisionSystem(collsys);
    sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);

    // ------------------------------------------------------------------
    // SCM terrain — 7x7m covers all rings with margin
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(7.0, 7.0, MESH_RESOLUTION);

    auto soil_cb = chrono_types::make_shared<ConcentricRingsCallback>();
    mterrain.RegisterSoilParametersCallback(soil_cb);
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover — start at (2.5, 0) facing +Y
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
          << "/ros2_ws/src/chrono_sim/data_collection/logs/exp4_concentric2.csv";

    std::ofstream log_file(fname.str());
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << fname.str() << "\n";
        return 1;
    }

    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,"
             << "actual_lin_vel,actual_ang_vel,"
             << "cmd_lin_vel,cmd_ang_vel,"
             << "dist_to_goal,"
             << "radius_from_center,"
             << "ring_idx,kphi_at_rover,"
             << "w0_ang_vel,w1_ang_vel,w2_ang_vel,w3_ang_vel,"
             << "w0_torque,w1_torque,w2_torque,w3_torque,"
             << "w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
             << "left_avg_sinkage,right_avg_sinkage,sinkage_diff_lr,"
             << "torque_left_avg,torque_right_avg,torque_diff_lr,"
             << "cum_left_sinkage,cum_right_sinkage,cum_sinkage_diff,"
             << "vel_residual\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double last_log_t   = -1.0;
    bool   goal_reached = false;
    double cum_left_sink  = 0.0;
    double cum_right_sink = 0.0;

    while (!g_terminate_requested.load() && sys.GetChTime() < SIM_DURATION) {
        double time = sys.GetChTime();

        // ---- rover state ----
        ChVector3d     pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();
        ChVector3d     vel = rover->m_body->GetPosDt();

        double px      = pos.x();
        double py      = pos.y();
        double heading = rot.GetCardanAnglesXYZ().z();

        double actual_lin_vel = std::hypot(vel.x(), vel.y());
        double actual_ang_vel = rover->m_body->GetAngVelParent().z();

        double dist_to_goal      = std::hypot(px - GOAL_X, py - GOAL_Y);
        double radius_from_center = dist_to_goal;

        if (!goal_reached && dist_to_goal < GOAL_TOLERANCE) {
            goal_reached = true;
            std::cout << "[t=" << time << "s] Goal reached!\n";
        }

        // ---- commands ----
        double cmd_v     = CMD_LINEAR_VEL;
        double cmd_omega = 0.0;
        double tx        = GOAL_X;
        double ty        = GOAL_Y;

        if (goal_reached) {
            cmd_v = 0.0;
        } else {
            auto [ltx, lty] = LocalTarget(px, py, GOAL_X, GOAL_Y, LOOKAHEAD_RADIUS);
            tx = ltx;
            ty = lty;
            cmd_omega = PurePursuitOmega(px, py, heading, tx, ty,
                                         cmd_v, LOOKAHEAD_RADIUS);
            cmd_omega = std::max(-MAX_STEER_OMEGA,
                                  std::min(MAX_STEER_OMEGA, cmd_omega));
        }

        double v_right = (cmd_v + cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd_v - cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;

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

        double left_avg_sink  = (w_sinkage[0] + w_sinkage[2]) / 2.0;
        double right_avg_sink = (w_sinkage[1] + w_sinkage[3]) / 2.0;
        double sinkage_diff   = right_avg_sink - left_avg_sink;

        double torque_left    = (std::abs(w_torque[0]) + std::abs(w_torque[2])) / 2.0;
        double torque_right   = (std::abs(w_torque[1]) + std::abs(w_torque[3])) / 2.0;
        double torque_diff    = torque_right - torque_left;

        cum_left_sink  += left_avg_sink  * STEP_SIZE;
        cum_right_sink += right_avg_sink * STEP_SIZE;
        double cum_sinkage_diff = cum_right_sink - cum_left_sink;

        double vel_residual  = actual_lin_vel - cmd_v;
        double kphi_at_rover = soil_cb->KphiAt(px, py);
        int    ring_at_rover = soil_cb->RingIdx(std::hypot(px, py));

        // ---- log ----
        if (time - last_log_t >= LOG_INTERVAL - 1e-9) {
            last_log_t = time;

            log_file << time << ","
                     << px << "," << py << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << ","
                     << actual_lin_vel << "," << actual_ang_vel << ","
                     << cmd_v << "," << cmd_omega << ","
                     << dist_to_goal << ","
                     << radius_from_center << ","
                     << ring_at_rover << "," << kphi_at_rover << ","
                     << w_ang_vel[0] << "," << w_ang_vel[1] << ","
                     << w_ang_vel[2] << "," << w_ang_vel[3] << ","
                     << w_torque[0] << "," << w_torque[1] << ","
                     << w_torque[2] << "," << w_torque[3] << ","
                     << w_sinkage[0] << "," << w_sinkage[1] << ","
                     << w_sinkage[2] << "," << w_sinkage[3] << ","
                     << left_avg_sink << "," << right_avg_sink << "," << sinkage_diff << ","
                     << torque_left << "," << torque_right << "," << torque_diff << ","
                     << cum_left_sink << "," << cum_right_sink << "," << cum_sinkage_diff << ","
                     << vel_residual << "\n";
            log_file.flush();

            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " pos=(" << std::setprecision(2) << px << "," << py << ")"
                      << " r=" << std::setprecision(2) << radius_from_center
                      << " ring=" << ring_at_rover
                      << " kphi=" << std::setprecision(0) << kphi_at_rover
                      << " sink_diff=" << std::setprecision(4) << sinkage_diff << "\n";
        }

        if (goal_reached) break;

        sys.DoStepDynamics(STEP_SIZE);
    }

    log_file.close();
    if (!goal_reached)
        std::cout << "Simulation ended before reaching goal.\n";
    std::cout << "Done. Log saved to: " << fname.str() << "\n";

    rclcpp::shutdown();
    return 0;
}