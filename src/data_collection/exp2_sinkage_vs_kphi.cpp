// Experiment 2 — Sinkage asymmetry vs soil softness
//
// The rover starts at the origin facing +Y.  A reactive path planner steers it
// to a goal point on the -X axis, forcing a sustained left turn.  During the
// turn, outer (right) wheels travel a longer arc than inner (left) wheels, so
// they sink more.  This experiment sweeps Kphi to separate geometry-induced
// asymmetry (fixed) from terrain-softness-induced asymmetry (Kphi-dependent).
//
// Usage:
//   ./exp2_sinkage_vs_kphi [kphi] [--run-id ID] [--estimator NAME] [--log-hz HZ]
//
//   kphi — Bekker Kphi (Pa/m^n).  Default: 8000
//
// Outputs (base columns: see sim_tools/ExperimentLogger.h):
//   data_collection/logs/exp2_kphi<kphi>[_<run_id>].csv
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
#include "sim_tools/ExperimentLogger.h"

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
    sim_tools::CommonArgs args = sim_tools::ParseCommonArgs(argc, argv);
    if (args.positional.size() > 0) BEKKER_KPHI = std::stod(args.positional[0]);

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
    sys.SetNumThreads(4, 1, 1);   // 4 Chrono threads (SCM ray casting); 1 collision thread: 2 parallel runs fit 8 cores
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
    rover->AddActiveDomainesAndCollisions(mterrain);
    sim_tools::CheckWheelOrder(*rover);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream stem;
    stem << "exp2_kphi" << std::fixed << std::setprecision(0) << BEKKER_KPHI;

    // Wheel layout: 0=front-left, 1=front-right, 2=rear-left, 3=rear-right
    // For a left turn (toward -X from +Y heading):
    //   inner wheels = left (0, 2), outer wheels = right (1, 3)
    sim_tools::ExperimentLogger logger(stem.str(), args,
        {"dist_to_goal", "local_target_x", "local_target_y",
         "left_avg_sinkage", "right_avg_sinkage", "sinkage_asymmetry", "kphi"});
    if (!logger.IsOpen()) return 1;

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer   print_timer(1.0);
    bool goal_reached = false;

    while (!g_terminate_requested.load() && sys.GetChTime() < SIM_DURATION) {
        double time = sys.GetChTime();

        // ---- rover state ----
        // heading (wrapped) drives pure pursuit; heading_unwrapped is logged,
        // since this run crosses heading = pi on its way to -X.
        sim_tools::RoverSample s = sampler.Sample();
        double px      = s.pos.x();
        double py      = s.pos.y();
        double heading = s.heading;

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
        const std::array<double, 4> wheel_cmd = {v_left, v_right, v_left, v_right};
        for (int i = 0; i < 4; i++)
            rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        double left_avg  = s.LeftAvgSinkage();
        double right_avg = s.RightAvgSinkage();
        double asymmetry = right_avg - left_avg; // positive = outer sinks more

        // ---- log ----
        if (logger.Due(time))
            logger.Write(time, s, cmd_v, cmd_omega, wheel_cmd,
                         {dist_to_goal, tx, ty, left_avg, right_avg, asymmetry,
                          BEKKER_KPHI});

        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " pos=(" << std::setprecision(2) << px << "," << py << ")"
                      << " dist=" << dist_to_goal << "m"
                      << " heading=" << std::setprecision(3) << heading
                      << " cmd_v=" << cmd_v << " cmd_w=" << cmd_omega
                      << " left_sink=" << std::setprecision(4) << left_avg
                      << " right_sink=" << right_avg
                      << " asym=" << asymmetry << "\n";

        if (goal_reached) break;

        sys.DoStepDynamics(STEP_SIZE);
    }

    if (!goal_reached) {
        std::cout << "Simulation ended without reaching goal.\n";
    }
    std::cout << "Done. Log saved to: " << logger.Path() << "\n";

    rclcpp::shutdown();
    return 0;
}
