// Experiment 3 — Trajectory error on alternating stiffness terrain with turns
//
// The rover follows an S-shaped path on terrain with alternating high/low
// stiffness bands along the X axis.  As the rover crosses band transitions,
// asymmetric sinkage builds up between left and right wheels.  During turns
// this sinkage asymmetry amplifies trajectory error.
//
// This experiment logs the proprioceptive signals (per-wheel torques, sinkage,
// velocity residuals) alongside ground-truth trajectory error (cross-track
// error, heading error) so that adaptation_module.py can train a corrector.
//
// Path (Z-up frame):
//   Two semicircles whose diameters lie along the X axis (Y=0 line), forming
//   an S-shape.  With radius R = 4 m:
//     Arc 1 (CW):  center (-4, 0), from (-8, 0) through (-4, +4) to (0, 0)
//     Arc 2 (CCW): center (+4, 0), from ( 0, 0) through (+4, -4) to (8, 0)
//   Entry heading: +Y (north).  Exit heading: +Y.
//   The rover crosses every stiffness band in X while turning, exposing both
//   geometry- and terrain-induced sinkage asymmetry with reversed chirality.
//
// Usage:
//   ./exp3_alternating_stiffness [kphi_high] [kphi_low] [band_width_m]
//
// Defaults:
//   kphi_high  = 50000  Pa/m^n  (stiff)
//   kphi_low   =  5000  Pa/m^n  (soft)
//   band_width =   2.0  m
//
// For a uniform-stiffness baseline: set kphi_low == kphi_high.
//
// Suggested sweep (generates training data for adaptation_module.py):
//   ./exp3_alternating_stiffness 50000 50000 2.0   # uniform stiff (baseline)
//   ./exp3_alternating_stiffness 50000  5000 2.0   # strong contrast
//   ./exp3_alternating_stiffness 50000  8000 2.0   # medium contrast
//   ./exp3_alternating_stiffness 50000 15000 2.0   # weak contrast
//   ./exp3_alternating_stiffness 50000  5000 1.0   # fine bands
//   ./exp3_alternating_stiffness 50000  5000 3.0   # coarse bands
//
// Outputs:
//   data_collection/logs/exp3_kphi<high>_<low>_bw<bw>.csv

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
#include <vector>

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"

using namespace chrono;

// =============================================================================
// Defaults (overridable via CLI)
// =============================================================================

static double KPHI_HIGH   = 50000.0;  // Pa/m^n — stiff zone
static double KPHI_LOW    =  5000.0;  // Pa/m^n — soft zone
static double BAND_WIDTH  =     2.0;  // m — width of each stiffness band

// Fixed Bekker / terrain params (for HIGH zone; LOW zone scales)
static const double BEKKER_KC     =  0.0;
static const double BEKKER_N      =  1.0;
static const double MOHR_COHESION =  0.0;
static const double MOHR_FRICTION = 30.0;
static const double JANOSI_SHEAR  =  0.01;
static const double ELASTIC_K_REF =  4e7;   // Pa/m — for KPHI_HIGH
static const double DAMPING_R_REF =  3e4;   // Pa·s/m — for KPHI_HIGH
static const double MESH_RESOLUTION = 0.02; // m

// Rover kinematics
static const double CMD_LINEAR_VEL  = 0.3;    // m/s
static const double MAX_STEER_OMEGA = 1.2;    // rad/s
static const double WHEEL_RADIUS    = 0.305;  // m
static const double TRACK_WIDTH     = 0.56;   // m

// Path — S-shape with two opposite turns (Z-up, facing +X initially)
struct Waypoint { double x, y; };
static const std::vector<Waypoint> WAYPOINTS = {
    {-7.0,  0.0},   // 0: start (on Y=0 centerline)
    {-2.0,  2.0},   // 1: top of S    (left turn)
    { 2.0, -2.0},   // 2: bottom of S (right turn)
    { 7.0,  0.0},   // 3: end  (back on Y=0 centerline)
};
static const double START_HEADING    = 0.0;    // rad — facing +X
static const double LOOKAHEAD_RADIUS = 1.0;    // m
static const double WAYPOINT_TOLERANCE = 0.3;  // m

// Simulation
static const double STEP_SIZE    = 0.001;   // s
static const double LOG_INTERVAL = 0.1;     // s
static const double SIM_DURATION = 180.0;   // s safety cutoff

// =============================================================================
// Alternating stiffness terrain callback
// =============================================================================

class AlternatingBandsCallback : public vehicle::SCMTerrain::SoilParametersCallback {
public:
    AlternatingBandsCallback(double kphi_high, double kphi_low, double band_width)
        : m_kphi_high(kphi_high), m_kphi_low(kphi_low), m_band_width(band_width) {}

    // Returns Kphi at world X coordinate
    double KphiAt(double x) const {
        int band_idx = (int)std::floor(x / m_band_width);
        // C++ % is implementation-defined for negatives; use a portable fix
        bool high_zone = (((band_idx % 2) + 2) % 2 == 0);
        return high_zone ? m_kphi_high : m_kphi_low;
    }

    // Returns band index at world X coordinate
    int BandIdx(double x) const {
        return (int)std::floor(x / m_band_width);
    }

    virtual void Set(const ChVector3d& loc,
                     double& Bekker_Kphi, double& Bekker_Kc,  double& Bekker_n,
                     double& Mohr_cohesion, double& Mohr_friction,
                     double& Janosi_shear,  double& elastic_K, double& damping_R) override {
        double kphi  = KphiAt(loc.x());
        double scale = kphi / m_kphi_high;  // in [0,1] if low ≤ high

        Bekker_Kphi   = kphi;
        Bekker_Kc     = BEKKER_KC;
        Bekker_n      = BEKKER_N;
        Mohr_cohesion = MOHR_COHESION;
        Mohr_friction = MOHR_FRICTION;
        Janosi_shear  = JANOSI_SHEAR;
        elastic_K     = ELASTIC_K_REF * scale;
        damping_R     = DAMPING_R_REF * std::sqrt(scale);
    }

private:
    double m_kphi_high, m_kphi_low, m_band_width;
};

// =============================================================================
// Signal handler
// =============================================================================

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

// =============================================================================
// Path geometry helpers
// =============================================================================

// Project goal onto the lookahead circle; if closer, return goal itself.
std::pair<double, double> LocalTarget(double px, double py,
                                      double gx, double gy,
                                      double lookahead) {
    double dx = gx - px, dy = gy - py;
    double dist = std::hypot(dx, dy);
    if (dist <= lookahead) return {gx, gy};
    double angle = std::atan2(dy, dx);
    return {px + lookahead * std::cos(angle),
            py + lookahead * std::sin(angle)};
}

// Pure pursuit: kappa = 2*sin(alpha)/L, omega = v*kappa
double PurePursuitOmega(double px, double py, double heading,
                        double tx, double ty,
                        double v, double L) {
    double alpha = std::atan2(ty - py, tx - px) - heading;
    while (alpha >  M_PI) alpha -= 2.0 * M_PI;
    while (alpha < -M_PI) alpha += 2.0 * M_PI;
    return v * (2.0 * std::sin(alpha) / L);
}

// Signed cross-track error (positive = left of segment direction)
double CrossTrackError(double px, double py,
                       double x1, double y1, double x2, double y2) {
    double dx = x2 - x1, dy = y2 - y1;
    double len = std::hypot(dx, dy);
    if (len < 1e-9) return 0.0;
    return ((px - x1) * dy - (py - y1) * dx) / len;
}

// Normalize angle to [-pi, pi]
double NormalizeAngle(double a) {
    while (a >  M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char* argv[]) {
    if (argc > 1) KPHI_HIGH  = std::stod(argv[1]);
    if (argc > 2) KPHI_LOW   = std::stod(argv[2]);
    if (argc > 3) BAND_WIDTH = std::stod(argv[3]);

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    bool uniform = (std::abs(KPHI_HIGH - KPHI_LOW) < 1.0);
    std::cout << "Exp3 — alternating stiffness with turns\n"
              << "  kphi_high = " << KPHI_HIGH << " Pa/m^n\n"
              << "  kphi_low  = " << KPHI_LOW  << " Pa/m^n\n"
              << "  band_width= " << BAND_WIDTH << " m"
              << (uniform ? "  [UNIFORM BASELINE]\n" : "\n");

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
    // SCM terrain — 20×12 m covers full S-path with margin
    //   x ∈ [-10, 10], y ∈ [-6, 6]
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(20.0, 12.0, MESH_RESOLUTION);

    auto soil_cb = chrono_types::make_shared<AlternatingBandsCallback>(
        KPHI_HIGH, KPHI_LOW, BAND_WIDTH);
    mterrain.RegisterSoilParametersCallback(soil_cb);
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover — start at wp0, facing +X
    // ------------------------------------------------------------------
    ChVector3d rover_start(WAYPOINTS[0].x, WAYPOINTS[0].y, 0.35);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(
        rover_start, QuatFromAngleZ(START_HEADING), {});
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream fname;
    fname << std::string(getenv("HOME"))
          << "/ros2_ws/src/chrono_sim/data_collection/logs/exp3_kphi"
          << std::fixed << std::setprecision(0) << KPHI_HIGH << "_"
          << KPHI_LOW << "_bw" << std::setprecision(1) << BAND_WIDTH << ".csv";

    std::ofstream log_file(fname.str());
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << fname.str() << "\n";
        return 1;
    }

    // Columns
    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,"
             << "actual_lin_vel,actual_ang_vel,"
             << "cmd_lin_vel,cmd_ang_vel,"
             << "cross_track_error,heading_error,"
             << "ref_heading,waypoint_idx,"
             << "dist_to_waypoint,"
             << "w0_ang_vel,w1_ang_vel,w2_ang_vel,w3_ang_vel,"
             << "w0_torque,w1_torque,w2_torque,w3_torque,"
             << "w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
             << "left_avg_sinkage,right_avg_sinkage,sinkage_diff_lr,"
             << "torque_left_avg,torque_right_avg,torque_diff_lr,"
             << "cum_left_sinkage,cum_right_sinkage,cum_sinkage_diff,"
             << "vel_residual,"
             << "kphi_at_rover,band_idx,"
             << "kphi_high,kphi_low,band_width\n";

    // ------------------------------------------------------------------
    // Simulation state
    // ------------------------------------------------------------------
    int    current_wp       = 1;       // index into WAYPOINTS (start tracking from wp1)
    double last_log_t       = -1.0;
    double cum_left_sink    =  0.0;    // ∫ left_avg_sinkage dt
    double cum_right_sink   =  0.0;    // ∫ right_avg_sinkage dt
    bool   goal_reached     = false;

    std::cout << "Path: ";
    for (size_t i = 0; i < WAYPOINTS.size(); i++) {
        std::cout << "(" << WAYPOINTS[i].x << "," << WAYPOINTS[i].y << ")";
        if (i + 1 < WAYPOINTS.size()) std::cout << " → ";
    }
    std::cout << "\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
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

        // ---- waypoint management ----
        double dist_to_wp = std::hypot(px - WAYPOINTS[current_wp].x,
                                       py - WAYPOINTS[current_wp].y);
        if (!goal_reached && dist_to_wp < WAYPOINT_TOLERANCE) {
            if (current_wp < (int)WAYPOINTS.size() - 1) {
                current_wp++;
                std::cout << "[t=" << std::fixed << std::setprecision(1) << time
                          << "s] Reached wp" << (current_wp - 1)
                          << ", advancing to wp" << current_wp << "\n";
            } else {
                goal_reached = true;
                std::cout << "[t=" << time << "s] Final waypoint reached!\n";
            }
        }

        // ---- path geometry ----
        int    prev_wp = std::max(0, current_wp - 1);
        double seg_x1  = WAYPOINTS[prev_wp].x,  seg_y1 = WAYPOINTS[prev_wp].y;
        double seg_x2  = WAYPOINTS[current_wp].x, seg_y2 = WAYPOINTS[current_wp].y;

        double cte         = CrossTrackError(px, py, seg_x1, seg_y1, seg_x2, seg_y2);
        double ref_heading = std::atan2(seg_y2 - seg_y1, seg_x2 - seg_x1);
        double heading_err = NormalizeAngle(heading - ref_heading);

        // ---- control commands ----
        double cmd_v = CMD_LINEAR_VEL;
        double cmd_omega = 0.0;

        if (!goal_reached) {
            auto [tx, ty] = LocalTarget(px, py,
                                        WAYPOINTS[current_wp].x,
                                        WAYPOINTS[current_wp].y,
                                        LOOKAHEAD_RADIUS);
            cmd_omega = PurePursuitOmega(px, py, heading, tx, ty,
                                         cmd_v, LOOKAHEAD_RADIUS);
            cmd_omega = std::max(-MAX_STEER_OMEGA,
                                  std::min(MAX_STEER_OMEGA, cmd_omega));
        } else {
            cmd_v = 0.0;
        }

        double v_right = (cmd_v + cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd_v - cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;

        // 0=FL, 1=FR, 2=RL, 3=RR
        rover->SetWheelDesiredVelocity(0, v_left);
        rover->SetWheelDesiredVelocity(1, v_right);
        rover->SetWheelDesiredVelocity(2, v_left);
        rover->SetWheelDesiredVelocity(3, v_right);

        // ---- wheel states ----
        double w_ang_vel[4], w_torque[4], w_sinkage[4];
        for (int i = 0; i < 4; i++) {
            w_ang_vel[i] = rover->m_wheel_motors[i]->GetMotorAngleDt();
            w_torque[i]  = rover->m_wheel_motors[i]->GetMotorTorque();

            double wheel_z   = rover->m_wheels[i]->GetPos().z();
            // GetHeight returns the deformed surface (≈ wheel_z − R), so comparing
            // against it cancels out. Instead measure drop from nominal riding height.
            w_sinkage[i]     = std::max(0.0, WHEEL_RADIUS - wheel_z);
        }

        // Left  = wheels 0 (FL) and 2 (RL)
        // Right = wheels 1 (FR) and 3 (RR)
        double left_avg_sink  = (w_sinkage[0] + w_sinkage[2]) / 2.0;
        double right_avg_sink = (w_sinkage[1] + w_sinkage[3]) / 2.0;
        double sinkage_diff   = right_avg_sink - left_avg_sink; // + = right sinks more

        double torque_left    = (std::abs(w_torque[0]) + std::abs(w_torque[2])) / 2.0;
        double torque_right   = (std::abs(w_torque[1]) + std::abs(w_torque[3])) / 2.0;
        double torque_diff    = torque_right - torque_left;      // + = right works harder

        double vel_residual   = actual_lin_vel - cmd_v;          // < 0 = terrain slows rover

        // ---- cumulative sinkage (every sim step) ----
        cum_left_sink  += left_avg_sink  * STEP_SIZE;
        cum_right_sink += right_avg_sink * STEP_SIZE;
        double cum_sinkage_diff = cum_right_sink - cum_left_sink;

        // ---- terrain info at rover ----
        double kphi_at_rover = soil_cb->KphiAt(px);
        int    band_at_rover = soil_cb->BandIdx(px);

        // ---- logging ----
        if (time - last_log_t >= LOG_INTERVAL - 1e-9) {
            last_log_t = time;

            log_file << time << ","
                     << px << "," << py << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << ","
                     << actual_lin_vel << "," << actual_ang_vel << ","
                     << cmd_v << "," << cmd_omega << ","
                     << cte << "," << heading_err << ","
                     << ref_heading << "," << current_wp << ","
                     << dist_to_wp << ","
                     << w_ang_vel[0] << "," << w_ang_vel[1] << ","
                     << w_ang_vel[2] << "," << w_ang_vel[3] << ","
                     << w_torque[0] << "," << w_torque[1] << ","
                     << w_torque[2] << "," << w_torque[3] << ","
                     << w_sinkage[0] << "," << w_sinkage[1] << ","
                     << w_sinkage[2] << "," << w_sinkage[3] << ","
                     << left_avg_sink << "," << right_avg_sink << "," << sinkage_diff << ","
                     << torque_left << "," << torque_right << "," << torque_diff << ","
                     << cum_left_sink << "," << cum_right_sink << "," << cum_sinkage_diff << ","
                     << vel_residual << ","
                     << kphi_at_rover << "," << band_at_rover << ","
                     << KPHI_HIGH << "," << KPHI_LOW << "," << BAND_WIDTH << "\n";
            log_file.flush();

            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " pos=(" << std::setprecision(2) << px << "," << py << ")"
                      << " wp=" << current_wp
                      << " cte=" << std::setprecision(4) << cte
                      << " h_err=" << heading_err
                      << " cum_diff=" << cum_sinkage_diff
                      << " kphi=" << std::setprecision(0) << kphi_at_rover << "\n";
        }

        if (goal_reached) break;

        sys.DoStepDynamics(STEP_SIZE);
    }

    log_file.close();
    if (!goal_reached)
        std::cout << "Simulation ended before reaching final waypoint.\n";
    std::cout << "Done. Log saved to: " << fname.str() << "\n";

    rclcpp::shutdown();
    return 0;
}