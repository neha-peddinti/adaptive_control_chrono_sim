// Experiment 3 — S-curve on alternating stiffness terrain
//
// The rover starts at the origin facing +Y and follows an S-shaped reference
// path made of two semicircles (radius 0.75 m):
//
//   Arc 1: center=(0.75, 0), rover goes (0,0) → up (+Y) → (1.5, 0)
//          (left turn, exits facing -Y)
//   Arc 2: center=(2.25, 0), rover goes (1.5,0) → down (-Y) → (3.0, 0)
//          (right turn, exits facing +Y)
//
// Terrain has alternating stiffness bands 1 m wide along X (stripes parallel
// to Y).  Band boundaries fall at x = 0, 1, 2, 3 m.  The rover crosses three
// boundaries during the S-curve, so left/right wheels can be on different
// stiffness zones simultaneously, inducing sinkage asymmetry.
//
// Usage:
//   ./exp3_alternating_stiffness_curve [kphi_high] [kphi_low] [band_width_m]
//
// Defaults:
//   kphi_high  = 50000  Pa/m^n  (stiff bands: even band index)
//   kphi_low   =  5000  Pa/m^n  (soft  bands: odd  band index)
//   band_width =   1.0  m
//
// Uniform baseline: set kphi_low == kphi_high
//
// Suggested sweep:
//   ./exp3_alternating_stiffness_curve 50000 50000 1.0   # uniform stiff (baseline)
//   ./exp3_alternating_stiffness_curve  5000  5000 1.0   # uniform soft  (baseline)
//   ./exp3_alternating_stiffness_curve 50000  5000 1.0   # strong contrast, 1m bands
//   ./exp3_alternating_stiffness_curve 50000  5000 0.5   # strong contrast, 0.5m bands
//   ./exp3_alternating_stiffness_curve 50000  5000 2.0   # strong contrast, 2m bands
//   ./exp3_alternating_stiffness_curve 50000  8000 1.0   # medium contrast
//   ./exp3_alternating_stiffness_curve 50000 15000 1.0   # weak contrast
//
// Outputs:
//   data_collection/logs/exp3_kphi<high>_<low>.csv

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

static double KPHI_HIGH = 50000.0;  // Pa/m^n — stiff bands (even band index)
static double KPHI_LOW  =  5000.0;  // Pa/m^n — soft  bands (odd  band index)

// Fixed Bekker / terrain params (scaled from KPHI_HIGH reference)
static const double BEKKER_KC     =  0.0;
static const double BEKKER_N      =  1.0;
static const double MOHR_COHESION =  0.0;
static const double MOHR_FRICTION = 30.0;
static const double JANOSI_SHEAR  =  0.01;
static const double ELASTIC_K_REF =  4e7;   // Pa/m — for KPHI_HIGH
static const double DAMPING_R_REF =  3e4;   // Pa·s/m — for KPHI_HIGH

static const double MESH_RESOLUTION = 0.02; // m
static double       BAND_WIDTH      = 1.0;  // m — stripes parallel to Y (CLI overridable)

// S-curve geometry
static const double RADIUS       = 0.75;  // m — semicircle radius
static const double START_X      = 0.0;
static const double START_Y      = 0.0;
static const double START_HEADING = M_PI / 2.0; // rad — facing +Y

// Arc 1: center (0.75, 0), start (0,0), end (1.5, 0), CCW (left turn)
static const double ARC1_CX = 0.75,  ARC1_CY = 0.0;
static const double ARC1_START_ANGLE = M_PI;        // points to (0,0) from center
static const double ARC1_END_ANGLE   = 0.0;         // points to (1.5,0) from center
static const bool   ARC1_CCW         = true;        // counter-clockwise = left turn

// Arc 2: center (2.25, 0), start (1.5,0), end (3.0, 0), CW (right turn)
static const double ARC2_CX = 2.25, ARC2_CY = 0.0;
static const double ARC2_START_ANGLE = M_PI;        // points to (1.5,0) from center
static const double ARC2_END_ANGLE   = 0.0;         // points to (3.0,0) from center
static const bool   ARC2_CCW         = false;       // clockwise = right turn

// Waypoint density along arcs
static const int    ARC_STEPS        = 72;          // 72 steps × 2.5° = 180° per arc

// Controller
static const double CMD_LINEAR_VEL   = 0.2;   // m/s
static const double MAX_STEER_OMEGA  = 1.0;   // rad/s
static const double LOOKAHEAD_RADIUS = 0.4;   // m  (smaller than exp2 — tighter arcs)
static const double GOAL_TOLERANCE   = 0.15;  // m  — final waypoint acceptance

// Rover kinematics
static const double WHEEL_RADIUS = 0.305;  // m
static const double TRACK_WIDTH  = 0.56;   // m

// Simulation
static const double STEP_SIZE    = 0.001;  // s
static const double LOG_INTERVAL = 0.1;    // s
static const double SIM_DURATION = 120.0;  // s safety cutoff

// =============================================================================
// Alternating stiffness terrain callback
// =============================================================================

class AlternatingBandsCallback : public vehicle::SCMTerrain::SoilParametersCallback {
public:
    AlternatingBandsCallback(double kphi_high, double kphi_low, double band_width)
        : m_kphi_high(kphi_high), m_kphi_low(kphi_low), m_band_width(band_width) {}

    double KphiAt(double x) const {
        int band_idx = (int)std::floor(std::max(0.0, x) / m_band_width);
        bool high_zone = (((band_idx % 2) + 2) % 2 == 0);
        return high_zone ? m_kphi_high : m_kphi_low;
    }

    int BandIdx(double x) const {
        return (int)std::floor(std::max(0.0, x) / m_band_width);
    }

    virtual void Set(const ChVector3d& loc,
                     double& Bekker_Kphi, double& Bekker_Kc,  double& Bekker_n,
                     double& Mohr_cohesion, double& Mohr_friction,
                     double& Janosi_shear,  double& elastic_K, double& damping_R) override {
        double kphi  = KphiAt(loc.x());
        double scale = kphi / m_kphi_high;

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
// Reference path: precomputed waypoints along both semicircles
// =============================================================================

struct Waypoint { double x, y; };

std::vector<Waypoint> BuildSCurveWaypoints() {
    std::vector<Waypoint> wps;

    // Arc 1: CCW from angle=π to angle=0  (top half of circle, y >= 0)
    // Parameterize from π down to 0 going CCW means angle decreases... 
    // Actually CCW on a standard circle means angle increases.
    // Arc 1 center=(0.75,0). Start at angle=π → (0,0). End at angle=0 → (1.5,0).
    // CCW: angle goes π → 2π (or equivalently π → 0 going the long way).
    // But we want the SHORT arc over the top (y>0), which is CCW from π to 0
    // going through π/2 (top). In standard CCW that's angle π → 0 decreasing,
    // which is actually CW. Let's be explicit:
    //   top semicircle: angle goes from π to 0 *decreasing* (CW in math convention)
    //   but since center is at (0.75,0) and we go over the top (+Y), the rover
    //   turns LEFT (CCW in robot convention). We just parameterize the arc points.
    for (int i = 0; i <= ARC_STEPS; i++) {
        double t     = (double)i / ARC_STEPS;          // 0 → 1
        double angle = M_PI - t * M_PI;                // π → 0  (top semicircle)
        double wx    = ARC1_CX + RADIUS * std::cos(angle);
        double wy    = ARC1_CY + RADIUS * std::sin(angle);
        wps.push_back({wx, wy});
    }

    // Arc 2: CW from angle=π to angle=0 going through -π/2 (bottom, y<0)
    // center=(2.25,0). Start at angle=π → (1.5,0). End at angle=0 → (3.0,0).
    // Bottom semicircle: angle goes π → 0 *increasing through 2π*, i.e. π → 2π.
    // Skip the duplicate point at (1.5,0) (i=0 would repeat last point of arc1).
    for (int i = 1; i <= ARC_STEPS; i++) {
        double t     = (double)i / ARC_STEPS;          // 0 → 1
        double angle = M_PI + t * M_PI;                // π → 2π (bottom semicircle)
        double wx    = ARC2_CX + RADIUS * std::cos(angle);
        double wy    = ARC2_CY + RADIUS * std::sin(angle);
        wps.push_back({wx, wy});
    }

    return wps;
}

// =============================================================================
// Path tracking helpers (same as exp2)
// =============================================================================

// Find the index of the closest waypoint ahead of the rover.
// Advances from current_wp until a waypoint is at least lookahead away,
// or we run out of waypoints.
int AdvanceWaypoint(int current_wp,
                    const std::vector<Waypoint>& wps,
                    double px, double py,
                    double lookahead) {
    int n = (int)wps.size();
    while (current_wp < n - 1) {
        double dx   = wps[current_wp].x - px;
        double dy   = wps[current_wp].y - py;
        double dist = std::hypot(dx, dy);
        if (dist >= lookahead) break;
        current_wp++;
    }
    return current_wp;
}

// Pure pursuit angular velocity toward target (tx, ty).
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
    if (argc > 1) KPHI_HIGH  = std::stod(argv[1]);
    if (argc > 2) KPHI_LOW   = std::stod(argv[2]);
    if (argc > 3) BAND_WIDTH = std::stod(argv[3]);

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    bool uniform = (std::abs(KPHI_HIGH - KPHI_LOW) < 1.0);
    std::cout << "Exp3 — S-curve on alternating stiffness terrain\n"
              << "  kphi_high  = " << KPHI_HIGH  << " Pa/m^n\n"
              << "  kphi_low   = " << KPHI_LOW   << " Pa/m^n"
              << (uniform ? "  [UNIFORM BASELINE]\n" : "\n")
              << "  band_width = " << BAND_WIDTH << " m\n"
              << "  S-curve: (0,0) -> arc over +Y -> (1.5,0) "
                 "-> arc under -Y -> (3.0,0)\n";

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
    // SCM terrain — covers S-curve with margin
    //   x in [-0.5, 4.0], y in [-1.5, 1.5]
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(5.0, 4.0, MESH_RESOLUTION);

    auto soil_cb = chrono_types::make_shared<AlternatingBandsCallback>(
        KPHI_HIGH, KPHI_LOW, BAND_WIDTH);
    mterrain.RegisterSoilParametersCallback(soil_cb);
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
    // Reference path
    // ------------------------------------------------------------------
    std::vector<Waypoint> ref_path = BuildSCurveWaypoints();
    int current_wp = 0;

    std::cout << "Reference path: " << ref_path.size() << " waypoints\n"
              << "  first=(" << ref_path.front().x << ","
                             << ref_path.front().y << ")"
              << "  last=("  << ref_path.back().x  << ","
                             << ref_path.back().y  << ")\n";

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::ostringstream fname;
    fname << std::string(getenv("HOME"))
          << "/ros2_ws/src/chrono_sim/data_collection/logs/exp3_kphi"
          << std::fixed << std::setprecision(0)
          << KPHI_HIGH << "_" << KPHI_LOW
          << "_bw" << std::setprecision(1) << BAND_WIDTH << ".csv";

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
    // Simulation loop
    // ------------------------------------------------------------------
    double last_log_t    = -1.0;
    bool   goal_reached  = false;
    double cum_left_sink  = 0.0;   // integral of left_avg_sinkage dt
    double cum_right_sink = 0.0;   // integral of right_avg_sinkage dt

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

        // ---- waypoint tracking ----
        current_wp = AdvanceWaypoint(current_wp, ref_path, px, py,
                                     LOOKAHEAD_RADIUS);

        double dist_to_goal = std::hypot(px - ref_path.back().x,
                                         py - ref_path.back().y);

        if (!goal_reached &&
            current_wp >= (int)ref_path.size() - 1 &&
            dist_to_goal < GOAL_TOLERANCE) {
            goal_reached = true;
            std::cout << "[t=" << time << "s] Goal reached!\n";
        }

        // ---- commands ----
        double cmd_v     = CMD_LINEAR_VEL;
        double cmd_omega = 0.0;
        double ref_x     = ref_path[current_wp].x;
        double ref_y     = ref_path[current_wp].y;

        // ---- path geometry (CTE and heading error relative to current arc segment) ----
        // Use the vector from previous waypoint to current as the local segment direction
        int    prev_wp    = std::max(0, current_wp - 1);
        double seg_x1     = ref_path[prev_wp].x,  seg_y1 = ref_path[prev_wp].y;
        double seg_x2     = ref_path[current_wp].x, seg_y2 = ref_path[current_wp].y;
        double seg_dx     = seg_x2 - seg_x1,  seg_dy = seg_y2 - seg_y1;
        double seg_len    = std::hypot(seg_dx, seg_dy);
        double cross_track_error = 0.0;
        double ref_heading_val   = 0.0;
        if (seg_len > 1e-9) {
            cross_track_error = ((px - seg_x1) * seg_dy - (py - seg_y1) * seg_dx) / seg_len;
            ref_heading_val   = std::atan2(seg_dy, seg_dx);
        }
        double heading_err = heading - ref_heading_val;
        while (heading_err >  M_PI) heading_err -= 2.0 * M_PI;
        while (heading_err < -M_PI) heading_err += 2.0 * M_PI;

        double dist_to_waypoint = std::hypot(px - ref_x, py - ref_y);

        if (goal_reached) {
            cmd_v = 0.0;
        } else {
            cmd_omega = PurePursuitOmega(px, py, heading,
                                         ref_x, ref_y,
                                         cmd_v, LOOKAHEAD_RADIUS);
            cmd_omega = std::max(-MAX_STEER_OMEGA,
                                  std::min(MAX_STEER_OMEGA, cmd_omega));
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

            double terrain_h = mterrain.GetHeight(rover->m_wheels[i]->GetPos());
            double wheel_z   = rover->m_wheels[i]->GetPos().z();
            w_sinkage[i]     = std::max(0.0, (terrain_h + WHEEL_RADIUS) - wheel_z);
        }

        // Left = wheels 0 (FL), 2 (RL) — Right = wheels 1 (FR), 3 (RR)
        double left_avg_sink  = (w_sinkage[0] + w_sinkage[2]) / 2.0;
        double right_avg_sink = (w_sinkage[1] + w_sinkage[3]) / 2.0;
        double sinkage_asym   = right_avg_sink - left_avg_sink;

        double torque_left    = (std::abs(w_torque[0]) + std::abs(w_torque[2])) / 2.0;
        double torque_right   = (std::abs(w_torque[1]) + std::abs(w_torque[3])) / 2.0;
        double torque_asym    = torque_right - torque_left;

        // ---- cumulative sinkage (every sim step) ----
        cum_left_sink  += left_avg_sink  * STEP_SIZE;
        cum_right_sink += right_avg_sink * STEP_SIZE;
        double cum_sinkage_diff = cum_right_sink - cum_left_sink;

        double vel_residual   = actual_lin_vel - cmd_v;

        double kphi_at_rover  = soil_cb->KphiAt(px);
        int    band_at_rover  = soil_cb->BandIdx(px);

        // ---- log ----
        if (time - last_log_t >= LOG_INTERVAL - 1e-9) {
            last_log_t = time;

            log_file << time << ","
                     << px << "," << py << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << ","
                     << actual_lin_vel << "," << actual_ang_vel << ","
                     << cmd_v << "," << cmd_omega << ","
                     << cross_track_error << "," << heading_err << ","
                     << ref_heading_val << "," << current_wp << ","
                     << dist_to_waypoint << ","
                     << w_ang_vel[0] << "," << w_ang_vel[1] << ","
                     << w_ang_vel[2] << "," << w_ang_vel[3] << ","
                     << w_torque[0] << "," << w_torque[1] << ","
                     << w_torque[2] << "," << w_torque[3] << ","
                     << w_sinkage[0] << "," << w_sinkage[1] << ","
                     << w_sinkage[2] << "," << w_sinkage[3] << ","
                     << left_avg_sink << "," << right_avg_sink << "," << sinkage_asym << ","
                     << torque_left << "," << torque_right << "," << torque_asym << ","
                     << cum_left_sink << "," << cum_right_sink << "," << cum_sinkage_diff << ","
                     << vel_residual << ","
                     << kphi_at_rover << "," << band_at_rover << ","
                     << KPHI_HIGH << "," << KPHI_LOW << "," << BAND_WIDTH << "\n";
            log_file.flush();

            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " pos=(" << std::setprecision(2) << px << "," << py << ")"
                      << " wp=" << current_wp << "/" << ref_path.size()
                      << " cmd_w=" << std::setprecision(3) << cmd_omega
                      << " sink_asym=" << std::setprecision(4) << sinkage_asym
                      << " kphi=" << std::setprecision(0) << kphi_at_rover << "\n";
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