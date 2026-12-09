// Experiment 6 — Random trajectories over a stiffness map (KNODE training data)
//
// The rover drives a random route across a Gaussian stiffness map
// (maps/gaussian_map_seed_*.csv).  Each run is one seeded random route:
//
//   * Waypoints are drawn uniformly over the usable area of the map, 2-5 m
//     apart, so many runs together cover the whole map from many headings.
//   * Each leg is tracked with pure pursuit at a random cruise speed.  This is
//     the kind of motion KNODE-MPC will see when deployed (tracking a path).
//   * A random piecewise-constant dither (held 0.5-2 s) is added to the pure
//     pursuit command, and with probability P_EXCURSION a hold is replaced by
//     a random open-loop command.  This excites the dynamics more richly than
//     smooth tracking alone, which the model needs for identification.
//   * Geofence: near the map edge the rover steers back to the centre; if it
//     still leaves the map, or gets stuck, the run ends early.
//
// `mode` column: 0 = tracking (+dither), 1 = open-loop excursion, 2 = recentre.
//
// Usage:
//   ./exp6_map_trajectories [map_csv] [seed] [duration_s] [uniform_level]
//       [--run-id ID] [--estimator NAME] [--log-hz HZ]
//
//   map_csv      path, absolute or relative to the package. Default: maps/gaussian_map_seed_0.csv
//   seed         route seed (start pose, waypoints, speeds, dither). Default: 0
//   duration_s   simulated time. Default: 120 (~11 min wall)
//   uniform_level if in [0, 1], ignore the map and use uniform soil at this
//                firmness level (0 = loose, 1 = packed); calibration.
//                Default -1 = use the map.
//
// Soil model and the map -> Kphi remap: see sim_tools/StiffnessGridMap.h.
//
// Output (base columns: see sim_tools/ExperimentLogger.h):
//   data_collection/logs/exp6_<map name>_seed<seed>[_u<level>][_<run_id>].csv

// Chrono
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

// ROS
#include "rclcpp/rclcpp.hpp"

// Standard
#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/ExperimentLogger.h"
#include "sim_tools/StiffnessGridMap.h"

using namespace chrono;

// =============================================================================
// Parameters
// =============================================================================

static const double MESH_RESOLUTION = 0.02;   // m
static const double WHEEL_RADIUS    = 0.305;  // m
static const double TRACK_WIDTH     = 0.56;   // m
static const double STEP_SIZE       = 0.001;  // s

// Areas, as distance inside the map edge
static const double WAYPOINT_MARGIN = 1.8;    // waypoints and start pose stay this far in
static const double RECENTER_MARGIN = 1.3;    // closer than this to the edge -> steer back
static const double ABORT_MARGIN    = 0.4;    // closer than this -> end the run

// Route
static const double LEG_MIN = 2.0, LEG_MAX = 5.0;      // m between waypoints
static const double V_MIN = 0.10, V_MAX = 0.40;        // m/s cruise speed per leg
static const double WAYPOINT_TOL = 0.5;                // m
static const double LOOKAHEAD    = 0.8;                // m pure pursuit

// Command limits.  Commanded yaw rate is reached only ~20% on this skid-steer
// rover, so OMEGA_MAX is set high enough for real turns.
static const double V_CMD_MAX = 0.45;   // m/s
static const double OMEGA_MAX = 1.5;    // rad/s
// Pure pursuit yaw command is divided by this (measured k_w ~= 0.28 on the
// n = 1, 30 deg soil, for both loose and packed ends) so the rover actually
// turns as tightly as pure pursuit asks.
static const double K_W_NOMINAL = 0.28;

// Dither / excursions
static const double HOLD_MIN = 0.5, HOLD_MAX = 2.0;    // s per dither value
static const double DITHER_V = 0.10;                   // m/s, uniform +/-
static const double DITHER_W = 0.50;                   // rad/s, uniform +/-
static const double P_EXCURSION = 0.20;                // chance a hold is open-loop

// Stuck detection
static const double STUCK_SPEED = 0.02;   // m/s
static const double STUCK_TIME  = 8.0;    // s

// =============================================================================
// Route generator
// =============================================================================

struct Box { double x0, x1, y0, y1; };

class RouteGenerator {
public:
    RouteGenerator(unsigned seed, Box wp_box) : m_rng(seed), m_box(wp_box) {}

    double U(double a, double b) { return std::uniform_real_distribution<double>(a, b)(m_rng); }

    // Next waypoint 2-5 m from (px, py), uniform over the waypoint box.
    std::pair<double, double> NextWaypoint(double px, double py) {
        for (int tries = 0; tries < 1000; tries++) {
            double x = U(m_box.x0, m_box.x1), y = U(m_box.y0, m_box.y1);
            double d = std::hypot(x - px, y - py);
            if (d >= LEG_MIN && d <= LEG_MAX) return {x, y};
        }
        return {0.5 * (m_box.x0 + m_box.x1), 0.5 * (m_box.y0 + m_box.y1)};
    }

private:
    std::mt19937 m_rng;
    Box m_box;
};

static double WrapAngle(double a) {
    while (a >  M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

static double PurePursuitOmega(double px, double py, double heading,
                               double tx, double ty, double v) {
    double alpha = WrapAngle(std::atan2(ty - py, tx - px) - heading);
    double L = std::max(LOOKAHEAD, 1e-3);
    return v * 2.0 * std::sin(alpha) / L / K_W_NOMINAL;
}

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
    const auto& pa = args.positional;
    std::string map_arg = pa.size() > 0 ? pa[0] : "maps/gaussian_map_seed_0.csv";
    unsigned seed       = pa.size() > 1 ? (unsigned)std::stoul(pa[1]) : 0;
    double duration     = pa.size() > 2 ? std::stod(pa[2]) : 120.0;
    double uniform_t    = pa.size() > 3 ? std::stod(pa[3]) : -1.0;

    std::filesystem::path map_path(map_arg);
    if (map_path.is_relative()) map_path = sim_tools::PackagePath(map_arg);
    const std::string map_name = map_path.stem().string();

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    auto grid = std::make_shared<const sim_tools::StiffnessGridMap>(map_path.string());
    sim_tools::MapSoilConstants soil;   // see StiffnessGridMap.h

    const double half_x = 0.5 * (grid->x_max() - grid->x_min());
    const double half_y = 0.5 * (grid->y_max() - grid->y_min());
    const double cx = 0.5 * (grid->x_max() + grid->x_min());
    const double cy = 0.5 * (grid->y_max() + grid->y_min());
    // distance from (x, y) to the nearest map edge (negative = outside)
    auto edge_dist = [&](double x, double y) {
        return std::min(half_x - std::abs(x - cx), half_y - std::abs(y - cy));
    };
    Box wp_box{cx - half_x + WAYPOINT_MARGIN, cx + half_x - WAYPOINT_MARGIN,
               cy - half_y + WAYPOINT_MARGIN, cy + half_y - WAYPOINT_MARGIN};

    std::cout << "Exp6 — random trajectories over a stiffness map\n"
              << "  map:   " << map_path.string() << "\n"
              << "  area:  x [" << grid->x_min() << ", " << grid->x_max() << "]  y ["
              << grid->y_min() << ", " << grid->y_max() << "]\n"
              << "  soil:  " << (uniform_t >= 0 ? "UNIFORM level " + std::to_string(uniform_t)
                                 : "map levels [" + std::to_string(soil.Level(grid->k_min())) + ", " +
                                   std::to_string(soil.Level(grid->k_max())) + "]") << "\n";
    for (double t : {0.0, 1.0})
        std::cout << "  level " << t << ": Kphi=" << soil.Kphi(t) << " n=" << soil.n
                  << " friction=" << soil.Friction(t) << " cohesion=" << soil.Cohesion(t)
                  << " janosi=" << soil.Janosi(t)
                  << (soil.covary_strength ? "" : "  (strength fixed)") << "\n";
    std::cout
              << "  seed:  " << seed << "  duration: " << duration << " s\n";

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
    // Terrain: SCM patch exactly covering the map
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.SetReferenceFrame(ChCoordsys<>(ChVector3d(cx, cy, 0), QUNIT));
    mterrain.Initialize(2 * half_x, 2 * half_y, MESH_RESOLUTION);
    auto soil_cb = chrono_types::make_shared<sim_tools::MapSoilCallback>(grid, soil, uniform_t);
    mterrain.RegisterSoilParametersCallback(soil_cb);
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover: random start pose inside the waypoint box
    // ------------------------------------------------------------------
    RouteGenerator gen(seed, wp_box);
    double sx = gen.U(wp_box.x0, wp_box.x1), sy = gen.U(wp_box.y0, wp_box.y1);
    double sh = gen.U(-M_PI, M_PI);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(ChVector3d(sx, sy, 0.35), QuatFromAngleZ(sh), {});
    rover->AddActiveDomainesAndCollisions(mterrain);
    sim_tools::CheckWheelOrder(*rover);

    // ------------------------------------------------------------------
    // Logger
    // ------------------------------------------------------------------
    std::ostringstream stem;
    stem << "exp6_" << map_name << "_seed" << seed;
    if (uniform_t >= 0) stem << "_u" << std::fixed << std::setprecision(2) << uniform_t;
    sim_tools::ExperimentLogger logger(stem.str(), args,
        {"mode", "leg_idx", "wp_x", "wp_y", "v_leg",
         "kphi_at_rover", "kphi_w0", "kphi_w1", "kphi_w2", "kphi_w3",
         "level_w0", "level_w1", "level_w2", "level_w3",
         "edge_dist", "map", "seed"});
    if (!logger.IsOpen()) return 1;

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer   print_timer(2.0);

    auto [wx, wy] = gen.NextWaypoint(sx, sy);
    int    leg_idx = 0;
    double v_leg = gen.U(V_MIN, V_MAX);
    double leg_deadline = std::hypot(wx - sx, wy - sy) / v_leg * 3.0 + 10.0;

    double hold_end = 0.0, dv = 0.0, dw = 0.0;
    bool   excursion = false;
    double ex_v = 0.0, ex_w = 0.0;
    double slow_since = -1.0;
    std::string end_reason = "duration reached";

    while (!g_terminate_requested.load() && sys.GetChTime() < duration) {
        double time = sys.GetChTime();
        sim_tools::RoverSample s = sampler.Sample();
        double px = s.pos.x(), py = s.pos.y();
        double ed = edge_dist(px, py);

        // ---- safety ----
        if (ed < ABORT_MARGIN) { end_reason = "left the map"; break; }
        if (s.speed < STUCK_SPEED && time > 3.0) {
            if (slow_since < 0) slow_since = time;
            if (time - slow_since > STUCK_TIME) { end_reason = "stuck"; break; }
        } else {
            slow_since = -1.0;
        }

        // ---- route ----
        if (std::hypot(wx - px, wy - py) < WAYPOINT_TOL || time > leg_deadline) {
            std::tie(wx, wy) = gen.NextWaypoint(px, py);
            leg_idx++;
            v_leg = gen.U(V_MIN, V_MAX);
            leg_deadline = time + std::hypot(wx - px, wy - py) / v_leg * 3.0 + 10.0;
        }

        // ---- dither / excursion schedule ----
        if (time >= hold_end) {
            hold_end  = time + gen.U(HOLD_MIN, HOLD_MAX);
            dv        = gen.U(-DITHER_V, DITHER_V);
            dw        = gen.U(-DITHER_W, DITHER_W);
            excursion = gen.U(0, 1) < P_EXCURSION;
            ex_v      = gen.U(0.0, V_MAX);
            ex_w      = gen.U(-OMEGA_MAX, OMEGA_MAX);
        }

        // ---- command ----
        int mode;
        double cmd_v, cmd_w;
        if (ed < RECENTER_MARGIN) {
            mode  = 2;   // steer back toward the centre of the map
            cmd_v = v_leg;
            cmd_w = PurePursuitOmega(px, py, s.heading, cx, cy, cmd_v);
        } else if (excursion) {
            mode  = 1;
            cmd_v = ex_v;
            cmd_w = ex_w;
        } else {
            mode  = 0;
            cmd_v = v_leg + dv;
            cmd_w = PurePursuitOmega(px, py, s.heading, wx, wy, v_leg) + dw;
        }
        cmd_v = std::clamp(cmd_v, 0.0, V_CMD_MAX);
        cmd_w = std::clamp(cmd_w, -OMEGA_MAX, OMEGA_MAX);

        double v_right = (cmd_v + cmd_w * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd_v - cmd_w * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        const std::array<double, 4> wheel_cmd = {v_left, v_right, v_left, v_right};
        for (int i = 0; i < 4; i++)
            rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        // ---- log ----
        if (logger.Due(time)) {
            double kw[4], lw[4];
            for (int i = 0; i < 4; i++) {
                ChVector3d wp = rover->m_wheels[i]->GetPos();
                kw[i] = soil_cb->KphiAt(wp.x(), wp.y());
                lw[i] = soil_cb->LevelAt(wp.x(), wp.y());
            }
            logger.Write(time, s, cmd_v, cmd_w, wheel_cmd,
                         {mode, leg_idx, wx, wy, v_leg,
                          soil_cb->KphiAt(px, py), kw[0], kw[1], kw[2], kw[3],
                          lw[0], lw[1], lw[2], lw[3],
                          ed, map_name, (int)seed});
        }

        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " leg=" << leg_idx << " mode=" << mode
                      << " pos=(" << std::setprecision(2) << px << ", " << py << ")"
                      << " wp=(" << wx << ", " << wy << ")"
                      << " cmd=(" << cmd_v << ", " << cmd_w << ")"
                      << " act=(" << s.twist.v_fwd << ", " << s.twist.omega << ")"
                      << " kphi=" << std::setprecision(0) << soil_cb->KphiAt(px, py)
                      << " sink=" << std::setprecision(3) << s.LeftAvgSinkage()
                      << "/" << s.RightAvgSinkage() << "\n";

        sys.DoStepDynamics(STEP_SIZE);
    }

    const bool interrupted = g_terminate_requested.load();
    if (interrupted) end_reason = "interrupted";
    std::cout << "Done (" << end_reason << ") at t=" << sys.GetChTime() << " s, "
              << leg_idx + 1 << " legs. Log saved to: " << logger.Path() << "\n";
    rclcpp::shutdown();
    return interrupted ? 2 : 0;   // non-zero so run_sweep.py doesn't mark it done
}
