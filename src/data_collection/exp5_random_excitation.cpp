// Experiment 5 — Random-excitation data for system identification (KNODE / DOB)
//
// The rover is driven open-loop with random piecewise-constant body-twist
// commands (v_cmd, omega_cmd), each held for 1-3 s.  Unlike exp1-exp4, which
// each cover one narrow operating point, this covers the whole command space,
// so a model trained on it can generalise.  Step changes in the command also
// expose the actuation time constant tau used by the known model f_known.
//
// Terrain: uniform Kphi, or alternating bands along X (kphi_high / kphi_low).
// A geofence keeps the rover on the terrain: when it gets within EDGE_MARGIN
// of the edge, the next segment steers back toward the centre (mode = 1).
// Those segments are still valid training data; filter on `mode` if needed.
//
// Usage:
//   ./exp5_random_excitation [kphi_high] [kphi_low] [band_width_m] [seed] [duration_s]
//       [--run-id ID] [--estimator NAME] [--log-hz HZ]
//
// Defaults:
//   kphi_high  = 20000 Pa/m^n
//   kphi_low   = kphi_high   (uniform terrain; set lower for bands)
//   band_width = 2.0 m       (ignored when uniform)
//   seed       = 0
//   duration   = 120 s simulated  (~10-15 min wall time)
//
// Examples:
//   ./exp5_random_excitation 50000 50000 2.0 0        # uniform stiff
//   ./exp5_random_excitation  5000  5000 2.0 1        # uniform soft
//   ./exp5_random_excitation 50000  5000 2.0 2        # banded
//
// Output (base columns: see sim_tools/ExperimentLogger.h):
//   data_collection/logs/exp5_kphi<high>_<low>_bw<bw>_seed<seed>[_<run_id>].csv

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
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/ExperimentLogger.h"

using namespace chrono;

// =============================================================================
// Defaults (overridable via CLI)
// =============================================================================

static double KPHI_HIGH  = 20000.0;  // Pa/m^n
static double KPHI_LOW   = -1.0;     // < 0 means "same as KPHI_HIGH" (uniform)
static double BAND_WIDTH = 2.0;      // m
static unsigned SEED     = 0;
static double DURATION   = 120.0;    // s simulated

// Fixed Bekker / terrain params (same as exp3/exp4)
static const double BEKKER_KC     =  0.0;
static const double BEKKER_N      =  1.0;
static const double MOHR_COHESION =  0.0;
static const double MOHR_FRICTION = 30.0;
static const double JANOSI_SHEAR  =  0.01;
static const double ELASTIC_K_REF =  4e7;   // Pa/m   — for KPHI_HIGH
static const double DAMPING_R_REF =  3e4;   // Pa·s/m — for KPHI_HIGH
static const double MESH_RESOLUTION = 0.02; // m

// Terrain extent: x, y in [-HALF_SIZE, HALF_SIZE]
static const double TERRAIN_SIZE = 16.0;               // m
static const double HALF_SIZE    = TERRAIN_SIZE / 2.0;
static const double EDGE_MARGIN  = 2.5;                // m — start recentring here

// Rover kinematics
static const double WHEEL_RADIUS = 0.305;  // m
static const double TRACK_WIDTH  = 0.56;   // m

// Random command distribution
static const double HOLD_MIN   = 1.0;   // s
static const double HOLD_MAX   = 3.0;   // s
static const double V_MIN      = 0.05;  // m/s
static const double V_MAX      = 0.40;  // m/s
static const double OMEGA_MAX  = 0.80;  // rad/s
static const double P_STRAIGHT = 0.20;  // probability omega = 0
static const double P_STOP     = 0.05;  // probability v = omega = 0
static const double RECENTER_GAIN = 1.0;  // rad/s per rad of heading error

// Simulation
static const double STEP_SIZE = 0.001;  // s

// =============================================================================
// Terrain callback: uniform, or bands along X (same layout as exp3)
// =============================================================================

class BandsCallback : public vehicle::SCMTerrain::SoilParametersCallback {
public:
    BandsCallback(double kphi_high, double kphi_low, double band_width)
        : m_high(kphi_high), m_low(kphi_low), m_bw(band_width) {}

    double KphiAt(double x) const {
        if (m_low == m_high) return m_high;
        int idx = (int)std::floor(x / m_bw);
        return (((idx % 2) + 2) % 2 == 0) ? m_high : m_low;
    }

    void Set(const ChVector3d& loc,
             double& Bekker_Kphi, double& Bekker_Kc,  double& Bekker_n,
             double& Mohr_cohesion, double& Mohr_friction,
             double& Janosi_shear,  double& elastic_K, double& damping_R) override {
        double kphi  = KphiAt(loc.x());
        double scale = kphi / m_high;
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
    double m_high, m_low, m_bw;
};

// =============================================================================
// Random command generator
// =============================================================================

struct Segment {
    double v = 0, omega = 0;
    double t_end = 0;
    int mode = 0;        // 0 = random, 1 = recentre (geofence)
};

class CommandGenerator {
public:
    explicit CommandGenerator(unsigned seed) : m_rng(seed) {}

    // New segment starting at time t; recentres if the rover is near the edge.
    Segment Next(double t, double px, double py, double heading) {
        Segment s;
        s.t_end = t + U(HOLD_MIN, HOLD_MAX);
        bool near_edge = std::max(std::abs(px), std::abs(py)) > HALF_SIZE - EDGE_MARGIN;
        if (near_edge) {
            // Turn toward the centre, at a random forward speed.
            double err = std::atan2(-py, -px) - heading;
            while (err >  M_PI) err -= 2.0 * M_PI;
            while (err < -M_PI) err += 2.0 * M_PI;
            s.mode  = 1;
            s.v     = U(V_MIN, V_MAX);
            s.omega = std::clamp(RECENTER_GAIN * err, -OMEGA_MAX, OMEGA_MAX);
            return s;
        }
        double r = U(0.0, 1.0);
        if (r < P_STOP) return s;                      // v = omega = 0
        s.v     = U(V_MIN, V_MAX);
        s.omega = (r < P_STOP + P_STRAIGHT) ? 0.0 : U(-OMEGA_MAX, OMEGA_MAX);
        return s;
    }

private:
    double U(double a, double b) { return std::uniform_real_distribution<double>(a, b)(m_rng); }
    std::mt19937 m_rng;
};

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
    const auto& pos_args = args.positional;
    if (pos_args.size() > 0) KPHI_HIGH  = std::stod(pos_args[0]);
    if (pos_args.size() > 1) KPHI_LOW   = std::stod(pos_args[1]);
    if (pos_args.size() > 2) BAND_WIDTH = std::stod(pos_args[2]);
    if (pos_args.size() > 3) SEED       = (unsigned)std::stoul(pos_args[3]);
    if (pos_args.size() > 4) DURATION   = std::stod(pos_args[4]);
    if (KPHI_LOW < 0) KPHI_LOW = KPHI_HIGH;
    const bool uniform = (KPHI_LOW == KPHI_HIGH);

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    std::cout << "Exp5 — random excitation\n"
              << "  kphi_high = " << KPHI_HIGH << "  kphi_low = " << KPHI_LOW
              << (uniform ? "  [UNIFORM]" : "") << "\n"
              << "  band_width = " << BAND_WIDTH << " m  seed = " << SEED
              << "  duration = " << DURATION << " s\n";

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
    // Terrain
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(TERRAIN_SIZE, TERRAIN_SIZE, MESH_RESOLUTION);
    auto soil_cb = chrono_types::make_shared<BandsCallback>(KPHI_HIGH, KPHI_LOW, BAND_WIDTH);
    mterrain.RegisterSoilParametersCallback(soil_cb);
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover — origin, random start heading (seeded)
    // ------------------------------------------------------------------
    std::mt19937 start_rng(SEED + 7919);
    double start_heading = std::uniform_real_distribution<double>(-M_PI, M_PI)(start_rng);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(ChVector3d(0, 0, 0.35),
                                         QuatFromAngleZ(start_heading), {});
    rover->AddActiveDomainesAndCollisions(mterrain);
    sim_tools::CheckWheelOrder(*rover);

    // ------------------------------------------------------------------
    // Logger
    // ------------------------------------------------------------------
    std::ostringstream stem;
    stem << "exp5_kphi" << std::fixed << std::setprecision(0) << KPHI_HIGH << "_" << KPHI_LOW
         << "_bw" << std::setprecision(1) << BAND_WIDTH << "_seed" << SEED;
    sim_tools::ExperimentLogger logger(stem.str(), args,
        {"segment_idx", "mode", "kphi_at_rover", "kphi_high", "kphi_low",
         "band_width", "seed"});
    if (!logger.IsOpen()) return 1;

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer   print_timer(2.0);
    CommandGenerator gen(SEED);
    Segment seg;            // starts as a zero command; first segment drawn at t = 0
    seg.t_end = 0.0;
    int seg_idx = -1;

    while (!g_terminate_requested.load() && sys.GetChTime() < DURATION) {
        double time = sys.GetChTime();
        sim_tools::RoverSample s = sampler.Sample();

        if (time >= seg.t_end) {
            seg = gen.Next(time, s.pos.x(), s.pos.y(), s.heading);
            seg_idx++;
        }

        double v_right = (seg.v + seg.omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (seg.v - seg.omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        const std::array<double, 4> wheel_cmd = {v_left, v_right, v_left, v_right};
        for (int i = 0; i < 4; i++)
            rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        double kphi_at_rover = soil_cb->KphiAt(s.pos.x());

        if (logger.Due(time))
            logger.Write(time, s, seg.v, seg.omega, wheel_cmd,
                         {seg_idx, seg.mode, kphi_at_rover, KPHI_HIGH, KPHI_LOW,
                          BAND_WIDTH, (int)SEED});

        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s]"
                      << " seg=" << seg_idx << (seg.mode ? " (recentre)" : "")
                      << " cmd=(" << std::setprecision(2) << seg.v << ", " << seg.omega << ")"
                      << " act=(" << s.twist.v_fwd << ", " << s.twist.omega << ")"
                      << " pos=(" << s.pos.x() << ", " << s.pos.y() << ")"
                      << " kphi=" << std::setprecision(0) << kphi_at_rover << "\n";

        sys.DoStepDynamics(STEP_SIZE);
    }

    std::cout << "Done. " << seg_idx + 1 << " segments. Log saved to: "
              << logger.Path() << "\n";
    rclcpp::shutdown();
    return 0;
}
