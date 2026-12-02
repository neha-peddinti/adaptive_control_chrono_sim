// =============================================================================
// Exp7 — track a fixed geometric path (straight / circle / figure-eight) over
// a soil map, for qualitative model comparisons (knode/shape_figures.py).
//
// Usage:
//   exp7_shape_paths <map_csv> <shape> <x> <y> <heading_deg> <size> [v] [duration_s]
//     shape     straight  : starts at (x, y), heading_deg, size = length (m)
//               circle    : starts at (x, y) heading heading_deg, radius size,
//                           counter-clockwise (centre is size to the left)
//               figure8   : starts at the crossing (x, y) heading heading_deg;
//                           first loop CCW (left), second CW (right), radius size
//     v         cruise speed command (m/s, default 0.25)
//     duration  seconds (default 33: ~3 s settling + 30 s of driving)
//
// Pure pursuit on the path polyline (closest point, then lookahead along the
// path); closed shapes loop.  Logs the same columns as exp6 (so the knode
// loaders work) plus the target point.  Output:
//   data_collection/logs/exp7_<shape>_<map>.csv
// =============================================================================

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

#include "rclcpp/rclcpp.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/ExperimentLogger.h"
#include "sim_tools/StiffnessGridMap.h"

using namespace chrono;

static const double MESH_RESOLUTION = 0.02;   // m
static const double WHEEL_RADIUS    = 0.305;  // m
static const double TRACK_WIDTH     = 0.56;   // m
static const double STEP_SIZE       = 0.001;  // s
static const double ABORT_MARGIN    = 0.4;    // m from the map edge -> end the run
static const double LOOKAHEAD       = 0.6;    // m
static const double PATH_SPACING    = 0.02;   // m between polyline points
static const double V_CMD_MAX = 0.45;         // m/s
static const double OMEGA_MAX = 1.5;          // rad/s
static const double K_W_NOMINAL = 0.28;       // achieved / commanded yaw rate (as exp6)

struct Path {
    std::vector<double> x, y;
    bool closed = false;
};

static Path MakePath(const std::string& shape, double x0, double y0, double h, double size) {
    std::vector<double> lx, ly;   // local frame, start at the origin
    if (shape == "straight") {
        // twice the requested length so the rover never runs out of path
        int n = (int)std::ceil(2.0 * size / PATH_SPACING);
        for (int i = 0; i <= n; i++) { lx.push_back(i * PATH_SPACING); ly.push_back(0.0); }
    } else if (shape == "circle") {
        // start at the origin heading +x, centre at (0, size): counter-clockwise
        int n = (int)std::ceil(2 * M_PI * size / PATH_SPACING);
        for (int i = 0; i < n; i++) {
            double p = 2 * M_PI * i / n;
            lx.push_back(size * std::sin(p)); ly.push_back(size - size * std::cos(p));
        }
    } else if (shape == "figure8") {
        // start at the crossing heading +x: first loop CCW around (0, size),
        // then CW around (0, -size); tangent is continuous at the crossing
        int n = (int)std::ceil(2 * M_PI * size / PATH_SPACING);
        for (int i = 0; i < n; i++) {
            double p = 2 * M_PI * i / n;
            lx.push_back(size * std::sin(p)); ly.push_back(size - size * std::cos(p));
        }
        for (int i = 0; i < n; i++) {
            double p = 2 * M_PI * i / n;
            lx.push_back(size * std::sin(p)); ly.push_back(-size + size * std::cos(p));
        }
    } else {
        throw std::runtime_error("shape must be straight, circle or figure8");
    }
    Path P;
    P.closed = shape != "straight";
    const double c = std::cos(h), s = std::sin(h);
    for (size_t i = 0; i < lx.size(); i++) {
        P.x.push_back(x0 + c * lx[i] - s * ly[i]);
        P.y.push_back(y0 + s * lx[i] + c * ly[i]);
    }
    return P;
}

static double WrapAngle(double a) {
    while (a >  M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

int main(int argc, char* argv[]) {
    sim_tools::CommonArgs args = sim_tools::ParseCommonArgs(argc, argv);
    const auto& pa = args.positional;
    if (pa.size() < 6) {
        std::cerr << "usage: exp7_shape_paths <map_csv> <straight|circle|figure8> <x> <y> "
                     "<heading_deg> <size> [v] [duration_s]\n";
        return 1;
    }
    std::filesystem::path map_path(pa[0]);
    if (map_path.is_relative()) map_path = sim_tools::PackagePath(pa[0]);
    const std::string map_name = map_path.stem().string();
    const std::string shape = pa[1];
    const double px0 = std::stod(pa[2]), py0 = std::stod(pa[3]);
    const double h0 = std::stod(pa[4]) * M_PI / 180.0, size = std::stod(pa[5]);
    const double v_cruise = pa.size() > 6 ? std::stod(pa[6]) : 0.25;
    const double duration = pa.size() > 7 ? std::stod(pa[7]) : 33.0;

    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    auto grid = std::make_shared<const sim_tools::StiffnessGridMap>(map_path.string());
    sim_tools::MapSoilConstants soil;
    const double half_x = 0.5 * (grid->x_max() - grid->x_min());
    const double half_y = 0.5 * (grid->y_max() - grid->y_min());
    const double cx = 0.5 * (grid->x_max() + grid->x_min());
    const double cy = 0.5 * (grid->y_max() + grid->y_min());
    auto edge_dist = [&](double x, double y) {
        return std::min(half_x - std::abs(x - cx), half_y - std::abs(y - cy));
    };

    Path path = MakePath(shape, px0, py0, h0, size);
    const int N = (int)path.x.size();
    for (int i = 0; i < N; i++)
        if (edge_dist(path.x[i], path.y[i]) < ABORT_MARGIN + 0.3 && (shape != "straight" || i * PATH_SPACING <= size)) {
            std::cerr << "path leaves the map at (" << path.x[i] << ", " << path.y[i] << ")\n";
            return 1;
        }
    std::cout << "Exp7 — " << shape << " on " << map_name << ", start (" << px0 << ", " << py0
              << "), heading " << pa[4] << " deg, size " << size << " m, v " << v_cruise
              << " m/s, " << duration << " s\n";

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    sys.SetNumThreads(4, 1, 1);
    collsys->SetNumThreads(4);
    sys.SetCollisionSystem(collsys);
    sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);

    vehicle::SCMTerrain mterrain(&sys);
    mterrain.SetReferenceFrame(ChCoordsys<>(ChVector3d(cx, cy, 0), QUNIT));
    mterrain.Initialize(2 * half_x, 2 * half_y, MESH_RESOLUTION);
    auto soil_cb = chrono_types::make_shared<sim_tools::MapSoilCallback>(grid, soil);
    mterrain.RegisterSoilParametersCallback(soil_cb);
    mterrain.EnableBulldozing(false);

    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(ChVector3d(px0, py0, 0.35), QuatFromAngleZ(h0), {});
    rover->AddActiveDomainesAndCollisions(mterrain);
    sim_tools::CheckWheelOrder(*rover);

    std::ostringstream stem;
    stem << "exp7_" << shape << "_" << map_name;
    sim_tools::ExperimentLogger logger(stem.str(), args,
        {"mode", "leg_idx", "wp_x", "wp_y", "v_leg",
         "kphi_at_rover", "kphi_w0", "kphi_w1", "kphi_w2", "kphi_w3",
         "level_w0", "level_w1", "level_w2", "level_w3",
         "edge_dist", "map", "seed", "path_idx", "cross_track"});
    if (!logger.IsOpen()) return 1;

    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer print_timer(2.0);
    int idx = 0, laps = 0;
    const int search = (int)std::ceil(1.5 / PATH_SPACING);
    const int ahead = (int)std::ceil(LOOKAHEAD / PATH_SPACING);
    std::string end_reason = "duration reached";

    while (!g_terminate_requested.load() && sys.GetChTime() < duration) {
        double time = sys.GetChTime();
        sim_tools::RoverSample s = sampler.Sample();
        double px = s.pos.x(), py = s.pos.y();
        double ed = edge_dist(px, py);
        if (ed < ABORT_MARGIN) { end_reason = "left the map"; break; }

        // closest path point in a forward window
        int best = idx; double bd = 1e9;
        for (int k = 0; k <= search; k++) {
            int j = idx + k;
            if (path.closed) j %= N; else if (j >= N) break;
            double d = std::hypot(path.x[j] - px, path.y[j] - py);
            if (d < bd) { bd = d; best = j; }
        }
        if (path.closed && best < idx) laps++;
        idx = best;
        int tgt = idx + ahead;
        tgt = path.closed ? tgt % N : std::min(tgt, N - 1);

        double alpha = WrapAngle(std::atan2(path.y[tgt] - py, path.x[tgt] - px) - s.heading);
        double cmd_v = std::clamp(v_cruise, 0.0, V_CMD_MAX);
        double cmd_w = std::clamp(cmd_v * 2.0 * std::sin(alpha) / LOOKAHEAD / K_W_NOMINAL,
                                  -OMEGA_MAX, OMEGA_MAX);

        double v_right = (cmd_v + cmd_w * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd_v - cmd_w * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        const std::array<double, 4> wheel_cmd = {v_left, v_right, v_left, v_right};
        for (int i = 0; i < 4; i++) rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        if (logger.Due(time)) {
            double kw[4], lw[4];
            for (int i = 0; i < 4; i++) {
                ChVector3d wp = rover->m_wheels[i]->GetPos();
                kw[i] = soil_cb->KphiAt(wp.x(), wp.y());
                lw[i] = soil_cb->LevelAt(wp.x(), wp.y());
            }
            logger.Write(time, s, cmd_v, cmd_w, wheel_cmd,
                         {0, laps, path.x[tgt], path.y[tgt], v_cruise,
                          soil_cb->KphiAt(px, py), kw[0], kw[1], kw[2], kw[3],
                          lw[0], lw[1], lw[2], lw[3], ed, map_name, 0, idx, bd});
        }
        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s] pos=("
                      << std::setprecision(2) << px << ", " << py << ") idx=" << idx
                      << " xtrack=" << bd << " cmd=(" << cmd_v << ", " << cmd_w << ")\n";

        sys.DoStepDynamics(STEP_SIZE);
    }

    const bool interrupted = g_terminate_requested.load();
    if (interrupted) end_reason = "interrupted";
    std::cout << "Done (" << end_reason << ") at t=" << sys.GetChTime()
              << " s. Log saved to: " << logger.Path() << "\n";
    rclcpp::shutdown();
    return interrupted ? 2 : 0;
}
