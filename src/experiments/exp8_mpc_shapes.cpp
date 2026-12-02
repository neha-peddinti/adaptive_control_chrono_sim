// =============================================================================
// Exp8 — closed-loop MPC on fixed shapes: KNODE model vs f_known (diff drive).
//
// Usage:
//   exp8_mpc_shapes <model_dir> <knode|fknown> <map_csv> <shape> <x> <y> <heading_deg> <size>
//                   [v_ref=0.25] [duration_s=33]
//     model_dir  knode/models/<name> (needs model.txt: knode/export_model.py)
//     knode      MPC predicts with f_known + the network (context from the last 0.5 s)
//     fknown     same MPC, same settings, f_known alone (first-order diff drive)
//     shape ...  as exp7_shape_paths (straight / circle / figure8)
//
// Reference: a TIMED trajectory along the path, arc length v_ref * (t - T_REF0),
// so the controller has to keep pace (slip) as well as stay on the path.
// MPC: MPPI, 2 s horizon, commands piecewise constant over 0.1 s blocks,
// replanned every 0.1 s from the measured twist and pose.
//
// Output: data_collection/logs/exp8_<ctrl>_<shape>_<map>.csv   (exp6 columns + MPC)
//         data_collection/logs/exp8_<ctrl>_<shape>_<map>_pred.csv  (2 s plans, every 1 s)
// =============================================================================

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

#include "rclcpp/rclcpp.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/ExperimentLogger.h"
#include "sim_tools/StiffnessGridMap.h"
#include "sim_tools/KnodeMPC.h"

using namespace chrono;

static const double MESH_RESOLUTION = 0.02;   // m
static const double WHEEL_RADIUS    = 0.305;  // m  (must match knode/data.py)
static const double TRACK_WIDTH     = 0.56;   // m
static const double STEP_SIZE       = 0.001;  // s
static const double ABORT_MARGIN    = 0.4;    // m
static const double PATH_SPACING    = 0.01;   // m
static const double T_REF0          = 1.0;    // s, reference starts moving (rover settled)

// ---------------------------------------------------------------- path
struct Path {
    std::vector<double> x, y, s;   // s = arc length at each point
    bool closed = false;
    double length = 0;

    void Finish() {
        s.assign(x.size(), 0.0);
        for (size_t i = 1; i < x.size(); i++) s[i] = s[i - 1] + std::hypot(x[i] - x[i - 1], y[i] - y[i - 1]);
        length = s.back() + (closed ? std::hypot(x[0] - x.back(), y[0] - y.back()) : 0.0);
    }
    // [x, y, tangent heading] at arc length a (wraps for closed paths)
    std::array<double, 3> At(double a) const {
        if (closed) a = std::fmod(std::fmod(a, length) + length, length);
        a = std::clamp(a, 0.0, s.back());
        size_t i = std::upper_bound(s.begin(), s.end(), a) - s.begin();
        i = std::clamp<size_t>(i, 1, x.size() - 1);
        double f = (a - s[i - 1]) / std::max(1e-12, s[i] - s[i - 1]);
        return {x[i - 1] + f * (x[i] - x[i - 1]), y[i - 1] + f * (y[i] - y[i - 1]),
                std::atan2(y[i] - y[i - 1], x[i] - x[i - 1])};
    }
};

static Path MakePath(const std::string& shape, double x0, double y0, double h, double size) {
    std::vector<double> lx, ly;
    if (shape == "straight") {
        int n = (int)std::ceil(2.0 * size / PATH_SPACING);
        for (int i = 0; i <= n; i++) { lx.push_back(i * PATH_SPACING); ly.push_back(0.0); }
    } else if (shape == "circle" || shape == "figure8") {
        int n = (int)std::ceil(2 * M_PI * size / PATH_SPACING);
        for (int i = 0; i < n; i++) {
            double p = 2 * M_PI * i / n;
            lx.push_back(size * std::sin(p)); ly.push_back(size - size * std::cos(p));
        }
        if (shape == "figure8")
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
    P.Finish();
    return P;
}

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

int main(int argc, char* argv[]) {
    sim_tools::CommonArgs args = sim_tools::ParseCommonArgs(argc, argv);
    const auto& pa = args.positional;
    if (pa.size() < 8) {
        std::cerr << "usage: exp8_mpc_shapes <model_dir> <knode|fknown> <map_csv> "
                     "<straight|circle|figure8> <x> <y> <heading_deg> <size> [v_ref] [duration_s]\n";
        return 1;
    }
    std::filesystem::path model_dir(pa[0]);
    if (model_dir.is_relative()) model_dir = sim_tools::PackagePath(pa[0]);
    const std::string ctrl = pa[1];
    if (ctrl != "knode" && ctrl != "fknown") { std::cerr << "controller must be knode or fknown\n"; return 1; }
    std::filesystem::path map_path(pa[2]);
    if (map_path.is_relative()) map_path = sim_tools::PackagePath(pa[2]);
    const std::string map_name = map_path.stem().string();
    const std::string shape = pa[3];
    const double px0 = std::stod(pa[4]), py0 = std::stod(pa[5]);
    const double h0 = std::stod(pa[6]) * M_PI / 180.0, size = std::stod(pa[7]);
    const double v_ref = pa.size() > 8 ? std::stod(pa[8]) : 0.25;
    const double duration = pa.size() > 9 ? std::stod(pa[9]) : 33.0;

    sim_tools::KnodeModel model;
    model.Load((model_dir / "model.txt").string());
    model.use_nn = ctrl == "knode";
    sim_tools::MPPIConfig cfg;
    sim_tools::MPPI mpc(model, cfg, 1);
    const int n_ctx = std::max(1, (int)std::lround(model.ctx_s / model.dt));
    const int log_every = (int)std::lround(model.dt / STEP_SIZE);           // feature sample = 50 Hz
    const int plan_every = (int)std::lround(cfg.block_s / STEP_SIZE);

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
    const double arc_end = v_ref * (duration - T_REF0);
    for (double a = 0; a <= std::min(arc_end, path.closed ? path.length : arc_end); a += 0.05) {
        auto r = path.At(a);
        if (edge_dist(r[0], r[1]) < ABORT_MARGIN + 0.3) {
            std::cerr << "path leaves the map at (" << r[0] << ", " << r[1] << ")\n";
            return 1;
        }
    }
    std::cout << "Exp8 — MPC (" << ctrl << ", model " << model_dir.filename().string() << ") " << shape
              << " on " << map_name << ", v_ref " << v_ref << " m/s, " << duration << " s, horizon "
              << cfg.horizon_s << " s, context " << model.feats.size() << " features\n";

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
    stem << "exp8_" << ctrl << "_" << shape << "_" << map_name;
    sim_tools::ExperimentLogger logger(stem.str(), args,
        {"mode", "leg_idx", "wp_x", "wp_y", "v_leg",
         "kphi_at_rover", "kphi_w0", "kphi_w1", "kphi_w2", "kphi_w3",
         "level_w0", "level_w1", "level_w2", "level_w3",
         "edge_dist", "map", "seed",
         "controller", "ref_x", "ref_y", "ref_heading", "track_err", "mpc_cost", "solve_ms"});
    if (!logger.IsOpen()) return 1;
    std::ofstream pred_file(sim_tools::LogsDir() + "/" + stem.str() + "_pred.csv");
    pred_file << "t_plan,k,x,y,heading\n" << std::setprecision(8);

    // feature value for a context feature name (must match knode/data.py)
    auto feature = [&](const std::string& f, const sim_tools::RoverSample& s) -> double {
        const double v = s.twist.v_fwd, w = s.twist.omega;
        if (f == "slip_left")
            return WHEEL_RADIUS * (s.wheel_ang_vel[0] + s.wheel_ang_vel[2]) / 2 - (v - w * TRACK_WIDTH / 2);
        if (f == "slip_right")
            return WHEEL_RADIUS * (s.wheel_ang_vel[1] + s.wheel_ang_vel[3]) / 2 - (v + w * TRACK_WIDTH / 2);
        if (f.size() == 9 && f.rfind("_torque") == 2) return s.wheel_torque[f[1] - '0'];
        if (f.size() == 10 && f.rfind("_ang_vel") == 2) return s.wheel_ang_vel[f[1] - '0'];
        if (f.rfind("level_w", 0) == 0) {
            ChVector3d wp = rover->m_wheels[f[7] - '0']->GetPos();
            return soil_cb->LevelAt(wp.x(), wp.y());
        }
        throw std::runtime_error("unknown context feature " + f);
    };

    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer print_timer(2.0);
    std::deque<std::vector<double>> ctx_buf;
    std::array<double, 2> cmd{0, 0};
    double last_cost = 0, last_ms = 0;
    std::array<double, 3> ref_now{px0, py0, h0};
    std::string end_reason = "duration reached";
    std::vector<std::array<double, 3>> ref(mpc.Steps()), pred;
    double solve_total = 0; int n_solves = 0;

    for (long step = 0; !g_terminate_requested.load() && sys.GetChTime() < duration; step++) {
        const double time = step * STEP_SIZE;
        sim_tools::RoverSample s = sampler.Sample();
        const double px = s.pos.x(), py = s.pos.y();
        const double ed = edge_dist(px, py);
        if (ed < ABORT_MARGIN) { end_reason = "left the map"; break; }

        auto ref_at = [&](double t) { return path.At(v_ref * std::max(0.0, t - T_REF0)); };
        ref_now = ref_at(time);

        if (step % log_every == 0) {
            std::vector<double> z;
            for (const auto& f : model.feats) z.push_back(feature(f, s));
            ctx_buf.push_back(z);
            if ((int)ctx_buf.size() > n_ctx) ctx_buf.pop_front();
        }

        if (step % plan_every == 0) {
            std::vector<double> ctx(model.feats.size(), 0.0);
            for (const auto& z : ctx_buf)
                for (size_t j = 0; j < z.size(); j++) ctx[j] += z[j] / ctx_buf.size();
            for (int k = 0; k < mpc.Steps(); k++) ref[k] = ref_at(time + (k + 1) * model.dt);
            const double s0[3] = {s.twist.v_fwd, s.twist.v_lat, s.twist.omega};
            const double p0[3] = {px, py, s.heading};
            auto t0 = std::chrono::steady_clock::now();
            cmd = mpc.Solve(s0, p0, ctx, ref, &pred, &last_cost);
            last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            solve_total += last_ms; n_solves++;
            if (step % 1000 == 0)
                for (size_t k = 0; k < pred.size(); k++)
                    pred_file << time << "," << k + 1 << "," << pred[k][0] << "," << pred[k][1] << ","
                              << pred[k][2] << "\n";
        }

        double v_right = (cmd[0] + cmd[1] * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd[0] - cmd[1] * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        const std::array<double, 4> wheel_cmd = {v_left, v_right, v_left, v_right};
        for (int i = 0; i < 4; i++) rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        const double err = std::hypot(px - ref_now[0], py - ref_now[1]);
        if (logger.Due(time)) {
            double kw[4], lw[4];
            for (int i = 0; i < 4; i++) {
                ChVector3d wp = rover->m_wheels[i]->GetPos();
                kw[i] = soil_cb->KphiAt(wp.x(), wp.y());
                lw[i] = soil_cb->LevelAt(wp.x(), wp.y());
            }
            logger.Write(time, s, cmd[0], cmd[1], wheel_cmd,
                         {0, 0, ref_now[0], ref_now[1], v_ref,
                          soil_cb->KphiAt(px, py), kw[0], kw[1], kw[2], kw[3],
                          lw[0], lw[1], lw[2], lw[3], ed, map_name, 0,
                          ctrl, ref_now[0], ref_now[1], ref_now[2], err, last_cost, last_ms});
        }
        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s] pos=("
                      << std::setprecision(2) << px << ", " << py << ") err=" << std::setprecision(3) << err
                      << " cmd=(" << cmd[0] << ", " << cmd[1] << ") act=(" << s.twist.v_fwd << ", "
                      << s.twist.omega << ") solve=" << std::setprecision(0) << last_ms << "ms\n";

        sys.DoStepDynamics(STEP_SIZE);
    }

    const bool interrupted = g_terminate_requested.load();
    if (interrupted) end_reason = "interrupted";
    std::cout << "Done (" << end_reason << ") at t=" << sys.GetChTime() << " s, mean solve "
              << (n_solves ? solve_total / n_solves : 0) << " ms. Log: " << logger.Path() << "\n";
    rclcpp::shutdown();
    return interrupted ? 2 : 0;
}
