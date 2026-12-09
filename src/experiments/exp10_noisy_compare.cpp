// =============================================================================
// Exp10 — common closed-loop comparison of the twist models under sensor noise.
//
// Every mode uses the same controller: pure pursuit (the original diff-drive
// controller) + an MPPI corrector that adds a twist correction du (exp9).  The
// modes differ ONLY in the corrector's prediction model:
//     base     pure pursuit alone (no corrector)
//     fknown   f_known: first-order lag + gain twist model (tau, k from knode/f_known.json)  <- shared baseline
//     dob      f_known + d_hat, d_hat from a disturbance observer on the measured twist
//     knode    f_known + KNODE residual network (proprioceptive context)
//
// Unlike exp9 (ground-truth feedback), the controller only sees simulated
// sensors (include/sim_tools/SensorModels.h, values from baselines/configs/sensors.yaml):
// quantised encoders, tilt-compensated gyro heading rate with bias + drift, delayed visual odometry with scale
// error, noisy torque.  The pose fed back is dead-reckoned (gyro + VO); the twist
// fed to the MPC, the DOB and the KNODE context are all built from measurements.
// Errors are scored against the ground-truth pose.
//
// Timeline: wheels held for T_REF0 = 2 s (1 s settling onto the soil, then 1 s
// standstill gyro bias calibration), the timed reference (arc length
// v_ref * (t - T_REF0)) starts at T_REF0, correctors start at T_CORR = 4 s, and
// the run ends at <duration> (time based).
//
// Usage:
//   exp10_noisy_compare <model_dir> <base|fknown|dob|knode> <map_csv> <shape> <x> <y> <heading_deg> <size>
//                       [v_ref=0.25] [duration_s=33] [--noise S=1] [--seed N=42] [--dob-alpha A=2]
//                       [--gyro adis16470|placeholder]  (gyro noise preset, see SensorModels.h)
//                       [--run-id ID]
//
// Output: data_collection/logs/exp10_<mode>_<shape>_<map>[_<run_id>].csv (+ _pred.csv)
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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/ExperimentLogger.h"
#include "sim_tools/StiffnessGridMap.h"
#include "sim_tools/KnodeMPC.h"
#include "sim_tools/SensorModels.h"

using namespace chrono;

static const double MESH_RESOLUTION = 0.02;   // m
static const double WHEEL_RADIUS    = 0.305;  // m  (must match knode/data.py)
static const double TRACK_WIDTH     = 0.56;   // m
static const double STEP_SIZE       = 0.001;  // s
static const double ABORT_MARGIN    = 0.4;    // m
static const double PATH_SPACING    = 0.02;   // m (as exp7)
static const double LOOKAHEAD       = 0.6;    // m, pure pursuit (as exp7)
static const double K_W_NOMINAL     = 0.28;   // achieved / commanded yaw rate (as exp7)
static const double T_SETTLE        = 1.0;    // s, wheels held, rover drops onto the soil (not used for calibration)
                                              // calibration uses SensorModels StaticGyro: SCM soil lets a braked rover creep
static const double T_REF0          = 2.0;    // s, wheels held until here; [T_SETTLE, T_REF0) = gyro bias calibration; reference starts here
static const double T_CORR          = 4.0;    // s, correctors start (2 s of driving in the context)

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
    if (shape.size() > 4 && shape.substr(shape.size() - 4) == ".csv") {
        // open path in world coordinates (x,y per line, one header line), e.g. knode/make_switchback.py
        std::filesystem::path fp(shape);
        if (fp.is_relative()) fp = sim_tools::PackagePath(shape);
        std::ifstream f(fp);
        if (!f) throw std::runtime_error("cannot open path file " + fp.string());
        Path P;
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            double px, py; char c;
            std::istringstream ss(line);
            if (ss >> px >> c >> py) { P.x.push_back(px); P.y.push_back(py); }
        }
        if (P.x.size() < 2) throw std::runtime_error("path file has fewer than 2 points");
        P.closed = false;
        P.Finish();
        return P;
    }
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
        throw std::runtime_error("shape must be straight, circle, figure8 or a path .csv");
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

// Pure pursuit as in exp7: closest point in a forward window, target LOOKAHEAD ahead.
struct BaseController {
    const Path* path;
    double v_ref;
    int search = (int)std::ceil(1.5 / PATH_SPACING), ahead = (int)std::ceil(LOOKAHEAD / PATH_SPACING);
    void operator()(const double* p, int& idx, double* u) const {
        const int N = (int)path->x.size();
        int best = idx; double bd = 1e18;
        for (int k = 0; k <= search; k++) {
            int j = idx + k;
            if (path->closed) j %= N; else if (j >= N) break;
            double d = (path->x[j] - p[0]) * (path->x[j] - p[0]) + (path->y[j] - p[1]) * (path->y[j] - p[1]);
            if (d < bd) { bd = d; best = j; }
        }
        idx = best;
        int tgt = path->closed ? (idx + ahead) % N : std::min(idx + ahead, N - 1);
        double alpha = std::remainder(std::atan2(path->y[tgt] - p[1], path->x[tgt] - p[0]) - p[2], 2 * M_PI);
        u[0] = v_ref;
        u[1] = std::clamp(v_ref * 2.0 * std::sin(alpha) / LOOKAHEAD / K_W_NOMINAL, -1.5, 1.5);
    }
};

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

int main(int argc, char* argv[]) {
    sim_tools::CommonArgs args = sim_tools::ParseCommonArgs(argc, argv);
    double noise_scale = 1.0, dob_alpha = 2.0;
    unsigned noise_seed = 42;
    std::string gyro = "adis16470";
    std::vector<std::string> pa;
    for (size_t i = 0; i < args.positional.size(); i++) {
        const std::string& s = args.positional[i];
        const bool has = i + 1 < args.positional.size();
        if (s == "--noise" && has) noise_scale = std::stod(args.positional[++i]);
        else if (s == "--seed" && has) noise_seed = (unsigned)std::stoul(args.positional[++i]);
        else if (s == "--dob-alpha" && has) dob_alpha = std::stod(args.positional[++i]);
        else if (s == "--gyro" && has) gyro = args.positional[++i];
        else pa.push_back(s);
    }
    if (pa.size() < 8) {
        std::cerr << "usage: exp10_noisy_compare <model_dir> <base|fknown|dob|knode> <map_csv> "
                     "<straight|circle|figure8|path.csv> <x> <y> <heading_deg> <size> [v_ref] [duration_s] "
                     "[--noise S] [--seed N] [--dob-alpha A] [--gyro adis16470|placeholder] [--run-id ID]\n";
        return 1;
    }
    std::filesystem::path model_dir(pa[0]);
    if (model_dir.is_relative()) model_dir = sim_tools::PackagePath(pa[0]);
    const std::string ctrl = pa[1];
    if (ctrl != "knode" && ctrl != "fknown" && ctrl != "dob" && ctrl != "base") {
        std::cerr << "mode must be base, fknown, dob or knode\n"; return 1;
    }
    std::filesystem::path map_path(pa[2]);
    if (map_path.is_relative()) map_path = sim_tools::PackagePath(pa[2]);
    const std::string map_name = map_path.stem().string();
    const std::string shape_arg = pa[3];
    const bool path_file = shape_arg.size() > 4 && shape_arg.substr(shape_arg.size() - 4) == ".csv";
    const std::string shape = path_file ? std::filesystem::path(shape_arg).stem().string() : shape_arg;
    const double px0 = std::stod(pa[4]), py0 = std::stod(pa[5]);
    const double h0 = std::stod(pa[6]) * M_PI / 180.0, size = std::stod(pa[7]);
    const double v_ref = pa.size() > 8 ? std::stod(pa[8]) : 0.25;
    const double duration = pa.size() > 9 ? std::stod(pa[9]) : 33.0;

    sim_tools::KnodeModel model;
    model.Load((model_dir / "model.txt").string());
    model.use_nn = ctrl == "knode";
    sim_tools::MPPIConfig cfg;
    cfg.sigma_v = 0.05; cfg.sigma_w = 0.4;   // exploration around du = 0
    cfg.w_corr_v = 40.0; cfg.w_corr_w = 2.0;  // corrections must pay for themselves
    sim_tools::MPPI mpc(model, cfg, 1);
    const int n_ctx = std::max(1, (int)std::lround(model.ctx_s / model.dt));
    const int sense_every = (int)std::lround(model.dt / STEP_SIZE);         // sensors + features at 50 Hz
    const int plan_every = (int)std::lround(cfg.block_s / STEP_SIZE);

    sim_tools::SensorConfig scfg;
    if (!scfg.SetGyroPreset(gyro)) { std::cerr << "--gyro must be adis16470 or placeholder\n"; return 1; }
    sim_tools::Sensors sensors(scfg, noise_scale, noise_seed, model.dt);
    const int lat = sensors.LatencySamples();
    sim_tools::PoseEstimator est(px0, py0, h0, model.dt, lat);
    sim_tools::TwistDOB dob(model.tau_v, model.k_v, model.tau_w, model.k_w, dob_alpha, model.dt);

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

    Path path = MakePath(shape_arg, px0, py0, h0, size);
    BaseController base{&path, v_ref};
    mpc.SetBasePolicy(base);
    int path_idx = 0;
    const double arc_end = v_ref * (duration - T_REF0);
    for (double a = 0; a <= std::min(arc_end, path.closed ? path.length : arc_end); a += 0.05) {
        auto r = path.At(a);
        if (edge_dist(r[0], r[1]) < ABORT_MARGIN + 0.3) {
            std::cerr << "path leaves the map at (" << r[0] << ", " << r[1] << ")\n";
            return 1;
        }
    }
    std::cout << "Exp10 — " << ctrl << " (model " << model_dir.filename().string() << ") " << shape
              << " on " << map_name << ", v_ref " << v_ref << " m/s, " << duration << " s, noise x"
              << noise_scale << " seed " << noise_seed << ", VO scale " << sensors.VOScale()
              << ", gyro " << gyro << " (bias " << sensors.GyroBias() << ")" << (ctrl == "dob" ? ", DOB alpha " + std::to_string(dob_alpha) : "")
              << "\n";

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
    stem << "exp10_" << ctrl << "_" << shape << "_" << map_name;
    sim_tools::ExperimentLogger logger(stem.str(), args,
        {"mode", "kphi_at_rover", "kphi_w0", "kphi_w1", "kphi_w2", "kphi_w3",
         "level_w0", "level_w1", "level_w2", "level_w3", "edge_dist", "map", "noise_scale", "noise_seed",
         "ref_x", "ref_y", "ref_heading", "track_err", "track_err_est",
         "x_est", "y_est", "heading_est", "est_err",
         "meas_v", "meas_v_lat", "meas_omega", "dob_v", "dob_v_lat", "dob_omega",
         "mpc_cost", "solve_ms", "nom_v", "nom_omega", "corr_v", "corr_omega", "path_idx"});
    if (!logger.IsOpen()) return 1;
    const std::string log_path = logger.Path();
    std::ofstream pred_file(log_path.substr(0, log_path.size() - 4) + "_pred.csv");
    pred_file << "t_plan,k,x,y,heading\n" << std::setprecision(8);

    sim_tools::RoverSampler sampler(*rover, mterrain, WHEEL_RADIUS);
    sim_tools::PrintTimer print_timer(5.0);
    std::deque<std::vector<double>> ctx_buf;
    // Per-sample histories (index = sample), oldest first, for aligning the
    // delayed VO with the encoder / gyro / command of the same instant.
    struct Hist { std::array<double, 4> enc; double gyro_c; std::array<double, 2> cmd; };
    std::deque<Hist> hist;
    std::array<double, 3> meas_prev{0, 0, 0}, meas_tw{0, 0, 0};   // aligned measured twist (VO time)
    bool have_meas_prev = false, calibrated = false;
    sim_tools::Measurement meas;
    std::array<double, 2> cmd{0, 0}, corr{0, 0};
    double u_nom[2] = {0, 0};
    double last_cost = 0, last_ms = 0;
    std::array<double, 3> ref_now{px0, py0, h0};
    std::string end_reason = "duration reached";
    std::vector<std::array<double, 3>> ref(mpc.Steps()), pred;
    double solve_total = 0; int n_solves = 0;

    for (long step = 0; !g_terminate_requested.load() && sys.GetChTime() < duration; step++) {
        const double time = step * STEP_SIZE;
        sim_tools::RoverSample s = sampler.Sample();            // ground truth: scoring + logging only
        const double px = s.pos.x(), py = s.pos.y();
        const double ed = edge_dist(px, py);
        if (ed < ABORT_MARGIN) { end_reason = "left the map"; break; }

        auto ref_at = [&](double t) { return path.At(v_ref * std::max(0.0, t - T_REF0)); };
        ref_now = ref_at(time);
        const bool driving = time >= T_REF0 - 1e-9;

        if (step % sense_every == 0) {
            std::array<double, 4> ang;
            for (int i = 0; i < 4; i++) ang[i] = rover->m_wheel_motors[i]->GetMotorAngle();
            // Heading rate as given by a 3-axis IMU with tilt compensation (roll/pitch from the
            // accelerometers): the world-vertical component of the body angular velocity.  A
            // single body-z gyro is not used: on soft soil the chassis rolls/pitches and its
            // integral drifts ~0.2 deg/s from the true heading even without noise.
            const double heading_rate = rover->m_body->GetAngVelParent().z();
            meas = sensors.Measure(ang, s.wheel_torque, heading_rate, s.twist.v_fwd, s.twist.v_lat);
            if (!driving) est.Calibrate(meas, sensors.StaticGyro(), time >= T_SETTLE - 1e-9);
            else {
                if (!calibrated) { est.FinishCalibration(); calibrated = true; }
                est.Update(meas);
            }
            hist.push_back({meas.wheel_speed, est.Corrected(meas.gyro), cmd});
            while ((int)hist.size() > lat + 2) hist.pop_front();

            if (meas.vo_valid && (int)hist.size() >= lat + 1) {
                // everything at the VO sample instant (lat samples ago)
                const Hist& h = hist[hist.size() - 1 - lat];
                meas_tw = {meas.vo_fwd, meas.vo_lat, h.gyro_c};
                if (driving && have_meas_prev && (int)hist.size() >= lat + 2)
                    dob.Update(meas_prev, meas_tw, hist[hist.size() - 2 - lat].cmd);
                meas_prev = meas_tw; have_meas_prev = true;
                // KNODE context features from measurements (names as knode/data.py)
                std::vector<double> z;
                for (const auto& f : model.feats) {
                    const double v = meas_tw[0], w = meas_tw[2];
                    if (f == "slip_left")
                        z.push_back(WHEEL_RADIUS * (h.enc[0] + h.enc[2]) / 2 - (v - w * TRACK_WIDTH / 2));
                    else if (f == "slip_right")
                        z.push_back(WHEEL_RADIUS * (h.enc[1] + h.enc[3]) / 2 - (v + w * TRACK_WIDTH / 2));
                    else if (f.size() == 9 && f.rfind("_torque") == 2) z.push_back(meas.torque[f[1] - '0']);
                    else if (f.size() == 10 && f.rfind("_ang_vel") == 2) z.push_back(meas.wheel_speed[f[1] - '0']);
                    else throw std::runtime_error("context feature not measurable: " + f);
                }
                ctx_buf.push_back(z);
                if ((int)ctx_buf.size() > n_ctx) ctx_buf.pop_front();
            }
        }
        const double pe[3] = {est.x(), est.y(), est.yaw()};

        if (driving) base(pe, path_idx, u_nom);   // base controller on the ESTIMATED pose
        else { u_nom[0] = u_nom[1] = 0; }

        if (ctrl != "base" && time >= T_CORR - 1e-9 && step % plan_every == 0) {
            std::vector<double> ctx(model.feats.size(), 0.0);
            for (const auto& z : ctx_buf)
                for (size_t j = 0; j < z.size(); j++) ctx[j] += z[j] / ctx_buf.size();
            for (int j = 0; j < 3; j++) model.dist[j] = ctrl == "dob" ? dob.d()[j] : 0.0;
            for (int k = 0; k < mpc.Steps(); k++) ref[k] = ref_at(time + (k + 1) * model.dt);
            // measured twist: latest VO (delayed by the VO latency) + current corrected gyro
            const double s0[3] = {meas_tw[0], meas_tw[1], est.yaw_rate()};
            auto t0 = std::chrono::steady_clock::now();
            corr = mpc.Solve(s0, pe, ctx, ref, &pred, &last_cost, path_idx);
            last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            solve_total += last_ms; n_solves++;
            if (step % 1000 == 0)
                for (size_t k = 0; k < pred.size(); k++)
                    pred_file << time << "," << k + 1 << "," << pred[k][0] << "," << pred[k][1] << ","
                              << pred[k][2] << "\n";
        }

        cmd = driving ? std::array<double, 2>{std::clamp(u_nom[0] + corr[0], cfg.v_min, cfg.v_max),
                                              std::clamp(u_nom[1] + corr[1], -cfg.w_max, cfg.w_max)}
                      : std::array<double, 2>{0.0, 0.0};
        double v_right = (cmd[0] + cmd[1] * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (cmd[0] - cmd[1] * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        const std::array<double, 4> wheel_cmd = {v_left, v_right, v_left, v_right};
        for (int i = 0; i < 4; i++) rover->SetWheelDesiredVelocity(i, wheel_cmd[i]);

        const double err = std::hypot(px - ref_now[0], py - ref_now[1]);
        const double err_est = std::hypot(pe[0] - ref_now[0], pe[1] - ref_now[1]);
        const double est_err = std::hypot(pe[0] - px, pe[1] - py);
        if (logger.Due(time)) {
            double kw[4], lw[4];
            for (int i = 0; i < 4; i++) {
                ChVector3d wp = rover->m_wheels[i]->GetPos();
                kw[i] = soil_cb->KphiAt(wp.x(), wp.y());
                lw[i] = soil_cb->LevelAt(wp.x(), wp.y());
            }
            const auto& d = dob.d();
            logger.Write(time, s, cmd[0], cmd[1], wheel_cmd,
                         {ctrl, soil_cb->KphiAt(px, py), kw[0], kw[1], kw[2], kw[3],
                          lw[0], lw[1], lw[2], lw[3], ed, map_name, noise_scale, (double)noise_seed,
                          ref_now[0], ref_now[1], ref_now[2], err, err_est,
                          pe[0], pe[1], pe[2], est_err,
                          meas_tw[0], meas_tw[1], est.yaw_rate(), d[0], d[1], d[2],
                          last_cost, last_ms, u_nom[0], u_nom[1], corr[0], corr[1], path_idx});
        }
        if (print_timer.Due(time))
            std::cout << "[t=" << std::fixed << std::setprecision(1) << time << "s] pos=("
                      << std::setprecision(2) << px << ", " << py << ") err=" << std::setprecision(3) << err
                      << " est_err=" << est_err << " cmd=(" << cmd[0] << ", " << cmd[1] << ") corr=(" << corr[0]
                      << ", " << corr[1] << ") solve=" << std::setprecision(0) << last_ms << "ms\n";

        sys.DoStepDynamics(STEP_SIZE);
    }

    const bool interrupted = g_terminate_requested.load();
    if (interrupted) end_reason = "interrupted";
    std::cout << "Done (" << end_reason << ") at t=" << sys.GetChTime() << " s, mean solve "
              << (n_solves ? solve_total / n_solves : 0) << " ms. Log: " << logger.Path() << "\n";
    rclcpp::shutdown();
    return interrupted ? 2 : 0;
}
