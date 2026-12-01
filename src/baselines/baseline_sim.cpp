// baseline_sim — headless, lockstep Chrono simulation for the baseline experiments.
//
// The controller (Python, baselines/) runs this executable as a subprocess and
// talks to it over stdin/stdout. Each control period:
//
//   1. sim  -> stdout : one line "@S <truth fields...>"   (see TRUTH_FIELDS below)
//   2. sim  <- stdin  : one line "C <wheel_left_rad_s> <wheel_right_rad_s>"   or  "Q" to quit
//   3. sim advances control_dt seconds, applying the wheel PID every physics step
//
// The sim blocks at step 2, so the controller's solve time never affects the
// physics (lockstep). Any other stdout output (Chrono / ROS messages) does not
// start with "@" and is ignored by the controller.
//
// Usage:
//   baseline_sim --map <stiffness.csv> --out_dir <dir> [--start x y yaw]
//                [--control_dt 0.1] [--settle 1.0] [--terrain_size 14] [--max_time 900]
//                [--step 0.001] [--mesh 0.02] [--no_body_domain] [--psor] [--threads N]
//                [--kphi K]   uniform soil with Bekker Kphi = K (map is then only used
//                             for the Kphi column of the log); other soil parameters
//                             match VariableSoilParams
//
// Writes <out_dir>/sim_truth.csv at 100 Hz (pose, wheel states, torques,
// sinkage, Kphi under each wheel). Ground truth: used for scoring only.

// Chrono
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

// ROS (the Rover class creates a ROS node, so rclcpp must be initialized)
#include "rclcpp/rclcpp.hpp"

// Standard
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// Sim Tools
#include "sim_tools/Rover.h"
#include "sim_tools/RoverFactory.h"
#include "sim_tools/VariableSoilParams.h"

using namespace chrono;

static const double WHEEL_RADIUS = 0.305;     // m
static const double TRUTH_LOG_INTERVAL = 0.01; // s (100 Hz)
static const double BODY_DOMAIN_X = 1.1;      // m, SCM active domain around the chassis
static const double BODY_DOMAIN_Y = 0.7;      // m
static const double WHEEL_DOMAIN = 0.7;       // m, > wheel diameter (0.61)
static const double WHEEL_DOMAIN_AXIAL = 0.2; // m, > wheel width (0.05)

// Order of fields in each "@S" line and in sim_truth.csv. Keep in sync with
// baselines/sim_interface/bridge.py (TRUTH_FIELDS).
static const char* TRUTH_FIELDS =
    "t,x,y,z,roll,pitch,yaw,"
    "vx,vy,v_fwd,v_lat,yaw_rate_world,gyro_z,"
    "w0_angle,w1_angle,w2_angle,w3_angle,"
    "w0_speed,w1_speed,w2_speed,w3_speed,"
    "w0_torque,w1_torque,w2_torque,w3_torque,"
    "w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
    "w0_kphi,w1_kphi,w2_kphi,w3_kphi";

struct Args {
    std::string map_path;
    std::string out_dir;
    double start_x = 0.0, start_y = 0.0, start_yaw = 0.0;
    double control_dt = 0.1;
    double settle = 1.0;
    double terrain_size = 14.0;
    double max_time = 900.0;
    double uniform_kphi = -1.0;   // > 0: uniform soil, no per-node map callback
    double step_size = 0.001;     // s, physics step
    double mesh = 0.02;           // m, SCM grid resolution
    bool body_domain = true;      // SCM contact for the chassis
    bool psor = false;            // PSOR solver instead of Barzilai-Borwein
    int threads = 0;              // 0 = all cores
};

static Args ParseArgs(int argc, char* argv[]) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](void) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
            return argv[++i];
        };
        if (k == "--map") a.map_path = next();
        else if (k == "--out_dir") a.out_dir = next();
        else if (k == "--start") {
            a.start_x = std::stod(next());
            a.start_y = std::stod(next());
            a.start_yaw = std::stod(next());
        }
        else if (k == "--control_dt") a.control_dt = std::stod(next());
        else if (k == "--settle") a.settle = std::stod(next());
        else if (k == "--terrain_size") a.terrain_size = std::stod(next());
        else if (k == "--max_time") a.max_time = std::stod(next());
        else if (k == "--kphi") a.uniform_kphi = std::stod(next());
        else if (k == "--step") a.step_size = std::stod(next());
        else if (k == "--mesh") a.mesh = std::stod(next());
        else if (k == "--no_body_domain") a.body_domain = false;
        else if (k == "--psor") a.psor = true;
        else if (k == "--threads") a.threads = std::stoi(next());
        // unknown args (e.g. ROS remaps) are ignored
    }
    if (a.map_path.empty() || a.out_dir.empty())
        throw std::runtime_error("--map and --out_dir are required");
    return a;
}

int main(int argc, char* argv[]) {
    Args args;
    try {
        args = ParseArgs(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "baseline_sim: " << e.what() << "\n";
        return 2;
    }

    rclcpp::init(argc, argv);
    SetChronoDataPath("/usr/local/share/chrono/data/");

    // ---- system (Z-up) ----
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    int threads = args.threads > 0 ? args.threads : (int)std::max(1u, std::thread::hardware_concurrency());
    sys.SetNumThreads(threads, threads, 1);
    collsys->SetNumThreads(threads);
    sys.SetCollisionSystem(collsys);
    sys.SetSolverType(args.psor ? ChSolver::Type::PSOR : ChSolver::Type::BARZILAIBORWEIN);

    // ---- terrain with variable stiffness from the CSV map ----
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(args.terrain_size, args.terrain_size, args.mesh);
    auto soil = chrono_types::make_shared<VariableSoilParams>(args.map_path, 1.0);
    if (soil->stiffness_map.empty()) {
        std::cerr << "baseline_sim: could not read map " << args.map_path << "\n";
        return 2;
    }
    if (args.uniform_kphi > 0) {
        // same constants as VariableSoilParams::Set (default_params branch)
        mterrain.SetSoilParameters(args.uniform_kphi, 0.0, 4.0, 0.0, 10.0, 0.01, 0.25e8, 3e4);
    } else {
        mterrain.RegisterSoilParametersCallback(soil);
    }
    mterrain.EnableBulldozing(false);

    // ---- rover ----
    RoverFactory factory(&sys);
    auto rover = factory.BuildRover(ChVector3d(args.start_x, args.start_y, 0.35),
                                    QuatFromAngleZ(args.start_yaw), {});
    // The wheel PID (Rover default kp = 100, kd = 0.001) is an explicit discrete
    // loop on a light wheel (I ~ 0.07 kg m^2): it is stable only while
    // kp * step / I < 2. Scale kp with the step so kp * step matches the 1 ms
    // default (100 * 0.001); otherwise a 2 ms step makes the wheels diverge.
    rover->SetWheelGains(100.0 * (0.001 / args.step_size), 0.0, 0.001);
    // SCM active domains: SCM ray-casts every terrain node inside each box on
    // every step, so the boxes are sized to the actual footprints instead of the
    // 3x3 m (body) and 1x1 m (wheel) boxes used by Rover::AddMovingPatchesAndCollisions,
    // which cost ~32k ray casts per step. Boxes are in each body's local frame;
    // wheel axis is local Y, and the x-z extent must cover the wheel at any spin angle.
    if (args.body_domain) {
        rover->m_body->EnableCollision(true);
        mterrain.AddActiveDomain(rover->m_body, ChVector3d(0, 0, 0), ChVector3d(BODY_DOMAIN_X, BODY_DOMAIN_Y, 0.6));
    }
    for (auto& wheel : rover->m_wheels) {
        wheel->EnableCollision(true);
        mterrain.AddActiveDomain(wheel, ChVector3d(0, 0, 0), ChVector3d(WHEEL_DOMAIN, WHEEL_DOMAIN_AXIAL, WHEEL_DOMAIN));
    }

    // ---- truth log ----
    std::filesystem::create_directories(args.out_dir);
    std::ofstream truth_log(std::filesystem::path(args.out_dir) / "sim_truth.csv");
    truth_log << TRUTH_FIELDS << "\n";
    truth_log << std::setprecision(9);

    auto truth_line = [&](void) {
        std::ostringstream ss;
        ss << std::setprecision(9);
        ChVector3d pos = rover->m_body->GetPos();
        ChVector3d vel = rover->m_body->GetPosDt();
        ChVector3d ang = rover->m_body->GetRot().GetCardanAnglesXYZ();
        double yaw = ang.z();
        double v_fwd = std::cos(yaw) * vel.x() + std::sin(yaw) * vel.y();
        double v_lat = -std::sin(yaw) * vel.x() + std::cos(yaw) * vel.y();
        double yaw_rate_world = rover->m_body->GetAngVelParent().z();
        double gyro_z = rover->m_body->GetAngVelLocal().z();
        ss << sys.GetChTime() << "," << pos.x() << "," << pos.y() << "," << pos.z() << ","
           << ang.x() << "," << ang.y() << "," << yaw << ","
           << vel.x() << "," << vel.y() << "," << v_fwd << "," << v_lat << ","
           << yaw_rate_world << "," << gyro_z;
        for (int i = 0; i < 4; ++i) ss << "," << rover->m_wheel_motors[i]->GetMotorAngle();
        for (int i = 0; i < 4; ++i) ss << "," << rover->m_wheel_motors[i]->GetMotorAngleDt();
        for (int i = 0; i < 4; ++i) ss << "," << rover->m_wheel_motors[i]->GetMotorTorque();
        // sinkage: depth of the wheel bottom below the undeformed surface (z = 0)
        for (int i = 0; i < 4; ++i) {
            ss << "," << std::max(0.0, WHEEL_RADIUS - rover->m_wheels[i]->GetPos().z());
        }
        for (int i = 0; i < 4; ++i) {
            ChVector3d wp = rover->m_wheels[i]->GetPos();
            ss << "," << soil->GetStiffnessAt(wp.x(), wp.y());
        }
        return ss.str();
    };

    // wheel order: 0 = front-left, 1 = front-right, 2 = rear-left, 3 = rear-right
    double cmd_left = 0.0, cmd_right = 0.0;
    double last_truth_log = -1.0;

    auto step_for = [&](double duration) {
        const int n = std::max(1, (int)std::lround(duration / args.step_size));
        for (int k = 0; k < n; ++k) {
            rover->SetWheelDesiredVelocity(0, cmd_left);
            rover->SetWheelDesiredVelocity(1, cmd_right);
            rover->SetWheelDesiredVelocity(2, cmd_left);
            rover->SetWheelDesiredVelocity(3, cmd_right);
            sys.DoStepDynamics(args.step_size);
            double t = sys.GetChTime();
            if (t - last_truth_log >= TRUTH_LOG_INTERVAL - 1e-9) {
                last_truth_log = t;
                truth_log << truth_line() << "\n";
            }
        }
    };

    // let the rover drop and settle on the soil with wheels held still
    step_for(args.settle);

    // ---- lockstep loop ----
    std::string line;
    while (sys.GetChTime() < args.max_time) {
        std::cout << "@S " << truth_line() << std::endl;  // endl flushes
        if (!std::getline(std::cin, line)) break;       // controller exited
        std::istringstream cmd(line);
        std::string tag;
        cmd >> tag;
        if (tag == "Q") break;
        if (tag != "C" || !(cmd >> cmd_left >> cmd_right)) {
            std::cerr << "baseline_sim: bad command line: " << line << "\n";
            break;
        }
        step_for(args.control_dt);
    }

    truth_log.close();
    std::cout << "@DONE" << std::endl;
    rclcpp::shutdown();
    return 0;
}
