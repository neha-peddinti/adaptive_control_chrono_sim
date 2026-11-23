// Chrono
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"
#include "chrono_irrlicht/ChVisualSystemIrrlicht.h"

// ROS
#include "rclcpp/rclcpp.hpp"

// Standard
#include <cstdlib>
#include <cmath>
#include <csignal>
#include <atomic>
#include <iostream>

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/VariableSoilParams.h"

using namespace chrono;
using namespace chrono::irrlicht;

// =============================================================================
// Parameters — edit these to change start/goal and planner behaviour
// =============================================================================

// Start pose (x, y) and heading (radians). z is set automatically.
static const double START_X       =  0.0;
static const double START_Y       =  0.0;
static const double START_HEADING =  0.0;   // radians, CCW from +x axis

// Goal position (x, y)
static const double GOAL_X        =  3.0;
static const double GOAL_Y        =  3.0;

// Reactive planner
static const double LOOKAHEAD_RADIUS = 1.0;   // m — radius of the local workspace circle
static const double GOAL_TOLERANCE   = 0.15;  // m — stop when within this of the goal

// Rover kinematics
static const double CMD_LINEAR_VEL   = 0.2;   // m/s forward body speed
static const double MAX_STEER_OMEGA  = 1.0;   // rad/s clamp on body angular velocity
static const double WHEEL_RADIUS     = 0.305; // m
static const double TRACK_WIDTH      = 0.56;  // m  (left–right wheel separation)

// Terrain
static const double TERRAIN_LENGTH   = 15.0;
static const double TERRAIN_WIDTH    = 15.0;
static const double MESH_RESOLUTION  = 0.02;

// Simulation
static const double STEP_SIZE        = 0.001; // s
static const double SIM_DURATION     = 120.0; // s safety cutoff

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

// Project goal onto the lookahead circle around the rover.
// If the goal is already inside the circle, return the goal itself.
std::pair<double, double> LocalTarget(double px, double py,
                                       double gx, double gy,
                                       double lookahead) {
    double dx = gx - px;
    double dy = gy - py;
    double dist = std::sqrt(dx * dx + dy * dy);
    if (dist <= lookahead) {
        return {gx, gy};
    }
    double angle = std::atan2(dy, dx);
    return {px + lookahead * std::cos(angle),
            py + lookahead * std::sin(angle)};
}

// Pure pursuit: given rover pose and a target point, compute the body
// angular velocity needed to steer toward it.
//
//   kappa = 2 * sin(alpha) / L
//   omega = v * kappa
//
// where alpha is the bearing to the target in the rover frame,
// L is the lookahead distance (used for curvature normalisation).
double PurePursuitOmega(double px, double py, double heading,
                         double tx, double ty,
                         double v, double L) {
    double dx = tx - px;
    double dy = ty - py;
    double alpha = std::atan2(dy, dx) - heading;
    // Normalise to [-pi, pi]
    while (alpha >  M_PI) alpha -= 2 * M_PI;
    while (alpha < -M_PI) alpha += 2 * M_PI;
    double kappa = 2.0 * std::sin(alpha) / L;
    return v * kappa;
}

// =============================================================================
// Main
// =============================================================================

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    std::signal(SIGINT, signal_handler);
    SetChronoDataPath("/usr/local/share/chrono/data/");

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
    // SCM Terrain with variable stiffness
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    // Z-up: SCMTerrain is also Z-up by default, no plane rotation needed.
    mterrain.Initialize(TERRAIN_LENGTH, TERRAIN_WIDTH, MESH_RESOLUTION);

    std::string map_csv = std::string(getenv("HOME")) +
                          "/ros2_ws/src/chrono_sim/scripts/map.csv";
    std::string map_png = std::string(getenv("HOME")) +
                          "/ros2_ws/src/chrono_sim/scripts/Map_flipped.png";

    auto soil_params = chrono_types::make_shared<VariableSoilParams>(map_csv, 1.0);
    mterrain.RegisterSoilParametersCallback(soil_params);
    mterrain.SetTexture(map_png);
    mterrain.EnableBulldozing(false);
    mterrain.GetMesh()->SetWireframe(true);

    // ------------------------------------------------------------------
    // Rover
    // ------------------------------------------------------------------
    ChVector3d start_pos(START_X, START_Y, 0.35);
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(
        start_pos, QuatFromAngleZ(START_HEADING), {});
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Irrlicht visualisation
    // ------------------------------------------------------------------
    auto vis_irr = chrono_types::make_shared<ChVisualSystemIrrlicht>();
    vis_irr->SetWindowSize(1024, 768);
    vis_irr->SetWindowTitle("Reactive Planner — variable stiffness terrain");
    vis_irr->Initialize();
    vis_irr->AddSkyBox();
    vis_irr->AddTypicalLights();
    // Camera positioned above and behind start, looking toward goal
    vis_irr->AddCamera(ChVector3d(START_X - 2.0, START_Y - 2.0, 4.0),
                        ChVector3d(GOAL_X, GOAL_Y, 0.0));
    vis_irr->EnableShadows();
    vis_irr->AttachSystem(&sys);

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    std::cout << "Reactive planner: start=("
              << START_X << "," << START_Y << ")  goal=("
              << GOAL_X  << "," << GOAL_Y  << ")\n";
    std::cout << "Lookahead radius: " << LOOKAHEAD_RADIUS
              << "m    goal tolerance: " << GOAL_TOLERANCE << "m\n";

    bool goal_reached = false;

    while (!g_terminate_requested.load() &&
           vis_irr->Run() &&
           sys.GetChTime() < SIM_DURATION) {

        double time = sys.GetChTime();

        // ---- rover state ----
        ChVector3d     pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();

        double px = pos.x();
        double py = pos.y();

        // Extract heading (yaw) from quaternion — Z-up, so use CardanAnglesXYZ.z()
        double heading = rot.GetCardanAnglesXYZ().z();

        // ---- distance to goal ----
        double dist_to_goal = std::sqrt((px - GOAL_X) * (px - GOAL_X) +
                                         (py - GOAL_Y) * (py - GOAL_Y));

        if (!goal_reached && dist_to_goal < GOAL_TOLERANCE) {
            goal_reached = true;
            std::cout << "[t=" << time << "s] Goal reached! dist=" << dist_to_goal << "m\n";
        }

        if (goal_reached) {
            // Stop all wheels
            for (int i = 0; i < 4; i++) rover->SetWheelDesiredVelocity(i, 0.0);
        } else {
            // ---- reactive planner ----
            // 1. Project goal onto the lookahead circle
            auto [tx, ty] = LocalTarget(px, py, GOAL_X, GOAL_Y, LOOKAHEAD_RADIUS);

            // 2. Pure pursuit angular velocity
            double cmd_omega = PurePursuitOmega(px, py, heading,
                                                 tx, ty,
                                                 CMD_LINEAR_VEL, LOOKAHEAD_RADIUS);
            cmd_omega = std::max(-MAX_STEER_OMEGA,
                                  std::min(MAX_STEER_OMEGA, cmd_omega));

            // 3. Diff-drive kinematics
            //    v_right = (v + omega * track/2) / r_wheel
            //    v_left  = (v - omega * track/2) / r_wheel
            double v_right = (CMD_LINEAR_VEL + cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
            double v_left  = (CMD_LINEAR_VEL - cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;

            // Wheel order: 0=front-left, 1=front-right, 2=rear-left, 3=rear-right
            rover->SetWheelDesiredVelocity(0, v_left);
            rover->SetWheelDesiredVelocity(1, v_right);
            rover->SetWheelDesiredVelocity(2, v_left);
            rover->SetWheelDesiredVelocity(3, v_right);

            // Periodic console log
            static double last_print = -1.0;
            if (time - last_print >= 1.0) {
                last_print = time;
                std::cout << "[t=" << time << "s]"
                          << " pos=(" << px << "," << py << ")"
                          << " dist=" << dist_to_goal << "m"
                          << " heading=" << heading
                          << " target=(" << tx << "," << ty << ")"
                          << " omega=" << cmd_omega << "\n";
            }
        }

        rover->HandleROS();

        vis_irr->BeginScene();
        vis_irr->Render();
        vis_irr->EndScene();

        sys.DoStepDynamics(STEP_SIZE);
    }

    if (!goal_reached) {
        std::cout << "Simulation ended without reaching goal.\n";
    }

    rclcpp::shutdown();
    return 0;
}
