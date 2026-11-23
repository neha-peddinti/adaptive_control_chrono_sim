// Chrono Packages
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

// ROS
#include "rclcpp/rclcpp.hpp"

// Standard
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <csignal>
#include <atomic>

// Sim Tools
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"

using namespace chrono;

// =============================================================================
// Constants
// =============================================================================

static const double TERRAIN_LENGTH  = 20.0;
static const double TERRAIN_WIDTH   = 20.0;
static const double MESH_RESOLUTION = 0.02;

static const double BEKKER_KPHI     = 20000.0;
static const double BEKKER_KC       = 0.0;
static const double BEKKER_N        = 1.1;
static const double MOHR_COHESION   = 0.0;
static const double MOHR_FRICTION   = 30.0;
static const double JANOSI_SHEAR    = 0.01;
static const double ELASTIC_K       = 4e7;
static const double DAMPING_R       = 3e4;

static const double WHEEL_RADIUS    = 0.305;  // m
static const double TRACK_WIDTH     = 0.56;   // m (left-right wheel separation)

static const double CIRCLE_RADIUS   = 2.0;    // m
static const double CIRCLE_CENTER_X = 0.0;
static const double CIRCLE_CENTER_Y = 0.0;

static const double CMD_LINEAR_VEL  = 0.2;    // m/s body velocity
static const double LOOKAHEAD_DIST  = 1.0;    // m pure pursuit lookahead
static const double MAX_STEER_OMEGA = 1.0;    // rad/s max body angular velocity

static const double STEP_SIZE       = 0.001;  // s
static const double LOG_INTERVAL    = 0.1;    // s
static const double SIM_DURATION    = 80.0;   // s, enough for one full lap at 0.2 m/s

// =============================================================================
// Signal handler
// =============================================================================

std::atomic_bool g_terminate_requested(false);
void signal_handler(int signum) {
    if (signum == SIGINT) g_terminate_requested.store(true);
}

// =============================================================================
// Pure pursuit helpers
// =============================================================================

// Find the angle on the circle (in radians) of the point closest to (px, py)
double ClosestAngleOnCircle(double px, double py,
                             double cx, double cy, double r) {
    return std::atan2(py - cy, px - cx);
}

// Get the lookahead point on the circle, ahead of the closest point
// by lookahead_dist arc length, in the CCW direction
std::pair<double,double> LookaheadPoint(double px, double py,
                                         double cx, double cy, double r,
                                         double lookahead_dist) {
    double closest_angle = ClosestAngleOnCircle(px, py, cx, cy, r);
    double delta_angle   = lookahead_dist / r;  // arc length to angle
    double target_angle  = closest_angle + delta_angle;  // CCW
    return {cx + r * std::cos(target_angle),
            cy + r * std::sin(target_angle)};
}

// Pure pursuit steering: given rover pose and lookahead point,
// compute body angular velocity command
// Uses the standard pure pursuit curvature formula:
//   kappa = 2 * sin(alpha) / L
// where alpha is the angle to the lookahead in the rover frame
// and L is the lookahead distance
// Then omega = v * kappa
double PurePursuitOmega(double px, double py, double heading,
                         double lx, double ly,
                         double v, double L) {
    // Transform lookahead to rover frame
    double dx = lx - px;
    double dy = ly - py;
    // Angle to lookahead in world frame
    double alpha = std::atan2(dy, dx) - heading;
    // Normalize to [-pi, pi]
    while (alpha >  M_PI) alpha -= 2*M_PI;
    while (alpha < -M_PI) alpha += 2*M_PI;
    // Pure pursuit curvature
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
    // SCM Terrain
    // ------------------------------------------------------------------
    vehicle::SCMTerrain mterrain(&sys);
    mterrain.Initialize(TERRAIN_LENGTH, TERRAIN_WIDTH, MESH_RESOLUTION);
    mterrain.SetSoilParameters(
        BEKKER_KPHI, BEKKER_KC, BEKKER_N,
        MOHR_COHESION, MOHR_FRICTION, JANOSI_SHEAR,
        ELASTIC_K, DAMPING_R
    );
    mterrain.EnableBulldozing(false);

    // ------------------------------------------------------------------
    // Rover — start at (CIRCLE_RADIUS, 0) facing CCW (positive y direction)
    // ------------------------------------------------------------------
    ChVector3d rover_start(CIRCLE_CENTER_X + CIRCLE_RADIUS,
                            CIRCLE_CENTER_Y,
                            0.35);
    // Facing CCW at start = facing positive y = 90 degrees = pi/2 rad
    double start_heading = M_PI / 2;
    RoverFactory roverfactory(&sys);
    auto rover = roverfactory.BuildRover(
        rover_start, QuatFromAngleZ(start_heading), {});
    rover->AddMovingPatchesAndCollisions(mterrain);

    // ------------------------------------------------------------------
    // Arc length tracking for ideal position
    // ------------------------------------------------------------------
    double arc_length = 0.0;
    double prev_x     = rover_start.x();
    double prev_y     = rover_start.y();

    // Track laps: when arc_length crosses 2*pi*R, one lap done
    double lap_length = 2.0 * M_PI * CIRCLE_RADIUS;
    int    laps_done  = 0;

    // ------------------------------------------------------------------
    // Output CSV
    // ------------------------------------------------------------------
    std::string output_path = std::string(getenv("HOME")) +
        "/ros2_ws/src/chrono_sim/data_collection/logs/circle_experiment.csv";
    std::ofstream log_file(output_path);
    if (!log_file.is_open()) {
        std::cerr << "Failed to open log file: " << output_path << std::endl;
        return 1;
    }

    log_file << "time_s,"
             << "pos_x,pos_y,pos_z,"
             << "heading_rad,"
             << "vel_x,vel_y,vel_z,"
             << "actual_linear_vel,"
             << "cmd_linear_vel,cmd_angular_vel,"
             << "lookahead_x,lookahead_y,"
             << "ideal_x,ideal_y,"
             << "trajectory_error,"
             << "arc_length,"
             << "wheel0_ang_vel,wheel1_ang_vel,wheel2_ang_vel,wheel3_ang_vel,"
             << "wheel0_torque,wheel1_torque,wheel2_torque,wheel3_torque,"
             << "wheel0_sinkage,wheel1_sinkage,wheel2_sinkage,wheel3_sinkage\n";

    // ------------------------------------------------------------------
    // Simulation loop
    // ------------------------------------------------------------------
    double time          = 0.0;
    double last_log_time = -1.0;

    std::cout << "Starting circle experiment (pure pursuit)" << std::endl;
    std::cout << "Circle radius:    " << CIRCLE_RADIUS << "m" << std::endl;
    std::cout << "Linear velocity:  " << CMD_LINEAR_VEL << " m/s" << std::endl;
    std::cout << "Lookahead:        " << LOOKAHEAD_DIST << "m" << std::endl;
    std::cout << "Expected lap time: "
              << lap_length / CMD_LINEAR_VEL << "s" << std::endl;

    while (!g_terminate_requested.load() && time < SIM_DURATION) {
        time = sys.GetChTime();

        ChVector3d     pos = rover->m_body->GetPos();
        ChQuaternion<> rot = rover->m_body->GetRot();
        ChVector3d     vel = rover->m_body->GetPosDt();

        // Heading from quaternion
        ChVector3d euler = rot.GetCardanAnglesXYZ();
        double heading = euler.z();

        // Actual linear velocity in xy plane
        double actual_lin_vel = std::sqrt(vel.x()*vel.x() + vel.y()*vel.y());

        // Arc length
        double dx = pos.x() - prev_x;
        double dy = pos.y() - prev_y;
        arc_length += std::sqrt(dx*dx + dy*dy);
        prev_x = pos.x();
        prev_y = pos.y();

        // Check lap completion
        if (arc_length >= lap_length * (laps_done + 1)) {
            laps_done++;
            std::cout << "[t=" << time << "s] Lap " << laps_done
                      << " complete. arc=" << arc_length << "m" << std::endl;
            if (laps_done >= 1) {
                std::cout << "One full lap complete. Stopping." << std::endl;
                break;
            }
        }

        // Pure pursuit: compute lookahead point
        auto [lx, ly] = LookaheadPoint(pos.x(), pos.y(),
                                        CIRCLE_CENTER_X, CIRCLE_CENTER_Y,
                                        CIRCLE_RADIUS, LOOKAHEAD_DIST);

        // Body angular velocity from pure pursuit
        double cmd_omega = PurePursuitOmega(pos.x(), pos.y(), heading,
                                             lx, ly,
                                             CMD_LINEAR_VEL, LOOKAHEAD_DIST);

        // Clamp angular velocity
        cmd_omega = std::max(-MAX_STEER_OMEGA, std::min(MAX_STEER_OMEGA, cmd_omega));

        /* adding error correction manually
        // Cross-track error: positive means rover is outside the circle
        double dist_to_center = std::sqrt(pos.x()*pos.x() + pos.y()*pos.y());
        double cross_track_error = dist_to_center - CIRCLE_RADIUS;

        // Correction: if outside circle, increase omega (turn more)
        double k_crosstrack = 0.5;  // tunable gain
        double omega_correction = k_crosstrack * cross_track_error;

        cmd_omega = cmd_omega + omega_correction;
        cmd_omega = std::max(-MAX_STEER_OMEGA, 
                            std::min(MAX_STEER_OMEGA, cmd_omega));
        */

        // Ideal position on circle at current arc length
        double ideal_angle = arc_length / CIRCLE_RADIUS;
        double ideal_x = CIRCLE_CENTER_X + CIRCLE_RADIUS * std::cos(ideal_angle);
        double ideal_y = CIRCLE_CENTER_Y + CIRCLE_RADIUS * std::sin(ideal_angle);

        // Trajectory error
        double traj_error = std::sqrt(
            (pos.x()-ideal_x)*(pos.x()-ideal_x) +
            (pos.y()-ideal_y)*(pos.y()-ideal_y));

        // Diff drive wheel velocities
        // v_left  = (v - omega * track/2) / wheel_radius
        // v_right = (v + omega * track/2) / wheel_radius
        // Positive omega = CCW = turn left = right wheels faster
        double v_right = (CMD_LINEAR_VEL + cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;
        double v_left  = (CMD_LINEAR_VEL - cmd_omega * TRACK_WIDTH / 2.0) / WHEEL_RADIUS;

        // Wheel indices: 0 → front left, 1 → front right, 2 → rear left, 3 → rear right
        rover->SetWheelDesiredVelocity(0, v_left);
        rover->SetWheelDesiredVelocity(1, v_right);
        rover->SetWheelDesiredVelocity(2, v_left);
        rover->SetWheelDesiredVelocity(3, v_right);

        if (time - last_log_time >= LOG_INTERVAL - 1e-9) {
            std::cout << "cmd v_right=" << v_right << " v_left=" << v_left
                      << " cmd_omega=" << cmd_omega
                      << " actual w0=" << rover->m_wheel_motors[0]->GetMotorAngleDt()
                      << " actual w2=" << rover->m_wheel_motors[2]->GetMotorAngleDt()
                      << " heading=" << heading << std::endl;
        }

        // Wheel states
        std::vector<double> wheel_ang_vel(4), wheel_torque(4);
        for (int i = 0; i < 4; i++) {
            wheel_ang_vel[i] = rover->m_wheel_motors[i]->GetMotorAngleDt();
            wheel_torque[i]  = rover->m_wheel_motors[i]->GetMotorTorque();
        }

        // Sinkage
        std::vector<double> wheel_sinkage(4, 0.0);
        for (int i = 0; i < 4; i++) {
            double wheel_bottom = rover->m_wheels[i]->GetPos().z() - WHEEL_RADIUS;
            wheel_sinkage[i] = std::max(0.0, -wheel_bottom);
        }

        // Log
        if (time - last_log_time >= LOG_INTERVAL - 1e-9) {
            last_log_time = time;
            log_file << time << ","
                     << pos.x() << "," << pos.y() << "," << pos.z() << ","
                     << heading << ","
                     << vel.x() << "," << vel.y() << "," << vel.z() << ","
                     << actual_lin_vel << ","
                     << CMD_LINEAR_VEL << "," << cmd_omega << ","
                     << lx << "," << ly << ","
                     << ideal_x << "," << ideal_y << ","
                     << traj_error << ","
                     << arc_length << ","
                     << wheel_ang_vel[0] << "," << wheel_ang_vel[1] << ","
                     << wheel_ang_vel[2] << "," << wheel_ang_vel[3] << ","
                     << wheel_torque[0] << "," << wheel_torque[1] << ","
                     << wheel_torque[2] << "," << wheel_torque[3] << ","
                     << wheel_sinkage[0] << "," << wheel_sinkage[1] << ","
                     << wheel_sinkage[2] << "," << wheel_sinkage[3] << "\n";
            log_file.flush();

            std::cout << "[t=" << time << "s]"
                      << " pos=(" << pos.x() << "," << pos.y() << ")"
                      << " heading=" << heading
                      << " omega=" << cmd_omega
                      << " err=" << traj_error << std::endl;
        }

        sys.DoStepDynamics(STEP_SIZE);
    }

    log_file.close();
    std::cout << "Simulation complete. Log: " << output_path << std::endl;
    rclcpp::shutdown();
    return 0;
}