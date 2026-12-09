#pragma once
// Shared CSV logging for the data-collection experiments.
//
// Every experiment writes the same BASE columns, in this order, followed by
// its own experiment-specific EXTRA columns:
//
//   run_id, estimator, time_s,
//   pos_x, pos_y, pos_z, heading_rad, heading_unwrapped,
//   vel_x, vel_y, speed, v_fwd, v_lat, yaw_rate,
//   cmd_v, cmd_omega,
//   w{i}_cmd_vel, w{i}_ang_vel, w{i}_torque, w{i}_sinkage   (i = 0..3: FL, FR, RL, RR)
//
//   heading_rad        wrapped yaw in (-pi, pi]  (what the controllers use)
//   heading_unwrapped  continuous yaw (use this for derivatives / plots)
//   speed              planar speed |(vel_x, vel_y)|
//   v_fwd, v_lat       planar velocity in the heading frame (lat: left = +)
//   cmd_v, cmd_omega   body twist command AFTER clamping
//   w{i}_cmd_vel       wheel speed command actually sent (rad/s)
//   w{i}_sinkage       depth below the undeformed surface (ground truth only)
//
// Common CLI flags (parsed and removed before positional args):
//   --run-id <id>      appended to the file name; default: none
//   --estimator <name> logged in every row; default: "none"
//   --log-hz <hz>      logging rate; default: 50

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "chrono_vehicle/terrain/SCMTerrain.h"

#include "sim_tools/ExperimentUtils.h"
#include "sim_tools/Paths.h"
#include "sim_tools/Rover.h"

namespace sim_tools {

// -----------------------------------------------------------------------------
// Command line
// -----------------------------------------------------------------------------

struct CommonArgs {
    std::string run_id;                   // empty = no suffix
    std::string estimator = "none";
    double log_hz = 50.0;
    std::vector<std::string> positional;  // remaining args, ROS args excluded
};

inline CommonArgs ParseCommonArgs(int argc, char* argv[]) {
    CommonArgs a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        if (s == "--ros-args") break;  // everything after belongs to ROS
        if (s == "--run-id" && i + 1 < argc)         a.run_id    = argv[++i];
        else if (s == "--estimator" && i + 1 < argc) a.estimator = argv[++i];
        else if (s == "--log-hz" && i + 1 < argc)    a.log_hz    = std::stod(argv[++i]);
        else a.positional.push_back(s);
    }
    return a;
}

// -----------------------------------------------------------------------------
// One snapshot of the rover's state (ground truth from the simulator)
// -----------------------------------------------------------------------------

struct RoverSample {
    chrono::ChVector3d pos, vel;
    chrono::ChQuaternion<> rot;
    double heading = 0, heading_unwrapped = 0, speed = 0;
    BodyTwist twist{0, 0, 0};
    std::array<double, 4> wheel_ang_vel{}, wheel_torque{}, wheel_sinkage{};

    double LeftAvgSinkage()  const { return (wheel_sinkage[0] + wheel_sinkage[2]) / 2.0; }
    double RightAvgSinkage() const { return (wheel_sinkage[1] + wheel_sinkage[3]) / 2.0; }
};

// Keeps the heading unwrapper's state; call Sample() once per sim step (not
// only on logged steps) so the unwrapper never misses a +/- pi crossing.
class RoverSampler {
public:
    RoverSampler(const Rover& rover, const chrono::vehicle::SCMTerrain& terrain,
                 double wheel_radius)
        : m_rover(rover), m_terrain(terrain), m_r(wheel_radius) {}

    RoverSample Sample() {
        RoverSample s;
        s.pos = m_rover.m_body->GetPos();
        s.rot = m_rover.m_body->GetRot();
        s.vel = m_rover.m_body->GetPosDt();
        s.heading = s.rot.GetCardanAnglesXYZ().z();
        s.heading_unwrapped = m_unwrap.Update(s.heading);
        s.speed = std::hypot(s.vel.x(), s.vel.y());
        s.twist = PlanarBodyTwist(s.rot, s.vel, m_rover.m_body->GetAngVelParent());
        for (int i = 0; i < 4; i++) {
            s.wheel_ang_vel[i] = m_rover.m_wheel_motors[i]->GetMotorAngleDt();
            s.wheel_torque[i]  = m_rover.m_wheel_motors[i]->GetMotorTorque();
            s.wheel_sinkage[i] = WheelSinkage(m_terrain, m_rover.m_wheels[i]->GetPos(), m_r);
        }
        return s;
    }

private:
    const Rover& m_rover;
    const chrono::vehicle::SCMTerrain& m_terrain;
    double m_r;
    AngleUnwrapper m_unwrap;
};

// -----------------------------------------------------------------------------
// Logger
// -----------------------------------------------------------------------------

// A value in an extra column: number or text.
struct Field {
    std::string text;
    Field(double v) { std::ostringstream o; o << std::setprecision(10) << v; text = o.str(); }
    Field(int v) : text(std::to_string(v)) {}
    Field(const char* v) : text(v) {}
    Field(std::string v) : text(std::move(v)) {}
};

class ExperimentLogger {
public:
    // file: <pkg>/data_collection/logs/<stem>[_<run_id>].csv
    ExperimentLogger(const std::string& stem, const CommonArgs& args,
                     std::vector<std::string> extra_columns)
        : m_args(args), m_extras(std::move(extra_columns)),
          m_interval(1.0 / args.log_hz) {
        m_path = LogsDir() + "/" + stem + (args.run_id.empty() ? "" : "_" + args.run_id) + ".csv";
        m_file.open(m_path);
        if (!m_file.is_open()) {
            std::cerr << "Failed to open log file: " << m_path << "\n";
            return;
        }
        m_file << std::setprecision(10);
        m_file << "run_id,estimator,time_s,"
               << "pos_x,pos_y,pos_z,heading_rad,heading_unwrapped,"
               << "vel_x,vel_y,speed,v_fwd,v_lat,yaw_rate,"
               << "cmd_v,cmd_omega";
        for (const char* q : {"cmd_vel", "ang_vel", "torque", "sinkage"})
            for (int i = 0; i < 4; i++) m_file << ",w" << i << "_" << q;
        for (const auto& c : m_extras) m_file << "," << c;
        m_file << "\n";
        std::cout << "Logging at " << args.log_hz << " Hz to " << m_path << "\n";
    }

    bool IsOpen() const { return m_file.is_open(); }
    const std::string& Path() const { return m_path; }

    // True once per logging period.
    bool Due(double t) {
        if (t - m_last_t < m_interval - 1e-9) return false;
        m_last_t = t;
        return true;
    }

    void Write(double t, const RoverSample& s, double cmd_v, double cmd_omega,
               const std::array<double, 4>& wheel_cmd,
               const std::vector<Field>& extras) {
        if (extras.size() != m_extras.size()) {
            std::cerr << "[ExperimentLogger] " << extras.size() << " extra values for "
                      << m_extras.size() << " extra columns; row skipped\n";
            return;
        }
        m_file << m_args.run_id << "," << m_args.estimator << "," << t << ","
               << s.pos.x() << "," << s.pos.y() << "," << s.pos.z() << ","
               << s.heading << "," << s.heading_unwrapped << ","
               << s.vel.x() << "," << s.vel.y() << "," << s.speed << ","
               << s.twist.v_fwd << "," << s.twist.v_lat << "," << s.twist.omega << ","
               << cmd_v << "," << cmd_omega;
        for (double v : wheel_cmd)       m_file << "," << v;
        for (double v : s.wheel_ang_vel) m_file << "," << v;
        for (double v : s.wheel_torque)  m_file << "," << v;
        for (double v : s.wheel_sinkage) m_file << "," << v;
        for (const auto& f : extras)     m_file << "," << f.text;
        m_file << "\n";
        if (++m_rows % 50 == 0) m_file.flush();  // live plots can tail the file
    }

    ~ExperimentLogger() { if (m_file.is_open()) m_file.close(); }

private:
    CommonArgs m_args;
    std::vector<std::string> m_extras;
    double m_interval;
    double m_last_t = -1e9;
    long m_rows = 0;
    std::string m_path;
    std::ofstream m_file;
};

// Throttle for console output (independent of the logging rate).
class PrintTimer {
public:
    explicit PrintTimer(double interval_s = 1.0) : m_interval(interval_s) {}
    bool Due(double t) {
        if (t - m_last_t < m_interval - 1e-9) return false;
        m_last_t = t;
        return true;
    }
private:
    double m_interval;
    double m_last_t = -1e9;
};

}  // namespace sim_tools
