#pragma once
// Shared measurement helpers for the data-collection experiments.
// Header-only: changing it does not require rebuilding the sim_tools library.
// All helpers assume a Z-up world with the rover's forward axis along body +X.

#include <algorithm>
#include <cmath>
#include <iostream>

#include "chrono/core/ChQuaternion.h"
#include "chrono/core/ChVector3.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

#include "sim_tools/Rover.h"

namespace sim_tools {

// Wheel sinkage below the UNDEFORMED terrain surface.
// SCMTerrain::GetHeight() returns the DEFORMED surface (the node level), which
// under a loaded wheel sits at about wheel_z - R, so (GetHeight + R - wheel_z)
// reads about 0. GetInitHeight() returns the original surface instead.
inline double WheelSinkage(const chrono::vehicle::SCMTerrain& terrain,
                           const chrono::ChVector3d& wheel_pos,
                           double wheel_radius) {
    double ground = terrain.GetInitHeight(wheel_pos);
    return std::max(0.0, ground + wheel_radius - wheel_pos.z());
}

// Yaw of the body's forward (+X) axis projected onto the ground plane, in (-pi, pi].
inline double Yaw(const chrono::ChQuaternion<>& rot) {
    chrono::ChVector3d fwd = rot.GetAxisX();
    return std::atan2(fwd.y(), fwd.x());
}

// Turns a wrapped angle sequence into a continuous one (no jumps at +/- pi).
// Call Update() on every sample, not only on logged ones, so that no step
// between calls exceeds pi.
class AngleUnwrapper {
public:
    double Update(double wrapped) {
        if (!m_init) {
            m_init = true;
            m_unwrapped = wrapped;
        } else {
            double d = wrapped - m_prev;
            while (d >  M_PI) d -= 2.0 * M_PI;
            while (d < -M_PI) d += 2.0 * M_PI;
            m_unwrapped += d;
        }
        m_prev = wrapped;
        return m_unwrapped;
    }

private:
    bool   m_init = false;
    double m_prev = 0.0;
    double m_unwrapped = 0.0;
};

// Planar body-frame twist: forward and lateral (left = +) speed in the
// heading-aligned frame, plus yaw rate about world Z.
struct BodyTwist {
    double v_fwd;
    double v_lat;
    double omega;
};

inline BodyTwist PlanarBodyTwist(const chrono::ChQuaternion<>& rot,
                                 const chrono::ChVector3d& vel_world,
                                 const chrono::ChVector3d& angvel_world) {
    double yaw = Yaw(rot);
    double c = std::cos(yaw), s = std::sin(yaw);
    return { c * vel_world.x() + s * vel_world.y(),
            -s * vel_world.x() + c * vel_world.y(),
             angvel_world.z() };
}

// Checks the wheel index convention 0=FL, 1=FR, 2=RL, 3=RR against the actual
// wheel positions in the body frame (+X forward, +Y left). Call once after
// BuildRover. Returns false and prints a warning on mismatch.
inline bool CheckWheelOrder(const Rover& rover) {
    static const char* names[4] = {"FL", "FR", "RL", "RR"};
    static const double sx[4] = {+1, +1, -1, -1};   // expected sign of body x
    static const double sy[4] = {+1, -1, +1, -1};   // expected sign of body y
    bool ok = rover.m_wheels.size() == 4;
    for (size_t i = 0; ok && i < 4; i++) {
        chrono::ChVector3d p = rover.m_body->GetRot().RotateBack(
            rover.m_wheels[i]->GetPos() - rover.m_body->GetPos());
        if (p.x() * sx[i] <= 0 || p.y() * sy[i] <= 0) {
            std::cerr << "[WARN] wheel " << i << " expected " << names[i]
                      << " but body-frame position is (" << p.x() << ", "
                      << p.y() << ")\n";
            ok = false;
        }
    }
    if (ok) std::cout << "[check] wheel order 0=FL 1=FR 2=RL 3=RR OK\n";
    return ok;
}

}  // namespace sim_tools
