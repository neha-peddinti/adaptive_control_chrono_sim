#pragma once
// Simulated sensors, dead-reckoning pose estimator and twist disturbance
// observer for the closed-loop comparison (exp10).  C++ port of main's
// baselines/sensing/{sensors,estimator}.py and baselines/models/dob.py, with the
// numbers of baselines/configs/sensors.yaml.
//
// Differences from the Python version:
//  * Sampled at the KNODE feature rate (dt = 0.02 s) instead of 0.1 s.  White-noise
//    std values in sensors.yaml are per 0.1 s sample; they are multiplied by
//    sqrt(0.1 / dt) so the noise power per unit bandwidth is the same.  The VO
//    latency (1 step of 0.1 s) is kept in seconds (5 samples).
//  * The DOB uses the KNODE first-order model f_known (lag tau, gain k) instead of
//    the static no-slip model (tau = 0, k = 1), and acts as a constant additive
//    term on s_dot - exactly where the KNODE residual network acts.

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <random>
#include <string>

namespace sim_tools {

struct SensorConfig {
    double spec_dt = 0.1;              // s, sample period the white-noise values below refer to
    int counts_per_rev = 2048;         // encoders
    double gyro_noise = 0.002;         // rad/s
    double gyro_bias0 = 0.005;         // rad/s, initial bias std (drawn once)
    double gyro_walk = 0.0001;         // rad/s/sqrt(s)
    double vo_noise = 0.01;            // m/s
    double vo_scale = 0.02;            // fractional scale error std (drawn once)
    double vo_latency_s = 0.1;         // s
    double torque_noise = 0.5;         // N m
    double torque_res = 0.01;          // N m

    // Gyro presets.
    //  "adis16470" (default): Analog Devices ADIS16470 industrial MEMS IMU datasheet,
    //     angle random walk 0.34 deg/sqrt(h)  -> 9.9e-5 rad/sqrt(s) -> 3.1e-4 rad/s per 0.1 s sample,
    //     in-run bias stability 8 deg/h = 3.9e-5 rad/s, modelled as a bias random walk that
    //     reaches that level after ~1000 s: 3.9e-5 / sqrt(1000) = 1.2e-6 rad/s/sqrt(s).
    //     Initial (turn-on) bias kept at 0.005 rad/s; it is removed by the standstill calibration.
    //  "placeholder": the original values of baselines/configs/sensors.yaml (noise 0.002 rad/s,
    //     bias walk 1e-4 rad/s/sqrt(s)); ~100x the ADIS16470 bias drift.
    bool SetGyroPreset(const std::string& name) {
        if (name == "adis16470") { gyro_noise = 3.1e-4; gyro_walk = 1.2e-6; gyro_bias0 = 0.005; return true; }
        if (name == "placeholder") { gyro_noise = 0.002; gyro_walk = 1e-4; gyro_bias0 = 0.005; return true; }
        return false;
    }
    SensorConfig() { SetGyroPreset("adis16470"); }
};

struct Measurement {
    std::array<double, 4> wheel_speed{};   // rad/s, from quantised encoder angles
    std::array<double, 4> torque{};        // N m
    double gyro = 0;                       // rad/s (raw: includes bias)
    double vo_fwd = 0, vo_lat = 0;         // m/s, body frame, delayed by the VO latency
    bool vo_valid = false;                 // false until the first delayed sample arrives
};

class Sensors {
public:
    Sensors(const SensorConfig& c, double noise_scale, unsigned seed, double dt)
        : c_(c), dt_(dt), rng_(seed) {
        const double white = noise_scale * std::sqrt(c.spec_dt / dt);
        gyro_noise_ = c.gyro_noise * white;
        vo_noise_ = c.vo_noise * white;
        torque_noise_ = c.torque_noise * white;
        gyro_walk_ = c.gyro_walk * noise_scale;
        gyro_bias_ = noise_scale > 0 ? N(c.gyro_bias0 * noise_scale) : 0.0;
        vo_k_ = 1.0 + (noise_scale > 0 ? N(c.vo_scale * noise_scale) : 0.0);
        latency_ = std::max(0, (int)std::lround(c.vo_latency_s / dt));
        res_ = 2 * M_PI / c.counts_per_rev;
    }
    // What the gyro reads on a rover that is truly at rest: bias + white noise.  Used for
    // the standstill bias calibration instead of the simulated reading, because SCM
    // soil has no static friction: with its wheels held the simulated rover keeps
    // creeping (~5 cm/s, ~0.004 rad/s yaw), which a real parked rover does not.
    // Call right after Measure() (same bias state).
    double StaticGyro() { return gyro_bias_ + gyro_noise_ * N(1); }
    int LatencySamples() const { return latency_; }
    double VOScale() const { return vo_k_; }
    double GyroBias() const { return gyro_bias_; }

    // Truth in: wheel angles (rad, cumulative), wheel torques, body yaw rate,
    // body-frame velocity.  Call exactly once per dt.
    Measurement Measure(const std::array<double, 4>& wheel_angle, const std::array<double, 4>& wheel_torque,
                        double yaw_rate, double v_fwd, double v_lat) {
        Measurement m;
        for (int i = 0; i < 4; i++) {
            const double q = std::round(wheel_angle[i] / res_) * res_;
            m.wheel_speed[i] = have_prev_ ? (q - prev_q_[i]) / dt_ : 0.0;
            prev_q_[i] = q;
            m.torque[i] = std::round((wheel_torque[i] + torque_noise_ * N(1)) / c_.torque_res) * c_.torque_res;
        }
        have_prev_ = true;
        gyro_bias_ += gyro_walk_ * std::sqrt(dt_) * N(1);
        m.gyro = yaw_rate + gyro_bias_ + gyro_noise_ * N(1);
        vo_buf_.push_back({vo_k_ * v_fwd + vo_noise_ * N(1), vo_k_ * v_lat + vo_noise_ * N(1)});
        if ((int)vo_buf_.size() > latency_) {
            m.vo_fwd = vo_buf_.front()[0]; m.vo_lat = vo_buf_.front()[1]; m.vo_valid = true;
            vo_buf_.pop_front();
        }
        return m;
    }

private:
    double N(double sd) { return sd * std::normal_distribution<double>(0, 1)(rng_); }
    SensorConfig c_;
    double dt_;
    std::mt19937 rng_;
    double gyro_noise_, vo_noise_, torque_noise_, gyro_walk_, gyro_bias_, vo_k_, res_;
    int latency_;
    bool have_prev_ = false;
    std::array<double, 4> prev_q_{};
    std::deque<std::array<double, 2>> vo_buf_;
};

// Dead reckoning: heading from the bias-corrected gyro, translation from VO.
// VO arrives latency samples late; each delayed velocity is rotated with the
// heading the rover had WHEN it was measured (kept in a short history), as a
// real estimator does with timestamped measurements.  (estimator.py, and the
// first version of this class, rotated it with the current heading, which adds
// a sideways drift of ~omega * latency per sample when turning.)  The position
// estimate therefore lags the truth by the latency (~v * 0.1 s); that lag is a
// real effect and is not compensated.
class PoseEstimator {
public:
    PoseEstimator(double x, double y, double yaw, double dt, int latency_samples)
        : x_(x), y_(y), yaw_(yaw), dt_(dt), lat_(std::max(0, latency_samples)) {}

    // Hold phase: static_gyro (Sensors::StaticGyro) is accumulated for the bias when
    // use_for_bias.  Meanwhile the rover's actual motion is still tracked: VO is
    // integrated and the raw gyro is integrated into the heading; once the bias is
    // known, FinishCalibration removes bias * elapsed time from that heading.
    void Calibrate(const Measurement& m, double static_gyro, bool use_for_bias = true) {
        if (use_for_bias) { bias_sum_ += static_gyro; n_cal_++; }
        Push(yaw_ + 0.5 * m.gyro * dt_);
        Translate(m);
        yaw_ += m.gyro * dt_; n_hold_++;
    }
    void FinishCalibration() {
        if (n_cal_) bias_ = bias_sum_ / n_cal_;
        yaw_ -= bias_ * n_hold_ * dt_;
    }

    void Update(const Measurement& m) {
        w_ = m.gyro - bias_;
        Push(yaw_ + 0.5 * w_ * dt_);          // mid-sample heading of THIS sample
        Translate(m);
        yaw_ += w_ * dt_;
    }
    double x() const { return x_; }
    double y() const { return y_; }
    double yaw() const { return yaw_; }
    double yaw_rate() const { return w_; }      // bias-corrected, current
    double bias() const { return bias_; }
    double Corrected(double gyro) const { return gyro - bias_; }

private:
    void Push(double h) {
        hist_.push_back(h);
        while ((int)hist_.size() > lat_ + 1) hist_.pop_front();
    }
    void Translate(const Measurement& m) {
        if (!m.vo_valid) return;
        const double h = hist_.front();       // heading lat_ samples ago (= when the VO sample was taken)
        const double c = std::cos(h), s = std::sin(h);
        x_ += dt_ * (c * m.vo_fwd - s * m.vo_lat);
        y_ += dt_ * (s * m.vo_fwd + c * m.vo_lat);
    }
    double x_, y_, yaw_, dt_, w_ = 0, bias_ = 0, bias_sum_ = 0;
    int lat_, n_cal_ = 0, n_hold_ = 0;
    std::deque<double> hist_;
};

// Disturbance observer on the twist dynamics
//     s_dot = f_known(s, u) + d,   d constant,
// f_known_j:  s_j_dot = (k_j u_j - s_j) / tau_j   (k = [k_v, 0, k_w], tau = [tau_v, tau_v, tau_w]).
// Over one sample with u held, exact discretisation gives
//     s(k+1) = ss + (s(k) - ss) e^{-dt/tau} + d tau (1 - e^{-dt/tau}),  ss = k u,
// so each sample yields an instantaneous estimate
//     d_inst = (s_meas(k+1) - s_pred_nominal(k+1)) / (tau (1 - e^{-dt/tau})),
// which is low-pass filtered:  d_hat <- d_hat + min(1, alpha dt) (d_inst - d_hat).
// With tau -> 0, k = 1 this is the static DOB of baselines/models/dob.py.
class TwistDOB {
public:
    TwistDOB(double tau_v, double k_v, double tau_w, double k_w, double alpha, double dt)
        : alpha_(alpha), dt_(dt) {
        tau_ = {tau_v, tau_v, tau_w};
        k_ = {k_v, 0.0, k_w};
        for (int j = 0; j < 3; j++) {
            e_[j] = std::exp(-dt / tau_[j]);
            g_[j] = tau_[j] * (1 - e_[j]);
        }
    }
    // s_prev, s_now: measured twists one sample apart; u: [v_cmd, w_cmd] held between them.
    void Update(const std::array<double, 3>& s_prev, const std::array<double, 3>& s_now,
                const std::array<double, 2>& u) {
        const double uu[3] = {u[0], 0.0, u[1]};
        const double gain = std::min(1.0, alpha_ * dt_);
        for (int j = 0; j < 3; j++) {
            const double ss = k_[j] * uu[j];
            const double pred = ss + (s_prev[j] - ss) * e_[j];
            const double inst = (s_now[j] - pred) / g_[j];
            d_[j] += gain * (inst - d_[j]);
        }
    }
    const std::array<double, 3>& d() const { return d_; }

private:
    double alpha_, dt_;
    std::array<double, 3> tau_{}, k_{}, e_{}, g_{}, d_{};
};

}  // namespace sim_tools
