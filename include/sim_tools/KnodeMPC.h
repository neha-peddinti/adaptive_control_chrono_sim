#pragma once
// KNODE dynamics model + sampling MPC (MPPI) for the skid-steer rover.
//
//   s_dot = f_known(s, u) + out_scale * MLP((x - mean) / std),  x = [s, u, c]
//   s = [v_fwd, v_lat, yaw_rate], u = [cmd_v, cmd_omega], c = context
//
// The model is loaded from knode/models/<name>/model.txt (knode/export_model.py).
// With use_nn = false the same file gives f_known alone, so both controllers
// share every MPC setting and differ only in the prediction model.
//
// The context c is the mean of the context features over the last context_s
// seconds and is held over the horizon, exactly as in training.  Since c is
// constant over a solve, its contribution to the first layer is folded into
// the bias once per solve (Bias1), which makes the rollouts ~3x cheaper.

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sim_tools {

class KnodeModel {
public:
    double dt = 0.02, ctx_s = 0.5;
    double tau_v = 0.1, k_v = 1, tau_w = 0.02, k_w = 0.28;
    std::vector<std::string> feats;
    bool use_nn = true;
    // Constant additive disturbance on s_dot, held over the horizon (set by a
    // disturbance observer before each solve; zero otherwise).
    double dist[3] = {0, 0, 0};

    void Load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::string tag; int ver;
        f >> tag >> ver;
        if (tag != "knode_model") throw std::runtime_error(path + ": not a knode_model file");
        f >> dt >> ctx_s >> tau_v >> k_v >> tau_w >> k_w;
        int nf; f >> nf; feats.resize(nf);
        for (auto& s : feats) f >> s;
        f >> n_in; mean.resize(n_in); stdv.resize(n_in);
        for (auto& v : mean) f >> v;
        for (auto& v : stdv) f >> v;
        for (auto& v : out_scale) f >> v;
        int nl; f >> nl; layers.resize(nl);
        for (auto& L : layers) {
            f >> L.rows >> L.cols;
            L.W.resize(L.rows * L.cols); L.b.resize(L.rows);
            for (auto& v : L.W) f >> v;
            for (auto& v : L.b) f >> v;
        }
        std::vector<double> tx(n_in); double ty[3];
        for (auto& v : tx) f >> v;
        for (double& v : ty) f >> v;
        if (!f) throw std::runtime_error(path + ": truncated");
        if (n_in != 5 + nf || layers.front().cols != n_in || layers.back().rows != 3)
            throw std::runtime_error(path + ": inconsistent sizes");
        // self-check against the value torch computed at export
        auto b1 = Bias1(tx.data() + 5);
        double out[3];
        Residual(tx.data(), tx.data() + 3, b1, out);
        for (int j = 0; j < 3; j++)
            if (std::abs(out[j] - ty[j]) > 1e-4 * (1 + std::abs(ty[j])))
                throw std::runtime_error(path + ": self-check failed (C++ != torch)");
    }

    // First-layer bias with the (constant) context folded in.
    std::vector<double> Bias1(const double* c) const {
        const auto& L = layers.front();
        std::vector<double> b(L.b);
        for (int r = 0; r < L.rows; r++)
            for (int j = 5; j < n_in; j++)
                b[r] += L.W[r * L.cols + j] * (c[j - 5] - mean[j]) / stdv[j];
        return b;
    }

    void Residual(const double* s, const double* u, const std::vector<double>& b1, double* out) const {
        double x[5] = {s[0], s[1], s[2], u[0], u[1]};
        for (int j = 0; j < 5; j++) x[j] = (x[j] - mean[j]) / stdv[j];
        thread_local std::vector<double> h, g;
        const auto& L0 = layers.front();
        h.assign(L0.rows, 0);
        for (int r = 0; r < L0.rows; r++) {
            const double* w = &L0.W[r * L0.cols];
            double a = b1[r];
            for (int j = 0; j < 5; j++) a += w[j] * x[j];
            h[r] = std::tanh(a);
        }
        for (size_t l = 1; l < layers.size(); l++) {
            const auto& L = layers[l];
            const bool last = l + 1 == layers.size();
            g.assign(L.rows, 0);
            for (int r = 0; r < L.rows; r++) {
                const double* w = &L.W[r * L.cols];
                double a = L.b[r];
                for (int j = 0; j < L.cols; j++) a += w[j] * h[j];
                g[r] = last ? a : std::tanh(a);
            }
            std::swap(h, g);
        }
        for (int j = 0; j < 3; j++) out[j] = h[j] * out_scale[j];
    }

    void Deriv(const double* s, const double* u, const std::vector<double>& b1, double* d) const {
        d[0] = (k_v * u[0] - s[0]) / tau_v;
        d[1] = -s[1] / tau_v;
        d[2] = (k_w * u[1] - s[2]) / tau_w;
        for (int j = 0; j < 3; j++) d[j] += dist[j];
        if (!use_nn) return;
        double r[3];
        Residual(s, u, b1, r);
        for (int j = 0; j < 3; j++) d[j] += r[j];
    }

    // One RK4 step of twist s and pose p = [x, y, heading], input held.
    void Step(double* s, double* p, const double* u, const std::vector<double>& b1) const {
        auto pd = [](const double* p_, const double* s_, double* q) {
            double c = std::cos(p_[2]), sn = std::sin(p_[2]);
            q[0] = s_[0] * c - s_[1] * sn; q[1] = s_[0] * sn + s_[1] * c; q[2] = s_[2];
        };
        double k1[3], k2[3], k3[3], k4[3], q1[3], q2[3], q3[3], q4[3], s2[3], s3[3], s4[3], p2[3], p3[3], p4[3];
        Deriv(s, u, b1, k1); pd(p, s, q1);
        for (int j = 0; j < 3; j++) { s2[j] = s[j] + 0.5 * dt * k1[j]; p2[j] = p[j] + 0.5 * dt * q1[j]; }
        Deriv(s2, u, b1, k2); pd(p2, s2, q2);
        for (int j = 0; j < 3; j++) { s3[j] = s[j] + 0.5 * dt * k2[j]; p3[j] = p[j] + 0.5 * dt * q2[j]; }
        Deriv(s3, u, b1, k3); pd(p3, s3, q3);
        for (int j = 0; j < 3; j++) { s4[j] = s[j] + dt * k3[j]; p4[j] = p[j] + dt * q3[j]; }
        Deriv(s4, u, b1, k4); pd(p4, s4, q4);
        for (int j = 0; j < 3; j++) {
            s[j] += dt / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]);
            p[j] += dt / 6 * (q1[j] + 2 * q2[j] + 2 * q3[j] + q4[j]);
        }
    }

private:
    struct Layer { int rows = 0, cols = 0; std::vector<double> W, b; };
    int n_in = 0;
    std::vector<double> mean, stdv;
    double out_scale[3] = {0, 0, 0};
    std::vector<Layer> layers;
};

// -----------------------------------------------------------------------------
// MPPI over piecewise-constant commands
// -----------------------------------------------------------------------------

struct MPPIConfig {
    double horizon_s = 2.0;
    double block_s = 0.1;           // command held this long (= replan period)
    int samples = 256;
    int iterations = 3;             // refine the mean plan this many times per solve
    double sigma_v = 0.08, sigma_w = 0.6;   // initial exploration noise (command units)
    double sigma_decay = 0.6;
    double temperature = 0.1;       // lambda, relative to the mean cost spread
    double w_pos = 100.0;           // per step, per m^2
    double w_head = 2.0;            // per step, per rad^2
    double w_dv = 5.0, w_dw = 0.3;  // per block, change of command
    double terminal = 5.0;          // extra weight on the last step
    double v_min = 0.0, v_max = 0.45, w_max = 1.5;
    int threads = 4;
    // Corrective mode (MPPI::SetBasePolicy): the decision variable is a twist
    // correction du added to the base controller's command, u = u_nom + du.
    double dv_max = 0.2, dw_max = 1.0;      // |du| limits
    double w_corr_v = 10.0, w_corr_w = 0.5; // per block, size of the correction
};

class MPPI {
public:
    MPPI(const KnodeModel& m, MPPIConfig c, unsigned seed = 0) : m_(m), c_(c), rng_(seed) {
        steps_ = (int)std::lround(c_.horizon_s / m_.dt);
        spb_ = std::max(1, (int)std::lround(c_.block_s / m_.dt));
        nb_ = (steps_ + spb_ - 1) / spb_;
        plan_.assign(nb_ * 2, 0.0);
    }
    int Steps() const { return steps_; }

    // Base controller: given pose p = [x, y, heading] and its path-index state,
    // writes its nominal command u_nom = [v, omega] (and may update idx).
    // Once set, Solve() optimises a correction du on top of it; the base
    // controller is re-run on the PREDICTED pose at every rollout step, so the
    // plan accounts for how the base controller will react.
    using Policy = std::function<void(const double* p, int& idx, double* u_nom)>;
    void SetBasePolicy(Policy pol) { policy_ = std::move(pol); }

    // ref: steps_ rows of [x, y, heading] at t + k*dt, k = 1..steps_.
    // Returns the command for the next block; fills pred with the predicted poses.
    std::array<double, 2> Solve(const double s0[3], const double p0[3], const std::vector<double>& ctx,
                                const std::vector<std::array<double, 3>>& ref,
                                std::vector<std::array<double, 3>>* pred = nullptr, double* best_cost = nullptr,
                                int idx0 = 0) {
        idx0_ = idx0;
        const auto b1 = m_.use_nn ? m_.Bias1(ctx.data()) : std::vector<double>();
        // warm start: shift by one block
        for (int b = 0; b + 1 < nb_; b++) { plan_[2 * b] = plan_[2 * b + 2]; plan_[2 * b + 1] = plan_[2 * b + 3]; }
        const int K = c_.samples;
        std::vector<double> U(K * nb_ * 2), cost(K);
        double sv = c_.sigma_v, sw = c_.sigma_w;
        std::normal_distribution<double> N01(0, 1);
        for (int it = 0; it < c_.iterations; it++) {
            for (int k = 0; k < K; k++)
                for (int b = 0; b < nb_; b++) {
                    double nv = k == 0 ? 0 : sv * N01(rng_), nw = k == 0 ? 0 : sw * N01(rng_);
                    if (k == 1) { nv = 0; nw = 0; }                       // k=1: hold last command
                    double v = (k == 1 ? last_[0] : plan_[2 * b] + nv);
                    double w = (k == 1 ? last_[1] : plan_[2 * b + 1] + nw);
                    if (policy_) {                                         // correction du
                        if (k == 1) { v = 0; w = 0; }                       // k=1: no correction
                        U[(k * nb_ + b) * 2]     = std::clamp(v, -c_.dv_max, c_.dv_max);
                        U[(k * nb_ + b) * 2 + 1] = std::clamp(w, -c_.dw_max, c_.dw_max);
                    } else {
                        U[(k * nb_ + b) * 2]     = std::clamp(v, c_.v_min, c_.v_max);
                        U[(k * nb_ + b) * 2 + 1] = std::clamp(w, -c_.w_max, c_.w_max);
                    }
                }
            auto work = [&](int k0, int k1) {
                for (int k = k0; k < k1; k++) cost[k] = Rollout(&U[k * nb_ * 2], s0, p0, b1, ref, nullptr);
            };
            std::vector<std::thread> th;
            const int T = std::max(1, c_.threads), per = (K + T - 1) / T;
            for (int t = 0; t < T; t++) th.emplace_back(work, t * per, std::min(K, (t + 1) * per));
            for (auto& x : th) x.join();

            const double cmin = *std::min_element(cost.begin(), cost.end());
            double cmean = 0; for (double v : cost) cmean += v; cmean /= K;
            const double lam = std::max(1e-9, c_.temperature * (cmean - cmin));
            std::vector<double> w(K); double ws = 0;
            for (int k = 0; k < K; k++) { w[k] = std::exp(-(cost[k] - cmin) / lam); ws += w[k]; }
            std::fill(plan_.begin(), plan_.end(), 0.0);
            for (int k = 0; k < K; k++)
                for (int i = 0; i < nb_ * 2; i++) plan_[i] += w[k] / ws * U[k * nb_ * 2 + i];
            sv *= c_.sigma_decay; sw *= c_.sigma_decay;
        }
        double c = Rollout(plan_.data(), s0, p0, b1, ref, pred);
        if (best_cost) *best_cost = c;
        last_ = {plan_[0], plan_[1]};
        return last_;
    }

private:
    double Rollout(const double* u, const double s0[3], const double p0[3], const std::vector<double>& b1,
                   const std::vector<std::array<double, 3>>& ref, std::vector<std::array<double, 3>>* pred) const {
        double s[3] = {s0[0], s0[1], s0[2]}, p[3] = {p0[0], p0[1], p0[2]};
        double J = 0, pu0 = last_[0], pu1 = last_[1];
        int idx = idx0_;
        if (pred) pred->clear();
        for (int b = 0; b < nb_; b++) {
            const double* ub = u + 2 * b;
            J += c_.w_dv * (ub[0] - pu0) * (ub[0] - pu0) + c_.w_dw * (ub[1] - pu1) * (ub[1] - pu1);
            if (policy_) J += c_.w_corr_v * ub[0] * ub[0] + c_.w_corr_w * ub[1] * ub[1];
            pu0 = ub[0]; pu1 = ub[1];
            for (int i = 0; i < spb_; i++) {
                const int k = b * spb_ + i;
                if (k >= steps_) break;
                if (policy_) {
                    double un[2];
                    policy_(p, idx, un);
                    const double u[2] = {std::clamp(un[0] + ub[0], c_.v_min, c_.v_max),
                                         std::clamp(un[1] + ub[1], -c_.w_max, c_.w_max)};
                    m_.Step(s, p, u, b1);
                } else {
                    m_.Step(s, p, ub, b1);
                }
                const auto& r = ref[k];
                double dx = p[0] - r[0], dy = p[1] - r[1];
                double dh = std::remainder(p[2] - r[2], 2 * M_PI);
                double wk = k == steps_ - 1 ? 1 + c_.terminal : 1;
                J += wk * (c_.w_pos * (dx * dx + dy * dy) + c_.w_head * dh * dh);
                if (pred) pred->push_back({p[0], p[1], p[2]});
            }
        }
        return J;
    }

    const KnodeModel& m_;
    MPPIConfig c_;
    std::mt19937 rng_;
    int steps_, spb_, nb_;
    std::vector<double> plan_;
    std::array<double, 2> last_{0, 0};
    Policy policy_;
    int idx0_ = 0;
};

}  // namespace sim_tools
