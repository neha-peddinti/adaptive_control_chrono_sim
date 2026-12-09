#pragma once
// Regular-grid stiffness map (x, y, Kphi) with bilinear interpolation, plus an
// SCM soil callback that uses it.
//
// File format: CSV rows "x,y,kphi", no header, on a regular grid in any row
// order (e.g. maps/gaussian_map_seed_0.csv: 101 x 101 points, 0.1 m spacing,
// x, y in [-5, 5] m).  Outside the grid the nearest edge value is used.
//
// Soil model (MapSoilConstants).  The map's raw values are a SPATIAL PATTERN.
// Each raw value is converted to a soil "firmness" level t in [0, 1]
// (0 = loose, 1 = packed) with a fixed reference range, the same for every
// map, so a given raw value means the same soil on every map:
//     t = clamp((raw - map_ref_min) / (map_ref_max - map_ref_min), 0, 1)
// t then sets both soil STIFFNESS and soil STRENGTH:
//   stiffness (Bekker pressure-sinkage, n = 1): how far the wheel sinks
//     Kphi     = kphi_soft * (kphi_packed / kphi_soft)^t      (log-linear)
//   strength (Mohr-Coulomb + Janosi shear): how much traction / lateral
//   resistance the soil gives, and how much slip it takes to develop it
//     friction = lerp(friction_loose, friction_packed, t)
//     cohesion = lerp(cohesion_loose, cohesion_packed, t)
//     janosi K = lerp(janosi_loose,   janosi_packed,   t)
// Real soils vary both together (loose soil is softer AND weaker), so this
// is a 1-D family of soils.  Set covary_strength = false to vary stiffness
// only (the soil used for the first exp6 dataset, 2026-11-27).
//
// Reference values (Wong, Theory of Ground Vehicles, Table 2.3; n ~ 1):
//   loose sand / fluffy regolith   Kphi ~2e5   -> ~5 cm sinkage for this rover
//   lunar regolith (nominal)        Kphi 8.2e5, c 0.17 kPa, phi 35 deg
//   dry sand                        Kphi 1.5e6, c ~1 kPa,  phi 28 deg
//   firm loam / packed dirt         Kphi ~6e6,  c ~3 kPa,  phi ~30-35 deg
// Janosi K: ~1 cm for firm soils, several cm for loose sand (more slip
// needed to mobilise the same shear stress).
// Set remap = false to use raw values as Kphi directly (with the other
// parameters at their packed values).

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chrono_vehicle/terrain/SCMTerrain.h"

namespace sim_tools {

class StiffnessGridMap {
public:
    explicit StiffnessGridMap(const std::string& path) { Load(path); }

    double x_min() const { return m_xs.front(); }
    double x_max() const { return m_xs.back(); }
    double y_min() const { return m_ys.front(); }
    double y_max() const { return m_ys.back(); }
    double k_min() const { return *std::min_element(m_k.begin(), m_k.end()); }
    double k_max() const { return *std::max_element(m_k.begin(), m_k.end()); }

    // Bilinear interpolation, clamped to the grid.
    double At(double x, double y) const {
        auto locate = [](const std::vector<double>& g, double v, int& i, double& f) {
            v = std::clamp(v, g.front(), g.back());
            i = (int)(std::upper_bound(g.begin(), g.end(), v) - g.begin()) - 1;
            i = std::clamp(i, 0, (int)g.size() - 2);
            f = (v - g[i]) / (g[i + 1] - g[i]);
        };
        int i, j; double fx, fy;
        locate(m_xs, x, i, fx);
        locate(m_ys, y, j, fy);
        double k00 = K(i, j), k10 = K(i + 1, j), k01 = K(i, j + 1), k11 = K(i + 1, j + 1);
        return (1 - fx) * (1 - fy) * k00 + fx * (1 - fy) * k10 + (1 - fx) * fy * k01 + fx * fy * k11;
    }

private:
    double K(int i, int j) const { return m_k[(size_t)j * m_xs.size() + i]; }

    void Load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open stiffness map: " + path);
        std::map<std::pair<double, double>, double> pts;
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::string a, b, c;
            if (!std::getline(ss, a, ',') || !std::getline(ss, b, ',') || !std::getline(ss, c)) continue;
            try {
                double x = std::stod(a), y = std::stod(b);
                pts[{std::round(x * 1e6) / 1e6, std::round(y * 1e6) / 1e6}] = std::stod(c);
            } catch (const std::exception&) { continue; }   // header or junk line
        }
        for (const auto& [xy, k] : pts) { m_xs.push_back(xy.first); m_ys.push_back(xy.second); }
        auto uniq = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        };
        uniq(m_xs); uniq(m_ys);
        if (m_xs.size() < 2 || m_ys.size() < 2 || pts.size() != m_xs.size() * m_ys.size())
            throw std::runtime_error("stiffness map is not a full regular grid: " + path);
        m_k.resize(pts.size());
        for (size_t j = 0; j < m_ys.size(); j++)
            for (size_t i = 0; i < m_xs.size(); i++)
                m_k[j * m_xs.size() + i] = pts.at({m_xs[i], m_ys[j]});
    }

    std::vector<double> m_xs, m_ys, m_k;
};

struct MapSoilConstants {
    // Raw map value -> firmness t.  Must match MAP_REMAP in knode/data.py.
    bool   remap           = true;
    double map_ref_min     = 1.0e6;   // raw value for t = 0 (loose)
    double map_ref_max     = 4.5e6;   // raw value for t = 1 (packed)

    // Stiffness (Bekker), Kphi log-interpolated in t
    double kphi_soft       = 2.0e5;   // Pa/m^(n+1): loose sand / fluffy regolith
    double kphi_packed     = 6.0e6;   // Pa/m^(n+1): firm loam / packed dirt
    double Kc              = 0.0;
    double n               = 1.0;

    // Strength (Mohr-Coulomb, Janosi), linear in t when covary_strength
    bool   covary_strength = true;
    double friction_loose  = 28.0;    // deg
    double friction_packed = 36.0;    // deg
    double cohesion_loose  = 0.0;     // Pa
    double cohesion_packed = 3000.0;  // Pa
    double janosi_loose    = 0.04;    // m
    double janosi_packed   = 0.01;    // m
    // used when covary_strength = false (first exp6 dataset)
    double friction_fixed  = 30.0, cohesion_fixed = 0.0, janosi_fixed = 0.01;

    // Numerical SCM parameters (fixed)
    double elastic_K       = 3e7;     // Pa/m, must exceed Kphi (5x kphi_packed)
    double damping_R       = 3e4;     // Pa s/m

    double Level(double raw) const {
        return std::clamp((raw - map_ref_min) / (map_ref_max - map_ref_min), 0.0, 1.0);
    }
    double Kphi(double t) const { return kphi_soft * std::pow(kphi_packed / kphi_soft, t); }
    double Friction(double t) const { return covary_strength ? friction_loose + t * (friction_packed - friction_loose) : friction_fixed; }
    double Cohesion(double t) const { return covary_strength ? cohesion_loose + t * (cohesion_packed - cohesion_loose) : cohesion_fixed; }
    double Janosi(double t) const { return covary_strength ? janosi_loose + t * (janosi_packed - janosi_loose) : janosi_fixed; }
};

// SCM callback: soil from the map, or uniform soil at level uniform_t in
// [0, 1] if uniform_t >= 0 (calibration).
class MapSoilCallback : public chrono::vehicle::SCMTerrain::SoilParametersCallback {
public:
    MapSoilCallback(std::shared_ptr<const StiffnessGridMap> map, MapSoilConstants c,
                    double uniform_t = -1.0)
        : m_map(std::move(map)), m_c(c), m_uniform_t(uniform_t) {}

    // Firmness level t in [0, 1] at (x, y)
    double LevelAt(double x, double y) const {
        if (m_uniform_t >= 0) return std::clamp(m_uniform_t, 0.0, 1.0);
        return m_c.remap ? m_c.Level(m_map->At(x, y)) : 1.0;
    }
    double KphiAt(double x, double y) const {
        if (!m_c.remap && m_uniform_t < 0) return m_map->At(x, y);
        return m_c.Kphi(LevelAt(x, y));
    }

    void Set(const chrono::ChVector3d& loc,
             double& Bekker_Kphi, double& Bekker_Kc, double& Bekker_n,
             double& Mohr_cohesion, double& Mohr_friction, double& Janosi_shear,
             double& elastic_K, double& damping_R) override {
        double t = LevelAt(loc.x(), loc.y());
        Bekker_Kphi   = KphiAt(loc.x(), loc.y());
        Bekker_Kc     = m_c.Kc;
        Bekker_n      = m_c.n;
        Mohr_cohesion = m_c.Cohesion(t);
        Mohr_friction = m_c.Friction(t);
        Janosi_shear  = m_c.Janosi(t);
        elastic_K     = m_c.elastic_K;
        damping_R     = m_c.damping_R;
    }

    const MapSoilConstants& Constants() const { return m_c; }

private:
    std::shared_ptr<const StiffnessGridMap> m_map;
    MapSoilConstants m_c;
    double m_uniform_t;
};

}  // namespace sim_tools
