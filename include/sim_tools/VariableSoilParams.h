#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"
#include "sim_tools/KDTree.h"
#include "sim_tools/GroundStiffness.h"
using namespace chrono;

#ifndef VARIABLESOILPARAMS_H
#define VARIABLESOILPARAMS_H

class VariableSoilParams : public vehicle::SCMTerrain::SoilParametersCallback{
public:
//put this in KDTree.h
/*
struct GroundStiffness {
    double x;
    double y;
    double stiffness;
};
*/
std::vector<GroundStiffness> stiffness_map;
KDTree tree;

// Fast path for regular-grid CSVs (all maps from scripts/generate_gaussian_map.py):
// nearest-point lookup by direct indexing instead of a KDTree search.
bool is_grid = false;
double grid_x0 = 0, grid_y0 = 0, grid_dx = 1, grid_dy = 1;
int grid_nx = 0, grid_ny = 0;
std::vector<double> grid_values;   // row-major, index = iy * grid_nx + ix
void buildGrid();

VariableSoilParams(std::string filename, double scalefactor);
std::vector<GroundStiffness> readCSV(const std::string& filename, double scalefactor);
//KDTree& tree);
float findClosest(float x, float y);
float GetStiffnessAt(double x, double y);
float dist(GroundStiffness p1, float x, float y);

// New functions for coordinate mapping
double getMatrixValues(double x, double y);  // x: 0-4, y: 0-6, returns single value

virtual void Set(const ChVector3d& loc,
                     double& Bekker_Kphi,
                     double& Bekker_Kc,
                     double& Bekker_n,
                     double& Mohr_cohesion,
                     double& Mohr_friction,
                     double& Janosi_shear,
                     double& elastic_K,
                     double& damping_R);
private:

};

#endif
