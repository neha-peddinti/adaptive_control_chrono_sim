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

VariableSoilParams(std::string filename, double scalefactor);
std::vector<GroundStiffness> readCSV(const std::string& filename, double scalefactor);
//KDTree& tree);
float findClosest(std::vector<GroundStiffness> P, float x, float y);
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
