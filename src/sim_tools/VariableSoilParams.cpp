#include "sim_tools/VariableSoilParams.h"
#include "sim_tools/KDTree.h"
#include "sim_tools/GroundStiffness.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <algorithm>
#include <cmath>
VariableSoilParams::VariableSoilParams(std::string filename, double scalefactor){
    //add tree
    //KDTree tree;
    readCSV(filename,scalefactor);
    //, tree);

}
/*
std::vector<VariableSoilParams::GroundStiffness> VariableSoilParams::readCSV(const std::string& filename) {
    std::ifstream file(filename);
    std::string temp_x;
    std::string temp_y;
    std::string temp_stiffness;
    
    double index = 0;
    while (file.good()) {
        getline(file, temp_x, ',');
        getline(file, temp_y, ',');
        getline(file, temp_stiffness);
        VariableSoilParams::GroundStiffness temp;
        temp.x = std::stod(temp_x);
        temp.y= std::stod(temp_y);
        temp.stiffness= std::stod(temp_stiffness);
    
        stiffness_map.emplace_back(temp);
        index++;
    }
   
    return stiffness_map;
}
*/
/*
std::vector<GroundStiffness> VariableSoilParams::readCSV(const std::string& filename) {
    std::ifstream file(filename);
    std::string temp_x;
    std::string temp_y;
    std::string temp_stiffness;
    
    double index = 0;
    //read file
    while (file.good()) {
        getline(file, temp_x, ',');
        getline(file, temp_y, ',');
        getline(file, temp_stiffness);
        //get x and y and stiffness for this point
        GroundStiffness temp;
        temp.x = std::stod(temp_x);
        temp.y= std::stod(temp_y);
        temp.stiffness= std::stod(temp_stiffness);
        //put x, y and stiffnes in map
        stiffness_map.emplace_back(temp);
        //insert temp instead of point
        //insert point in KDTree
        //Point point;
        //point.x = temp.x;
        //point.y = temp.y;
        //point.stiffness = temp.stiffness;
        tree.insert(temp);
        index++;
        if (index>59932){
            std::cout << index <<","<<","<<temp.x<<","<<temp.y<<","<<temp.stiffness<<"    ";
        }
    }
    
    return stiffness_map;
    
}
*/

std::vector<GroundStiffness> VariableSoilParams::readCSV(const std::string& filename, double scalefactor) {
    std::ifstream file(filename);
    std::string line;
    double index = 0;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue; // Skip empty lines
        }

        std::stringstream ss(line);
        std::string temp_x, temp_y, temp_stiffness;

        if (!std::getline(ss, temp_x, ',')) continue;
        if (!std::getline(ss, temp_y, ',')) continue;
        if (!std::getline(ss, temp_stiffness)) continue;

        try {
            GroundStiffness temp;
            temp.x = std::stod(temp_x);
            temp.y = std::stod(temp_y);
            temp.stiffness = std::stod(temp_stiffness)*scalefactor;

            stiffness_map.emplace_back(temp);
            index++;
        } catch (const std::invalid_argument& e) {
            std::cerr << "Invalid data at line " << index + 1 << ": " << e.what() << std::endl;
            continue; // Skip lines with invalid data
        }
    }

    tree.build(stiffness_map);  // balanced build; grid CSVs are sorted
    buildGrid();
    return stiffness_map;
}

// If the points form a complete regular grid, store them as an array so
// findClosest can index directly. Otherwise keep using the KDTree.
void VariableSoilParams::buildGrid() {
    is_grid = false;
    if (stiffness_map.size() < 4) return;
    std::vector<double> xs, ys;
    for (const auto& p : stiffness_map) { xs.push_back(p.x); ys.push_back(p.y); }
    auto unique_sorted = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end(), [](double a, double b) { return std::abs(a - b) < 1e-6; }), v.end());
    };
    unique_sorted(xs);
    unique_sorted(ys);
    if (xs.size() < 2 || ys.size() < 2 || xs.size() * ys.size() != stiffness_map.size()) return;
    grid_nx = (int)xs.size();
    grid_ny = (int)ys.size();
    grid_x0 = xs.front();
    grid_y0 = ys.front();
    grid_dx = (xs.back() - xs.front()) / (grid_nx - 1);
    grid_dy = (ys.back() - ys.front()) / (grid_ny - 1);
    grid_values.assign((size_t)grid_nx * grid_ny, 0.0);
    std::vector<bool> filled(grid_values.size(), false);
    for (const auto& p : stiffness_map) {
        int ix = (int)std::lround((p.x - grid_x0) / grid_dx);
        int iy = (int)std::lround((p.y - grid_y0) / grid_dy);
        if (ix < 0 || iy < 0 || ix >= grid_nx || iy >= grid_ny ||
            std::abs(grid_x0 + ix * grid_dx - p.x) > 1e-4 || std::abs(grid_y0 + iy * grid_dy - p.y) > 1e-4)
            return;  // not evenly spaced
        grid_values[(size_t)iy * grid_nx + ix] = p.stiffness;
        filled[(size_t)iy * grid_nx + ix] = true;
    }
    if (std::find(filled.begin(), filled.end(), false) != filled.end()) return;
    is_grid = true;
    std::cout << "VariableSoilParams: regular grid " << grid_nx << " x " << grid_ny
              << ", spacing " << grid_dx << " m (direct lookup)" << std::endl;
}

// Nearest-neighbor stiffness lookup via the KDTree. (Previously took the whole
// map vector by value, copying every grid point on each call.)
float VariableSoilParams::findClosest(float x, float y) { 
    if (is_grid) {
        int ix = std::clamp((int)std::lround((x - grid_x0) / grid_dx), 0, grid_nx - 1);
        int iy = std::clamp((int)std::lround((y - grid_y0) / grid_dy), 0, grid_ny - 1);
        return (float)grid_values[(size_t)iy * grid_nx + ix];
    }
    GroundStiffness query_point;
    query_point.x = x;
    query_point.y = y;

    GroundStiffness nearest = tree.nearestNeighbor(query_point);
    /*
    std::cout << "KDTree " << nearest.stiffness << "\n";
    for (int i = 0; i < P.size(); ++i){
            float trying = dist(P[i], x, y); 
            if(trying < min){
                min = trying;
                index = i;
            }
        }
        std::cout <<"brute force" << P[index].stiffness <<"\n";
        return P[index].stiffness;
        */
    return nearest.stiffness;
} 
float VariableSoilParams::GetStiffnessAt(double x, double y) {
    return findClosest(x, y);
}

float VariableSoilParams::dist(GroundStiffness p1, float x, float y) { 
        return sqrt( (p1.x - x)*(p1.x - x) + (p1.y - y)*(p1.y - y) ); 
} 

// void VariableSoilParams::Set(const ChVector3d& loc,
//                     double& Bekker_Kphi,
//                     double& Bekker_Kc,
//                     double& Bekker_n,
//                     double& Mohr_cohesion,
//                     double& Mohr_friction,
//                     double& Janosi_shear,
//                     double& elastic_K,
//                     double& damping_R) {

//     float stiffness = findClosest(loc.x(), loc.y());
//     Bekker_Kphi = stiffness;
//     bool default_params= false;
//     if (default_params==true){
//     Bekker_Kc = 0;
//     Bekker_n = 1.1;
//     Mohr_cohesion = 0;
//     Mohr_friction = 30;
//     //scale with kphi
//     //Janosi_shear = 0.01;
//     Janosi_shear = 0.01;
//     elastic_K = .25e8; //?
//     //too large, scale downwards with kphi
//     damping_R = 3e4; //?
//     //elastic_K = .2e2;
//     //damping_R = 1e4;
//     }
//     if (default_params==false){
//     // Fixed values
//     Bekker_Kc       = 0.0;         // no cohesive component for sand
//     Bekker_n        = 1.1;         // typical for dry granular soil
//     Mohr_cohesion   = 0.0;         // cohesionless terrain
//     Mohr_friction   = 20.0;        // reduced from 30 to increase risk of slip on soft terrain
//     Janosi_shear    = 0.005;       // lower = quicker resistance buildup, helps failure at low Kphi
//     elastic_K       = 2e6;         // much lower than before; increases sinkage at low Kphi
//     damping_R       = 8e3;         // moderate damping to avoid bounce but still permit soft
//     }


// }

void VariableSoilParams::Set(const ChVector3d& loc,
                    double& Bekker_Kphi,
                    double& Bekker_Kc,
                    double& Bekker_n,
                    double& Mohr_cohesion,
                    double& Mohr_friction,
                    double& Janosi_shear,
                    double& elastic_K,
                    double& damping_R) {

    float stiffness = findClosest(loc.x(), loc.y());
    Bekker_Kphi = stiffness;
    bool default_params= true;
    if (default_params==true){
    Bekker_Kc = 0;
    Bekker_n = 4.0;
    Mohr_cohesion = 0;
    Mohr_friction = 10;
    Janosi_shear = 0.01;
    elastic_K = .25e8; 
    damping_R = 3e4; 

    }
    if (default_params==false){
    float max_scale = 1.5e4; // Maximum scale for stiffness
    // Fixed values
    Bekker_Kc       = 0.0;         
    Bekker_n        = 1.1;      
    Mohr_cohesion   = 0.0;        
    Janosi_shear    = 0.005;         
    damping_R       = 2.4e4 * stiffness / max_scale;  
    // Clamp within range
    if (Bekker_Kphi > 15000) Bekker_Kphi = 15000;
    if (Bekker_Kphi < 3000)  Bekker_Kphi = 3000;

// Compute interpolation factor t (0 = hardest, 1 = softest)
    double t = (Bekker_Kphi - 3000) / (15000.0 - 3000.0);

// Update dependent parameters
    double Mohr_friction = 1.6 + t * (8.0 - 1.6);        // linear between 1.6 and 8
    double elastic_K     = 1.2e6 + t * (6e6 - 1.2e6);     // linear between 1.2e6 and 6e6
    double damping_R     = 4800 + t * (24000 - 4800);     // linear between 4800 and 24000       
    std::cout << "Bekker_Kphi: " << Bekker_Kphi << ", Bekker_Kc: " << Bekker_Kc 
         << ", Bekker_n: " << Bekker_n << ", Mohr_cohesion: " << Mohr_cohesion 
         << ", Mohr_friction: " << Mohr_friction << ", Janosi_shear: " << Janosi_shear 
         << ", elastic_K: " << elastic_K << ", damping_R: " << damping_R << std::endl;

}
}