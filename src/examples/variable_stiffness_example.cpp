//Chrono Packages
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/input_output/ChUtilsInputOutput.h"
#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono_vehicle/wheeled_vehicle/ChWheeledVehicleVisualSystemIrrlicht.h"
#include "chrono_vehicle/terrain/SCMTerrain.h"

//ROS Packages
#include "rclcpp/rclcpp.hpp"
#include <std_msgs/msg/int64.hpp>

//Standard Packages
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

//Custom Classes
#include "sim_tools/RoverFactory.h"
#include "sim_tools/Rover.h"
#include "sim_tools/VariableSoilParams.h"

using namespace chrono;
using namespace chrono::irrlicht;

// =============================================================================
// Global variable to track if termination signal (CTRL-c) was received
std::atomic_bool g_terminate_requested(false);

// Signal handler function
void signal_handler(int signum) {
  if (signum == SIGINT) {
    g_terminate_requested.store(true);
    RCLCPP_INFO(rclcpp::get_logger("main"), "Termination signal (CTRL-c) received. Shutting down...");
  }
}

int main(int argc, char* argv[]) {
    //Initialize ROS
    rclcpp::init(argc,argv);

    // Set up signal handler for termination signals (CTRL-c)
    std::signal(SIGINT, signal_handler);

    SetChronoDataPath("/usr/local/share/chrono/data/");

    // Create a Chrono::Engine physical system
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(chrono::ChVector3d(0,0,-9.81));
    auto collsys = chrono_types::make_shared<ChCollisionSystemBullet>();
    
    //Choose # of threads to use for chrono, collisions, and eigen.
    sys.SetNumThreads(4, 8, 1);
    collsys->SetNumThreads(4);
    sys.SetCollisionSystem(collsys);

    //PSOR is a simplistic solver, while BARZILABORWEIN is second order precise but doesn't make much difference in performance and is slower.
    sys.SetSolverType(ChSolver::Type::PSOR);
    //sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);

    //This will change how large the integration between timesteps is, but the larger the value the more unstable the sim gets. This is a good starting point.
    double step_size = .001; 

    // Create the 'deformable terrain' object
    vehicle::SCMTerrain mterrain(&sys);

    // Initialize the geometry of the soil
    double width = 10;
    double length = 10;
    double mesh_resolution = 0.02;
    mterrain.Initialize(length, width, mesh_resolution);

    //Variable soil properties
    const char* home_path = std::getenv("HOME");
    std::string home = ".";
    if (home_path != nullptr) {
        home = home_path;
    }

    std::string stiffness_map_filepath =
        home + "/ros2_ws/src/adaptive_control_chrono_sim/scripts/maps/gaussian_map_seed_42.csv";
    std::string texture_map_filepath =
        home + "/ros2_ws/src/adaptive_control_chrono_sim/scripts/maps/Map.png";

    auto my_params = chrono_types::make_shared<VariableSoilParams>(stiffness_map_filepath, 1.0);
    mterrain.RegisterSoilParametersCallback(my_params);

    //Showing map texture
    mterrain.SetTexture(texture_map_filepath);

    mterrain.EnableBulldozing(false);  // inflate soil at the border of the rut
    mterrain.SetBulldozingParameters(
            55,  // angle of friction for erosion of displaced material at the border of the rut
            1,   // displaced material vs downward pressed material.
            5,   // number of erosion refinements per timestep
            6);  // number of concentric vertex selections subject to erosion
    
    //Visualize a mesh for the terrain
    mterrain.GetMesh()->SetWireframe(true);
    //add rover?
    //Rover_position_W
    //p_WRh0_W or p_WRhset_W
    ChVector3d Rover_position = ChVector3d(0, 3, 0.35);

    //truss_positions_B
    //p_Rh0Tset_Rh0
    std::vector<ChVector3d> truss_positions = {
            ChVector3d(0, .2, -.2), ChVector3d(0, .2, .2), ChVector3d(0, .2, .5),
    };
    // Create a Rover robot
    RoverFactory RoverFactory(&sys);

    auto rover0 = RoverFactory.BuildRover(Rover_position, QUNIT, std::vector<ChVector3d>{});
    rover0->AddActiveDomainesAndCollisions(mterrain);

    //Log wheel velocities
    const auto run_id = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    const std::filesystem::path log_path =
        home + "/ros2_ws/src/adaptive_control_chrono_sim/data_collection/logs/"
               "variable_stiffness_wheel_velocities_" +
               std::to_string(run_id) + ".csv";
    std::error_code log_dir_error;
    std::filesystem::create_directories(log_path.parent_path(), log_dir_error);
    if (log_dir_error) {
        std::cerr << "Could not create log directory: " << log_dir_error.message() << std::endl;
        rclcpp::shutdown();
        return 1;
    }

    std::ofstream wheel_log(log_path);
    if (!wheel_log.is_open()) {
        std::cerr << "Could not open wheel velocity log: " << log_path << std::endl;
        rclcpp::shutdown();
        return 1;
    }
    wheel_log << "time_s,x_m,y_m,kphi,w0_rad_s,w1_rad_s,w2_rad_s,w3_rad_s,"
                 "left_mean_rad_s,right_mean_rad_s,right_minus_left_rad_s\n";
    wheel_log << std::setprecision(10);
    std::cout << "Wheel velocity log: " << log_path << std::endl;

    //Create visualization of chrono simulation
    std::shared_ptr<ChVisualSystem> vis;
    auto vis_irr = chrono_types::make_shared<ChVisualSystemIrrlicht>();
    vis_irr->SetWindowSize(800, 600);
    vis_irr->SetWindowTitle("Variable Stiffness Terrain: Rover Straight Drive");
    vis_irr->Initialize();
    vis_irr->AddSkyBox();
    vis_irr->AddTypicalLights();
    vis_irr->AddCamera(ChVector3d(0, -8, 8), ChVector3d(0, 0, 0));
    vis_irr->EnableShadows();
    vis_irr->AttachSystem(&sys);
    vis = vis_irr;

    const double wheel_speed = 1.0;
    const double stop_x = 4.5;
    const double sim_duration = 60.0;
    const double log_interval = 0.1;
    double last_log_time = -log_interval;

    // drive straight, capped at stop_x or until sim_duration is reached, or until CTRL-c is pressed
    while (rclcpp::ok() && vis->Run() &&
           !g_terminate_requested.load() && sys.GetChTime() < sim_duration) {
        const double time = sys.GetChTime();
        const auto position = rover0->m_body->GetPos();
        const double command = position.x() < stop_x ? wheel_speed : 0.0;
        for (int wheel = 0; wheel < 4; ++wheel) {
            rover0->SetWheelDesiredVelocity(wheel, command);
        }

        if (time - last_log_time >= log_interval - 1e-9) {
            const double w0 = rover0->m_wheel_motors[0]->GetMotorAngleDt();
            const double w1 = rover0->m_wheel_motors[1]->GetMotorAngleDt();
            const double w2 = rover0->m_wheel_motors[2]->GetMotorAngleDt();
            const double w3 = rover0->m_wheel_motors[3]->GetMotorAngleDt();
            const double left_mean = (w0 + w2) / 2.0;
            const double right_mean = (w1 + w3) / 2.0;
            wheel_log << time << "," << position.x() << "," << position.y() << ","
                      << my_params->GetStiffnessAt(position.x(), position.y()) << ","
                      << w0 << "," << w1 << "," << w2 << "," << w3 << ","
                      << left_mean << "," << right_mean << ","
                      << right_mean - left_mean << "\n";
            wheel_log.flush();
            last_log_time = time;
        }

        vis->BeginScene();
        vis->Render();
        vis->EndScene();

        sys.DoStepDynamics(step_size);
    }
    rclcpp::shutdown();
    return 0;
}