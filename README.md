# Online Twist Command Adaptation for Wheeled Rovers in Soft Terrain

This section documents the deformable terrain experiments I added to this repo and how to continue the work. The project goal is to show that proprioceptive information (wheel torques, velocity residuals, terrain sinkage) and history carry enough information about terrain stiffness to correct kinematic errors in a wheeled rover navigating deformable terrain.

Motivation and problem statement are in my lab presentation: https://docs.google.com/presentation/d/1FgvjT4mzsSmLTEak_xywsDUkMtE3o61GPh5KNvtvy_U/edit?usp=sharing. This presentation also contains details about adaptive control approaches I read about throughout the semester, with references.

## Dependencies & Installation

- **[ROS2 Humble](https://docs.ros.org/en/humble/index.html)**
- **[Project Chrono](https://projectchrono.org)**: needs the `Irrlicht`, `Parsers`, `ROS`, and `Vehicle` submodules, **plus vehicle models** (see below)
- **Eigen3** (`sudo apt install libeigen3-dev`)
- **Python packages**: `numpy`, `pandas`, `matplotlib`

Full install instructions for ROS2 Humble and Project Chrono are in the [TRUSSES Google Drive setup doc](https://docs.google.com/document/d/1gAzgMTsca_4tpOX5p5CMQO-JFgw7EE_JgvhAZQybD40/edit?usp=sharing). Follow those instructions up to but not including creating a new ROS2 Chrono package--clone this repo instead:

```bash
cd ~/ros2_ws/src
git clone git@github.com:TRUSSES/adaptive_control_chrono_sim.git
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select adaptive_control_chrono_sim
```

### Chrono build requirements

This package targets a recent Chrono release (the API uses `SetReferenceFrame`, `AddActiveDomain`, `chrono_vehicle/ChVehicleDataPath.h`, and `chrono/input_output/ChUtilsInputOutput.h`). Older Chrono versions will not compile it.

When configuring Chrono, make sure these are ON:

```bash
cmake .. -DCH_ENABLE_MODULE_VEHICLE=ON \
         -DCH_ENABLE_MODULE_VEHICLE_MODELS=ON \
         -DCH_ENABLE_MODULE_ROS=ON \
         -DCH_ENABLE_MODULE_PARSERS=ON \
         -DCH_ENABLE_MODULE_IRRLICHT=ON
cmake --build . -j2
sudo cmake --install .
sudo ldconfig
```

Check with `ls /usr/local/lib | grep ChronoModels_vehicle`. If `libChronoModels_vehicle.so` is missing, `find_package(Chrono)` fails with "Chrono libraries not found for both the NDEBUG and DEBUG configurations".

## Build & source

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select adaptive_control_chrono_sim
source ~/ros2_ws/install/setup.bash
```

For a clean rebuild: `rm -rf build install log` in `~/ros2_ws` first.

Experiment C++ files are in `adaptive_control_chrono_sim/src/data_collection/`.

Executables are installed to `~/ros2_ws/install/adaptive_control_chrono_sim/lib/adaptive_control_chrono_sim/`. Run them with:

```bash
ros2 run adaptive_control_chrono_sim <executable_name> [args]
```

## Chrono information
**SCMDeformableTerrain soil parameters**
Normal stress:
- Bekker_Kphi (frictional modulus) → how much internal soil friction resists sinking.
    - Higher = more resistance due to friction.
- Bekker_Kc (cohesive modulus) → how much soil sticks together.
    - Higher = more cohesive (wet, clay-like)
- Bekker_n (sinkage exponent) → relationship between resistance and penetration depth, typically between 0.5 and 2.0
    -  1 = linear relationship
    - \> 1 = resistance grows faster as you sink deeper

Shear stress:
- Mohr_cohesion (cohesion for shear failure) → cohesive force between soil particles (Pa).
- Mohr_friction (friction angle for shear failure) → angle at which soil particles slide past each other (degrees).
- Janosi_shear (shear deformation) → distance the soil needs to move to reach max shear resistance (meters), typically 0.01 to 0.10.
    - Low = max resistance develops almost immediately (e.g. gravel).
    - High = soil flows / gives way before max compression (e.g. mud).

Extra parameters:
-  elastic_K (elastic stiffness per unit area) → how stiff the soil is (Pa/m)
    - Higher = stiffer soil
    - Between 5e7 and 5e8 → just for numerical stability.
- damping_R (vertical damping per unit area) → resistance proportional to sinking speed (Pa.s/m)
    - R = 0 → purely elastic, like a spring.
    - Small R, 1e4 = granular soil (sand, gravel).
    - Medium R, 3e4 = some noticeable energy dissipation.
    - High R, 1e5 = mushy, heavy damping (mud).

Paper: Serban, Radu, et al. "Real-Time Simulation of Ground Vehicles on Deformable Terrain." Journal of Computational and Nonlinear Dynamics, vol. 18, no. 8, 4 May 2023, https://doi.org/10.1115/1.4056851.

For data collection, you manipulate the SCMTerrain stiffness map, and you can also specify a variable height map.

**Rover specifics**

Wheel labels used throughout the repo:

0. front left
1. front right
2. rear left
3. rear right.

## Working Pipelines and How to Run/Add Experiments

- Workflow on personal Mac is: (1) SSH into VM (neha@192.168.207.129) in VS Code, (2) execute experiment files in VS Code terminal, (3) SSH in separate terminal with X11 forwarding (`ssh neha@192.168.207.129 -Y`) and run Python plot scripts in that. You can't do this in a VS Code terminal.
- To add a new experiment:
    1. Create new .cpp file in `adaptive_control_chrono_sim/src/data_collection/` by copying an existing experiment file and modifying it.
    2. Add it to the bottom of `CMakeLists.txt`: `add_data_collection_executable_file(expXX_experiment_description)` (no `.cpp` extension).
    3. Re-build with `colcon build --packages-select adaptive_control_chrono_sim`, source `install/setup.bash`, and run with `ros2 run adaptive_control_chrono_sim expXX_experiment_description`.
    4. Create new file `adaptive_control_chrono_sim/scripts/expXX_plot.py` by copying an existing plot script and modify it to show data relevant to the experiment.
- The plotting scripts (Python) and experiment files (C++) all have documentation at the top about how to execute them.
    - Command line arguments for the plot scripts allow you to specify a log file or a specific parameter range (like kphi) to plot multiple experiments on the same graph.
    - Command line arguments for experiment files allow you to specify parameters like speed, desired trajectory, and stiffness map values (this is case-specific; the alternating stiffness bands experiment allows you to specify two different values, etc.).
- Plot scripts are run from the package root: `cd ~/ros2_ws/src/adaptive_control_chrono_sim` first.
- Naming conventions: `exp[XX]_experiment_description.cpp` for experiment files, `exp[XX]_plot.py` for plotting scripts.
- Make sure to add documentation about how to execute (command line args, etc.) for each new file.
- Note: Don't use Mac for actual data collection since the VM will be slow. Use personal Linux laptop or find a better computer.

## What Doesn't Work
- Oscillatory behavior in plots (very high frequency, so trends still show through), likely due to poor PID tuning in `adaptive_control_chrono_sim/src/sim_tools/Rover.cpp`.
- Plotted actual angular velocity in multiple experiments (see Exp 4) is significantly lower than commanded angular velocity, yet the trajectories still seem to be okay. Not sure why--I feel like the trajectories should look worse if this is the case.
- Live plot updates don't work correctly, even in Experiment 4.
- Log files will be overwritten if an experiment is run with the same parameters. Should change this so new files are made instead of past ones being overwritten.

## Exp 0: Straight-line motion

**File:** `src/data_collection/exp0_straight_line.cpp`

**Run:** `ros2 run adaptive_control_chrono_sim exp0_straight_line [args]`

Drives the rover straight on uniform terrain with equal wheel velocities.
Goal was to ensure that velocity, torque, and sinkage signals look reasonable for different stiffness values (e.g. high sinkage for low kphi) before running turning experiments.

**Output log file:** `data_collection/logs/exp0_vel<vel>_kphi<kphi>.csv`

**Log file columns:** time, pos (x/y/z), heading, velocities, per-wheel angular
velocity / torque / sinkage, commanded vel, kphi.

**Plot:** `python3 scripts/exp0_plot.py`

## Exp 1: Constant angular velocity.

**File:** `src/data_collection/exp1_circle_sinkage.cpp`

**Run:** `ros2 run adaptive_control_chrono_sim exp1_circle_sinkage [args]`

Commands the rover to move in a circle of radius R at constant velocity. 
Individual wheel velocities are calculated assuming diff-drive on rigid terrain.
On deformable terrain, the wheels on the inside of the turn should experience greater sinkage (which was confirmed with this experiment) and cause the actual path to drift, since the diff-drive kinematics no longer apply exactly. Varying kphi showed how terrain softness amplifies the drift. The goal here is to observe trajectory error over time.

**Logged columns:** time, pos, heading, velocities, ideal pos, trajectory
error, arc length, per-wheel angular velocity / torque / sinkage, kphi,
radius.

**Plot:** `python3 scripts/exp1_plot.py`  (auto-finds all exp1 CSVs;
optionally pass specific kphi values as command args)

## Exp 2: Left turn to goal point.

**File:** `src/data_collection/exp2_sinkage_vs_kphi.cpp`

**Run:** `ros2 run adaptive_control_chrono_sim exp2_sinkage_vs_kphi [args]`

Rover starts at the origin facing +Y and uses a pure-pursuit reactive
planner to navigate to a goal at (−3, 0), forcing a left turn.
This is different from Exp 1 because the rover is given a constant goal waypoint, as opposed to a constant angular velocity.
The aim of this experiment was to determine whether or not the trajectory error was lower in a pure pursuit situation where a target waypoint was enforced. This couldn't be verified because of the experiment setup, since the rover's turning radius caused it to spiral inwards toward the goal instead of actually reaching the goal.

TO FIGURE OUT: How to design experiments for batch simulation data collection where we can ignore this turning radius constraint and just focus on error correction when it's actually correctable.

**Plot:** `python3 scripts/exp2_plot.py`  (single run or `--compare` to
overlay multiple kphi runs)

## Exp 3a: Alternating stiffness terrain, large S-path

**File:** `src/data_collection/exp3_alternating_stiffness.cpp`

**Run:** `ros2 run adaptive_control_chrono_sim exp3_alternating_stiffness [args]`

Rover follows a large S-shaped path (two semicircles) on
terrain with alternating high/low stiffness bands 2 m wide along X.  The
rover crosses bands while turning.
Designed to generate training data.

**Plot:** `python3 scripts/exp3_plot.py`  (supports `--log`, `--compare`,
`--motivate`, `--live`)

## Exp 3b: Alternating stiffness terrain, more compact S-curve

**File:** `src/data_collection/exp3_alternating_stiffness_curve.cpp`

**Run:** `ros2 run adaptive_control_chrono_sim exp3_alternating_stiffness_curve [args]`

Smaller version of Exp 3a: two semicircles with radius 0.75 m on 1 m wide
stiffness bands.  The rover crosses three band boundaries during the S-curve
so left and right wheels can be on different stiffness zones simultaneously.

Use this one instead of Exp 3a. The log files names will be the same as the log files generated by Exp 3a (FIX THIS).

**Plot:** `python3 scripts/exp3_curve_plot.py`

## Exp 4: Concentric stiffness rings

**File:** `src/data_collection/exp4_concentric_stiffness.cpp`

**Run:** `ros2 run adaptive_control_chrono_sim exp4_concentric_stiffness [args]`

Rover starts at (2.5, 0) and navigates toward the center (0, 0) using pure
pursuit.  Terrain is divided into 5 concentric rings with stiffness
decreasing inward.

As the rover spirals inward through progressively softer terrain, sinkage and
slip dynamics change continuously so the trends in proprioceptive signals are 
more complicated than in previous experiments, as there are more terrain transitions and sinkage/other effects accumulate. In practice, the target point will not be on very soft terrain the way it is set up in this experiment, but still useful to see how errors compound as terrain gets softer over time.

**Output:** `data_collection/logs/exp4_concentric.csv`

**Plot:** `python3 scripts/exp4_plot.py`  (can execute with `--live` and `--log`)


## Data storage

```
data_collection/
  logs/           ← all experiment CSVs (saved here at runtime).
    past/         ← older runs can be moved here manually, but it's empty now.
  plots/          ← PNGs saved by the plot scripts, named with experiment number and timestamp.
```

All CSVs are written to `~/ros2_ws/src/adaptive_control_chrono_sim/data_collection/logs/`
at runtime; no separate output directory needs to be created.

## Learning approaches moving forward

1. RMA: Learning a base policy with ground truth environment extrinsics vector (latent space vector), and learning an extrinsics vector prediction based on state history simultaneously. This paper has helpful techniques for varying the simulation environment and data collection, but we're not using RL so ability to apply this method directly is limited.

Paper: Kumar, A., Fu, Z., Pathak, D., & Malik, J. (2021). RMA: Rapid Motor Adaptation for Legged Robots. arXiv:2107.04034.

2. KNODE MPC + L1 adaptive module: Starts with a nominal physics model, then learns an ODE to capture the residual dynamics. Here, a learned ODE means the neural net outputs a derivative, so integrating with small timesteps can give more accurate predictions without needing to increase the size of the model. MPC uses these learned dynamics. L1 adaptive module adds errors observed in realtime back into the model as well. This approach is more relevant for our project, and we'll try it first.

Paper: Pei-An Hsieh, Kong Yao Chee, and M. Ani Hsieh. "Online Adaptation for Flying Quadrotors in Tight Formations." arXiv:2506.17488v1 [cs.RO], 20 June 2025.

## This project's analog to the KNODE paper
**Nominal model**: diff-drive kinematics to control wheels given a local target waypoint (assuming rigid terrain).

**KNODE**: Given input vector at time t (which is a row of data in CSV log: wheel torques, per-wheel ang. vel, etc.), learn hidden state $h(t)$ to encode proprioceptive history in memory with neural ODE $dh/dt = f(h(t), x(t))$. At the end of the window, output $[\Delta v, \Delta w] = g(h(T))$, where $f$ and $g$ are both relatively small MLPs.
- Note that one limitation (seen in Exp. 4 plots, in lab presentation) is that there is a max angular velocity constraint, and adding some $\Delta\omega$ is meaningless if it violates this constraint and will be clamped.
- Thus, it might be better to predict a scaling factor for the command, which will then allow us to determine what angular velocity is feasible at a given time and more accurately predict where the rover is in the next timestep: $\omega_{\text{corrected}}=g(h(T)) * \omega_{\text{commanded}}$

**L1 module**: Handles other disturbances online that the neural ODE can't account for, by adding another term to the final twist command correction. Will need to figure out what this looks like after the learning portion of the project is done.

## Immediate next steps
1. Address the "What Doesn't Work" section, especially the parts that could lead to inaccurate training data if not fixed.
2. Write script to build dataset using Experiment 3B logs by annotating each timestep with what the correction should have been, e.g. $\Delta\omega = \omega_{\text{required}} - \omega_{\text{commanded}}$
3. Do the same for a different (new) experiment that produces randomized patches that look more like real risk maps, with random local waypoints for the rover to follow (which emulates the way reactive planners work, like Vassilis's planner).
4. Build simple MLP model (not a neural ODE) to predict twist command correction. If this doesn't work at all, the data used might be wrong somehow (maybe it's not using the correct features).

## More relevant literature

This is copied from my Latex doc that has bits and pieces of a rough paper outline. Authors and links to the papers are there as well.

### Residual Dynamics Learning
Residual Policy Optimization With Trust Region Constraints: A Learning Framework for Stable
and Agile Wheel-Legged Locomotion (He, 2025).
- Learns residual dynamics for new state-transition function, which is the new RL policy input.
st+1 = f (st, at) + ∆(st, at) + dt, (1)
where f (st, at) represents the nominal dynamics, ∆(st, at) represents the residual dynamics, and dt
represents the external disturbance.

Neural Lander: Stable Drone Landing Control using Learned Dynamics (Shi 2018).
- DNN learns higher-order dynamics (ground effect for aerial vehicles during landing) on top of
initial dynamics model.

Neural-Fly Enables Rapid Learning for Agile Flight in Strong Winds (O'Connell 2022).
- DNN learns basis functions for UAV dynamics that are wind-independent, and online learn-
ing adapts to wind conditions in real time by determining coefficients to mix DNN output
functions.

RMA: Rapid Motor Adaptation for Legged Robots (Kumar, 2021).
- Learn base policy, then learn adaptation module that estimates extrinsics (environment con-
figuration) from robot's past states and actions. Training in sim with fractal terrain generator
and a range of parameters (mass, friction, etc.).
- Gap: This is on the controller level (e.g. torque of joint actuators). Using it with a reactive
planner requires modifying high-level commands to avoid changing the rover controller.
- Addresses issue of uneven terrain, not deformable terrain where dynamics are action-dependent.
Simulation experiments used fractal generation to randomize terrain, whereas we want to vary
terrain stiffness.

### Domain Randomization
Need to find more papers about how to do this correctly, or best practices to ensure a diverse
environment set.

### Reactive Planning
Reactive Navigation in Partially Familiar Planar Environments Using Semantic Perceptual Feedback
(Vasileios, 2021).
- Differential drive calculation does not account for the case where change in robot state ˙x is a
function of both twist command u and terrain-wheel interactions. Thus assumes rigid terrain,
and control commands may be incorrect.
- Should learn a correction for command u.

### Rovers on Deformable Terrain
Planetary rover mobility simulation on soft and uneven terrain. (2009)
- Wheel contact dynamics models.

A Multibody Dynamics Framework for Simulation of Rovers on Soft Terrain. (2015)
- Contact dynamics and motion modeled and tested in Vortex simulation (rigid body dynamics).

Robust trajectory tracking control of lunar rovers considering wheel-terrain slip. (2025).
- Slip dynamics tested in Gazebo.
- Gap: Does not simulate soft deformable terrain, which can be done in Chrono.

Survey: Slippage estimation and compensation for planetary exploration rovers. State of the art
and future challenges (2017).
- Gap: Experiments address unstable behavior detection to adapt behavior before high slippage?
Can you predict slippage based on differences between expected state and actual state history
alone, instead of with sensor data? Maybe, since you tend to enter moderate risk regions
before high risk regions.
- Current solutions are both torque-based (optimizing controls based on slip ratio) and velocity-
based (adjusting velocity commands). Velocity-based solutions rely on additional sensor data
(gyros, tilt sensors).

### Synthesis & Gap
- Exteroceptive-sensor-based solutions that predict slippage ahead of time tend to rely on camera data, which can be inaccurate.
- There is extensive literature on modeling terradynamics, but we want to extend to the case
where modeling the dynamics is an intractable problem.
- Learning residual dynamics has been applied to aerial robots, but less work when applying to
wheeled rovers.
- Existing literature addresses learning on controller-level (e.g. joint commands), but we want
to learn corrections to high-level path planning commands to avoid modifying the robot con-
troller. As far as I can see, there's no work on a module that builds upon a reactive path
planning algorithm.
- Existing literature also primarily runs experiments in simulation and on hardware on uneven
terrain, rather than deformable terrain where sinkage is a significant concern.
- Domain randomization is a common technique to train movement on complex terrain in simulation, but we want to vary the domain within a single experiment as well.
