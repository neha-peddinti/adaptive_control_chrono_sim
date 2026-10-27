# Rover Deformable Terrain Project

## What This Is
A ROS2 Humble C++ package for simulating deformable-terrain locomotion of wheeled/legged robots using [Project Chrono](https://projectchrono.org). Key Chrono submodules used: `Irrlicht` (visualization), `Parsers` (URDF loading), `ROS` (native ROS publishers), `Vehicle` (SCM deformable terrain). Will be adding experiment and data logging files for my project goal.

## Project Goal
Demonstrate that proprioceptive signals (wheel torques, velocity residuals) 
carry enough information about terrain stiffness to correct kinematic errors 
in a wheeled rover navigating deformable terrain. Motivation experiments first,
then a learned twist corrector.

## Simulator
- Project Chrono with SCMTerrain (SoilParametersCallback for spatial variation)
- [language: C++ / Python bindings?]
- Entry point: [e.g. run_sim.py or main.cpp]
- Output: CSV logs per run

## Experiment Plan
- Exp1: geometry-induced sinkage asymmetry (uniform terrain, vary turn radius)
- Exp2: sinkage asymmetry vs soil softness (vary Kphi, fixed radius)
- Exp3: heterogeneous terrain (stiffness boundary, straight + turning)
- Exp4: proprioceptive signal correlation with sinkage (torque vs sinkage)
- Exp5: torque differential distinguishes geometry vs terrain-induced asymmetry

## Build & Run

**Build** (from `~/ros2_ws`):
```bash
source /opt/ros/humble/setup.bash
colcon build
source ~/ros2_ws/install/setup.bash
```

Rebuilding `sim_tools` (the shared library) requires a full `colcon build`. Executables in `src/examples/`, `src/data_collection/`, `src/experiments/`, and `src/active_development/` can be rebuilt independently, but `sim_tools` must be built first.

**Run an executable:**
```bash
# From anywhere (after sourcing)
ros2 run chrono_sim circle_experiment

# Or directly
~/ros2_ws/src/chrono_sim/bin/circle_experiment
```

**Adding a new executable:** Add it to `CMakeLists.txt` using the appropriate macro:
- `add_example_executable_file(name)` → `src/examples/name.cpp`
- `add_data_collection_executable_file(name)` → `src/data_collection/name.cpp`
- `add_experiment_executable_file(name)` → `src/experiments/name.cpp`
- `add_active_dev_executable_file(name)` → `src/active_development/name.cpp`

Built executables land in `bin/`.

## Architecture

### sim_tools library (`include/sim_tools/`, `src/sim_tools/`)

The core shared library. Three-layer robot abstraction:

1. **Factory** (`RoverFactory`) — Builds a robot in the Chrono system at a given pose. Constructs all bodies, joints, motors, and trusses from scratch using Chrono primitives (not URDF at runtime). Stateless across builds; tracks only a build count. Call `BuildRover(pos, orientation, truss_positions)`.

2. **Robot class** (`Rover`) — Owns the robot's Chrono bodies, wheel motors, trusses, and PID controllers. Provides the control interface: `SetWheelDesiredVelocity(wheel_idx, rad_s)`, `SetWheelDesiredPosition(wheel_idx, rad)`, `SetWheelGains(kp, ki, kd)`, `AddMovingPatchesAndCollisions(terrain)`. Call `HandleROS()` once per sim step to exchange data with the ROS node.

3. **ROS node** (`ROSRover`) — `rclcpp::Node` subclass. Publishes pose, joint angles, toe positions, truss lengths. Subscribes to joint position commands, PID gain updates, truss length commands. Accessed via `rover->node`.

**Other sim_tools components:**
- `PIDController` — Simple PID with output and speed clamping.
- `Truss` — Telescoping linear actuator attached to a robot body. Call `UpdateArmLength()` every sim step; `vis->BindAll()` must follow.
- `VariableSoilParams` — `SCMTerrain::SoilParametersCallback` subclass that reads a CSV stiffness map and uses a `KDTree` for nearest-neighbor lookup to vary soil properties per terrain node.
- `KDTree` / `GroundStiffness` — Spatial lookup for the stiffness map.

### Simulation main files (`src/`)

Each `.cpp` in `src/*/` has its own `main()` and is compiled to a standalone executable. Pattern:
1. Init ROS and Chrono (`ChSystemSMC`, Bullet collision, solver, step size)
2. Create `SCMTerrain`, set soil parameters
3. Use `RoverFactory` to build robots; call `AddMovingPatchesAndCollisions`
4. Optionally create Irrlicht visualization
5. Loop: compute commands → `SetWheelDesiredVelocity` → `rover->HandleROS()` → `sys.DoStepDynamics(step_size)` → log data

### Coordinate conventions

- Chrono uses a **Y-up** global frame in the examples here; SCMTerrain uses **Z-up** by default, so terrain is rotated `-90° about X` with `SetPlane(...)` when Y-up is used.
- `circle_experiment.cpp` uses a **Z-up** frame (gravity along `-Z`); terrain is not rotated. Check each file's `SetGravitationalAcceleration` call.
- Wheel indices for the 4-wheel rover: `0` = front-left, `1` = front-right, `2` = rear-left, `3` = rear-right.
- Diff-drive formula: `v_right = (v + ω·track/2) / r_wheel`, `v_left = (v - ω·track/2) / r_wheel`.

### Variable stiffness terrain

Generate map files before running `variable_stiffness_example`:
```bash
cd ~/ros2_ws/src/chrono_sim/scripts
python3 heatmap.py   # produces map.csv and map.png
```
CSV format: `x, y, stiffness`. Loaded by `VariableSoilParams`; a Voronoi-like KDTree lookup assigns stiffness per contact point at runtime.

## Simulation Stability Notes

- **Step size** (`step_size = 0.001` s) is the primary stability knob. Smaller = more stable, slower.
- **SCM mesh resolution** (`0.02` m typical): finer wraps objects better but costs performance.
- **Solver**: `PSOR` is fast but less accurate; `BARZILAIBORWEIN` is more accurate with minimal stability gain.
- **Contact material**: Use `ChSystemSMC` (smooth contact) — all SCM demos use SMC.
- Increasing body/toe mass/inertia reduces bouncing artifacts on the deformable terrain.
