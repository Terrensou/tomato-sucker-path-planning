# Tomato side-shoot path planning

This ME 556 final project plans a path for a box on a 3-axis gantry to a detected tomato side-shoot base from a ZED recording, using MoveIt OMPL RRT* and course's pseudocode RRT*. It runs in RViz only, with no real robot; the data and model are not included.

## Requirements
Ubuntu 26.04, ROS 2 Lyrical, ZED SDK 5.6, and CUDA 13.4.

## Build
Run from the repository root:
```bash
source scripts/env.sh
cd ws
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-13.4 -DCUDA_NVCC_EXECUTABLE=/usr/local/cuda-13.4/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.4
cd ..
source scripts/env.sh
```
## Run
An empty `svo` uses a ZED X Mini camera input:
```bash
source scripts/env.sh
ros2 launch sucker_planning live.launch.py
ros2 launch sucker_planning live.launch.py svo:=/absolute/path/to/recording.svo2 model:=/absolute/path/to/model.onnx
```
## View results
Run the occupancy map and path viewers:
```bash
python scripts/view_results.py
python scripts/compare_paths.py
```
## Outputs
Offline results are saved in `outputs/<svo stem>/`:

- `target.json`, `target.png`: detected target.
- `path_ompl.json`, `path_ompl.csv`, `path_rrt_star.json`, `path_rrt_star.csv`: planner results and waypoints.
- `fused_cloud.ply`, `occupancy.ot`: fused cloud and occupancy map, when available.
- `compare_paths.csv`, `compare_paths.png`: path comparison after running the comparison script.
