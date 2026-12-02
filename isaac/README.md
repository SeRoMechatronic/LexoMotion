# Real-time validation in Isaac Sim

The 2D benchmark is checked in real time on the Isaac Sim twins of the two real rooms (the laboratory and the dining hall). In the twins, the virtual robot has the same ROS 2 interface as the physical JetAuto Pro. The physics is PhysX, the G4 lidar is ray-cast, and the furniture is fully modelled in 3D, including the chairs and stools that the 2D maps do not contain.

The twin scenes and the virtual robot are not part of this repository. The code in this folder works with **any robot or simulator that offers the ROS 2 interface below**. It can also be used to run LexoMotion on a physical robot that has a localisation source.

```
  project environment (no ROS)          ROS 2 environment
 ┌─────────────────────────────┐      ┌──────────────────┐        ┌────────────────────┐
 │ run_isaac_eval.py           │ TCP  │ ros_bridge.py    │ topics │ robot or its twin  │
 │ LexoMotion agent + NavEnv   │◀────▶│ rclpy, port 8765 │◀──────▶│ (Isaac Sim / real) │
 └─────────────────────────────┘      └──────────────────┘        └────────────────────┘
```

## ROS 2 interface

| Option of `ros_bridge.py` | Type | Use |
|---|---|---|
| `--scan-topic` | `sensor_msgs/LaserScan` | 2D lidar, 360° scan, with the angles in the robot frame |
| `--pose-topic` | `nav_msgs/Odometry` | robot pose in the frame of the 2D map (ground truth in simulation; a localisation estimate on a real robot) |
| `--cmd-topic` | `geometry_msgs/Twist` | body velocity command, republished at 20 Hz; zero if the agent goes silent for 0.5 s |
| `--place-topic` | `geometry_msgs/Pose2D` | places the robot at rest at the start pose (simulation only) |
| `--odom-topic` | `nav_msgs/Odometry` | the robot's own odometry; used only for the `map → odom` transform of RViz |

The 2D map of the room must be in `scenarios/maps/` with its ROS map YAML, in the same frame as `--pose-topic`. The lidar is expected 0.096 m ahead of the base centre, as on the JetAuto Pro (`lexomotion/robot.py`).

## Running

```bash
# 1. the robot or the twin is running and publishing the topics above (example names)
ROS_SETUP=/opt/ros/humble/setup.bash isaac/start_bridge.sh \
    --scan-topic /scan_raw --pose-topic /sim/odom_gt --cmd-topic /controller/cmd_vel \
    --place-topic /sim/place --odom-topic /odom

# 2. the final model of the reasoner (leaves GPU memory for Isaac Sim)
LEXOMOTION_MODEL_PATH=models/merged_r2 LEXOMOTION_MODEL_NAME=qwen-r2 GPU_UTIL=0.42 \
    LEXOMOTION_MAX_SEQS=32 scripts/serve_llm.sh &

# 3. evaluation episodes (identical start/goal pairs for every method)
for m in nav2 route lexomotion; do
  python isaac/run_isaac_eval.py --room lab_twin --method $m --model qwen-r2 \
      --cls runs/loop/r2/cls --n 15 --out results/isaac/lab_$m --tag $m
done
python scripts/analysis/isaac_summary.py

# 4. optional: a demonstration episode with RViz, screenshots and a side-by-side video
isaac/rviz.sh &
python isaac/run_isaac_demo.py --room lab_twin --k 6 --out results/isaac/demo/lab_06
```

The robot stops while the language model thinks, and the episode clock is paused during that time. The wall-clock time is reported separately (`wall_s`, `think_s`). In the twins, a collision is counted when the edge of the footprint touches an obstacle (`min_clearance < 0.01 m`). Unlike in 2D, this includes furniture that is not in the map.
