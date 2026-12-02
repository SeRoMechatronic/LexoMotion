#!/usr/bin/env bash
# RViz with what LexoMotion knows: memory map, planned route, path driven, goal and decision.
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "${ROS_SETUP:-/opt/ros/humble/setup.bash}"
exec rviz2 -d "$HERE/isaac/rviz/lexomotion.rviz" "$@"
