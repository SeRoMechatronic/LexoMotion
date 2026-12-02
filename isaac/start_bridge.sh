#!/usr/bin/env bash
# Start the ROS 2 bridge of LexoMotion (isaac/ros_bridge.py) in the background.
#
#   ROS_SETUP=/opt/ros/humble/setup.bash isaac/start_bridge.sh [ros_bridge.py options]
#
# Extra options are passed to the bridge (topic names, port); see isaac/README.md.
# ROS_DOMAIN_ID and any other ROS environment must match the robot or the twin.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HERE/logs"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
ARGS=$(printf ' %q' "$@")
nohup bash -c "source '$ROS_SETUP' && exec python3 '$HERE/isaac/ros_bridge.py'$ARGS" > "$HERE/logs/bridge.log" 2>&1 &
echo $! > "$HERE/logs/bridge.pid"
for _ in $(seq 20); do grep -q "bridge ready" "$HERE/logs/bridge.log" 2>/dev/null && { tail -1 "$HERE/logs/bridge.log"; exit 0; }; sleep 0.5; done
echo "the bridge did not start; see logs/bridge.log" >&2; exit 1
