#!/usr/bin/env python3
"""Bridge between the agent (Python 3.12 environment, no ROS) and a robot or a
simulator with a ROS 2 interface (Python of the ROS installation, e.g. Humble).

    source /opt/ros/humble/setup.bash
    python3 isaac/ros_bridge.py --port 8765 [topic options]

ROS 2 interface (topic names are options; see isaac/README.md):
  --scan-topic    sensor_msgs/LaserScan   2D lidar (756 rays, +-180 deg for the G4)
  --pose-topic    nav_msgs/Odometry       ground-truth pose in the map frame
  --cmd-topic     geometry_msgs/Twist     velocity command (republished at 20 Hz)
  --place-topic   geometry_msgs/Pose2D    places the robot at rest (simulation only)
  --odom-topic    nav_msgs/Odometry       the robot's own odometry (only for the map->odom TF of RViz)

Protocol (TCP on 127.0.0.1, one JSON line per request and reply):
  {"op": "state"}                      -> {"ok", "t", "pose": [x, y, yaw], "ranges": [...], "angle_min", "angle_inc", "scan_t"}
  {"op": "cmd", "v": [vx, vy, wz]}     -> {"ok": true}   (repeated at 20 Hz until the next one; zero after 0.5 s)
  {"op": "place", "pose": [x, y, yaw]} -> {"ok": bool, "pose": [...]}
  {"op": "viz", ...}                   -> {"ok": true}   (what the agent knows, for RViz)

For RViz it also publishes the map->odom transform (ground-truth pose times the
inverse of the robot odometry, so that the robot model and the lidar are drawn
on the map) and, with the "viz" operation, in the "map" frame:
  /lexomotion/memory   OccupancyGrid  the agent's on-board memory map
  /lexomotion/route    Path           the route it plans on its memory
  /lexomotion/trail    Path           the path driven so far
  /lexomotion/goal     PoseStamped    the goal
  /lexomotion/markers  MarkerArray    goal, start and the text of the decision (directive and primitive)
"""
import argparse
import json
import math
import socketserver
import threading
import time

import rclpy
from geometry_msgs.msg import Pose2D, PoseStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


class Bridge(Node):
    def __init__(self, a):
        super().__init__("lexomotion_bridge")
        self.lock = threading.Lock()
        self.pose, self.pose_t = None, 0.0
        self.scan, self.scan_t = None, 0.0
        self.cmd, self.cmd_t = (0.0, 0.0, 0.0), 0.0
        self.create_subscription(LaserScan, a.scan_topic, self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, a.pose_topic, self.on_pose, 10)
        self.pub_cmd = self.create_publisher(Twist, a.cmd_topic, 10)
        self.pub_place = self.create_publisher(Pose2D, a.place_topic, 10)
        self.create_timer(0.05, self.tick)
        # RViz
        self.odom = None
        self.create_subscription(Odometry, a.odom_topic, self.on_robot_odom, 10)
        self.tfb = TransformBroadcaster(self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_mem = self.create_publisher(OccupancyGrid, "/lexomotion/memory", latched)
        self.pub_route = self.create_publisher(Path, "/lexomotion/route", latched)
        self.pub_trail = self.create_publisher(Path, "/lexomotion/trail", latched)
        self.pub_goal = self.create_publisher(PoseStamped, "/lexomotion/goal", latched)
        self.pub_mk = self.create_publisher(MarkerArray, "/lexomotion/markers", latched)

    @staticmethod
    def _yaw(m):
        q = m.pose.pose.orientation
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def on_robot_odom(self, m):
        with self.lock:
            self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, self._yaw(m))

    def on_pose(self, m):
        with self.lock:
            self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, self._yaw(m))
            self.pose_t = time.monotonic()

    def on_scan(self, m):
        with self.lock:
            self.scan = (list(m.ranges), m.angle_min, m.angle_increment)
            self.scan_t = time.monotonic()

    def publish_map_odom(self):
        with self.lock:
            gt, od = self.pose, self.odom
        if gt is None or od is None:
            return
        # T_map_odom = T_map_base * inv(T_odom_base)
        th = gt[2] - od[2]
        c, s_ = math.cos(th), math.sin(th)
        tx = gt[0] - (c * od[0] - s_ * od[1])
        ty = gt[1] - (s_ * od[0] + c * od[1])
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = "map", "odom"
        t.transform.translation.x, t.transform.translation.y = tx, ty
        t.transform.rotation.z, t.transform.rotation.w = math.sin(th / 2), math.cos(th / 2)
        self.tfb.sendTransform(t)

    def _pose(self, x, y, yaw=0.0):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def _path(self, pts):
        m = Path()
        m.header.frame_id = "map"
        m.header.stamp = self.get_clock().now().to_msg()
        m.poses = [self._pose(x, y) for x, y in pts]
        return m

    def viz(self, req):
        now = self.get_clock().now().to_msg()
        if "memory" in req:
            g = req["memory"]
            m = OccupancyGrid()
            m.header.frame_id, m.header.stamp = "map", now
            m.info.resolution = float(g["res"])
            m.info.width, m.info.height = int(g["w"]), int(g["h"])
            m.info.origin.position.x, m.info.origin.position.y = float(g["x0"]), float(g["y0"])
            m.info.origin.orientation.w = 1.0
            m.data = [int(v) for v in g["data"]]
            self.pub_mem.publish(m)
        if "route" in req:
            self.pub_route.publish(self._path(req["route"]))
        if "trail" in req:
            self.pub_trail.publish(self._path(req["trail"]))
        mk = MarkerArray()
        if "goal" in req:
            gx, gy = req["goal"]
            self.pub_goal.publish(self._pose(gx, gy))
            g = Marker()
            g.header.frame_id, g.header.stamp, g.ns, g.id = "map", now, "goal", 0
            g.type, g.action = Marker.CYLINDER, Marker.ADD
            g.pose.position.x, g.pose.position.y, g.pose.position.z = float(gx), float(gy), 0.15
            g.pose.orientation.w = 1.0
            g.scale.x = g.scale.y = 0.30; g.scale.z = 0.30
            g.color.r, g.color.g, g.color.b, g.color.a = 0.95, 0.35, 0.10, 0.9
            mk.markers.append(g)
            gt = Marker()
            gt.header.frame_id, gt.header.stamp, gt.ns, gt.id = "map", now, "goal_text", 0
            gt.type, gt.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            gt.pose.position.x, gt.pose.position.y, gt.pose.position.z = float(gx), float(gy), 0.55
            gt.pose.orientation.w = 1.0
            gt.scale.z = 0.22
            gt.color.r = gt.color.g = gt.color.b = gt.color.a = 1.0
            gt.text = "GOAL"
            mk.markers.append(gt)
        if "text" in req:
            with self.lock:
                pose = self.pose
            if pose is not None:
                lines = str(req["text"]).split("\n")
                for i, line in enumerate(lines):
                    t = Marker()
                    t.header.frame_id, t.header.stamp, t.ns, t.id = "map", now, "thought", i
                    t.type, t.action = Marker.TEXT_VIEW_FACING, Marker.ADD
                    t.pose.position.x, t.pose.position.y = pose[0], pose[1]
                    t.pose.position.z = 0.75 + 0.22 * (len(lines) - 1 - i)
                    t.pose.orientation.w = 1.0
                    t.scale.z = 0.17
                    col = req.get("color", [1.0, 1.0, 1.0])
                    t.color.r, t.color.g, t.color.b = (col if i == len(lines) - 1 else [1.0, 1.0, 1.0])
                    t.color.a = 1.0
                    t.text = line
                    mk.markers.append(t)
                for i in range(len(lines), 6):           # delete the extra lines of the previous decision
                    d = Marker(); d.header.frame_id, d.ns, d.id, d.action = "map", "thought", i, Marker.DELETE
                    mk.markers.append(d)
        if mk.markers:
            self.pub_mk.publish(mk)

    def tick(self):
        self.publish_map_odom()
        with self.lock:
            v = self.cmd if time.monotonic() - self.cmd_t < 0.5 else (0.0, 0.0, 0.0)
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(v[0]), float(v[1]), float(v[2])
        self.pub_cmd.publish(t)


NODE = None


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            req = json.loads(line)
            op = req.get("op")
            if op == "state":
                with NODE.lock:
                    if NODE.scan is None or NODE.pose is None:
                        rep = {"ok": False}
                    else:
                        r, amin, ainc = NODE.scan
                        rep = {"ok": True, "t": time.monotonic(), "pose": NODE.pose, "ranges": [x if math.isfinite(x) else -1.0 for x in r],
                               "angle_min": amin, "angle_inc": ainc, "scan_t": NODE.scan_t, "pose_t": NODE.pose_t}
            elif op == "cmd":
                with NODE.lock:
                    NODE.cmd, NODE.cmd_t = tuple(req["v"]), time.monotonic()
                rep = {"ok": True}
            elif op == "place":
                with NODE.lock:
                    NODE.cmd, NODE.cmd_t = (0.0, 0.0, 0.0), time.monotonic()
                x, y, yaw = req["pose"]
                p = Pose2D(); p.x, p.y, p.theta = float(x), float(y), float(yaw)
                ok, cur = False, None
                for _ in range(40):
                    NODE.pub_place.publish(p)
                    time.sleep(0.1)
                    with NODE.lock:
                        cur = NODE.pose
                    if cur and math.hypot(cur[0] - x, cur[1] - y) < 0.03:
                        ok = True
                        break
                time.sleep(0.5)
                rep = {"ok": ok, "pose": cur}
            elif op == "viz":
                NODE.viz(req)
                rep = {"ok": True}
            else:
                rep = {"ok": False, "error": f"unknown op {op!r}"}
            self.wfile.write((json.dumps(rep) + "\n").encode())
            self.wfile.flush()


def main():
    global NODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--pose-topic", default="/ground_truth/odom")
    ap.add_argument("--cmd-topic", default="/cmd_vel")
    ap.add_argument("--place-topic", default="/place_robot")
    ap.add_argument("--odom-topic", default="/odom")
    a = ap.parse_args()
    rclpy.init()
    NODE = Bridge(a)
    ex = MultiThreadedExecutor(2)
    ex.add_node(NODE)
    threading.Thread(target=ex.spin, daemon=True).start()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", a.port), Handler) as srv:
        print(f"bridge ready on 127.0.0.1:{a.port}", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
