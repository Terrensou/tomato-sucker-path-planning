#!/usr/bin/env python3
"""Use replayed sensor data and a detected target to plan and save tool paths."""
import csv
import json
import math
from pathlib import Path
from collections import deque
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PointStamped
from moveit.core.robot_state import RobotState
from moveit.planning import MoveItPy
from moveit_msgs.msg import DisplayTrajectory, RobotState as RobotStateMsg, RobotTrajectory
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from rrt_star import rrt_star
import xacro
import yaml

# Configure the workspace and the front-face standoff from the sucker base in meters.
ROOT = Path(__file__).resolve().parents[4]
SHARE = Path(get_package_share_directory('sucker_planning'))
STANDOFF = 0.10
TOOL_HALF_LENGTH = 0.05  # half of the box length (tool_x)
CLOUD_TIMEOUT = 4.0

def load(name):
    return yaml.safe_load((SHARE / 'config' / name).read_text())

# Load the robot and MoveIt configuration and create the planning interfaces.
config = load('moveit_py.yaml')
config.update(load('sensors_3d.yaml'))
config['robot_description'] = xacro.process_file(str(SHARE / 'urdf/gantry.urdf.xacro')).toxml()
robot = ET.fromstring(config['robot_description'])
limits = [robot.find(f"joint[@name='{name}']/limit") for name in ('x', 'y', 'z')]
lower = [float(limit.get('lower')) for limit in limits]
upper = [float(limit.get('upper')) for limit in limits]
config['robot_description_semantic'] = (SHARE / 'config/gantry.srdf').read_text()
config['robot_description_planning'] = load('joint_limits.yaml')
config['ompl'] = load('ompl_planning.yaml')
rclpy.init()
node = rclpy.create_node('plan_to_sucker')
node.declare_parameter('svo', str(ROOT / 'data/svo/2026-08-04T15_02_36P07.svo2'))
node.declare_parameter('live', False)
node.declare_parameter('output', '')
LIVE = node.get_parameter('live').value
OUT = Path(node.get_parameter('output').value) if LIVE else ROOT / 'outputs' / Path(node.get_parameter('svo').value).stem
OUT.mkdir(parents=True, exist_ok=True)
if LIVE:
    config['zed']['point_cloud_topic'] = '/sucker/planning_cloud'
if not LIVE:
    TARGET = json.loads((OUT / 'target.json').read_text())
    STAMP = TARGET['svo_timestamp_ns']
buffer = Buffer(cache_time=Duration(seconds=120.0))
listener = TransformListener(buffer, node)
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
markers_pub = node.create_publisher(MarkerArray, '/planning/markers', latched)
trajectory_pub = node.create_publisher(DisplayTrajectory, '/display_planned_path', latched)
moveit = MoveItPy(node_name='moveit_py', config_dict=config)
monitor = moveit.get_planning_scene_monitor()
component = moveit.get_planning_component('gantry')
model = moveit.get_robot_model()
last_cloud = None
fused_cloud = None
base = None
relay_enabled = LIVE
if LIVE:
    cloud_pub = node.create_publisher(PointCloud2, '/sucker/planning_cloud', qos_profile_sensor_data)

# Track incoming clouds and retain the latest fused map for export.
def cloud_callback(msg):
    global last_cloud
    last_cloud = time.monotonic()
    if relay_enabled:
        cloud_pub.publish(msg)

def fused_callback(msg):
    global fused_cloud
    fused_cloud = msg

# Transform the camera-frame target and offset the goal toward the camera.
def target_and_goal(msg, transform):
    point = do_transform_point(msg, transform).point
    base = np.array([point.x, point.y, point.z])
    t = transform.transform.translation
    camera = np.array([t.x, t.y, t.z])
    goal = base + (STANDOFF + TOOL_HALF_LENGTH) * (camera - base) / np.linalg.norm(camera - base)
    return base, goal

def within_limits(goal):
    return all(lo <= value <= hi for value, lo, hi in zip(goal, lower, upper))

# Check the tool box against the current planning scene.
def goal_free(goal):
    state = RobotState(model)
    state.set_to_default_values()
    state.joint_positions = dict(zip(('x', 'y', 'z'), goal))
    state.update()
    with monitor.read_only() as scene:
        return not scene.is_state_colliding(robot_state=state, joint_model_group_name='gantry')

node.create_subscription(PointCloud2, '/zed/zed_node/point_cloud/cloud_registered', cloud_callback, qos_profile_sensor_data)
node.create_subscription(PointCloud2, '/zed/zed_node/mapping/fused_cloud', fused_callback, 1)
if LIVE:
    latest = None
    stable = deque(maxlen=5)
    locked_pub = node.create_publisher(PointStamped, '/sucker/locked_target', latched)
    def target_callback(msg):
        global latest
        latest = msg
    node.create_subscription(PointStamped, '/sucker/target', target_callback, 10)
    node.get_logger().info('Waiting for five stable map-frame detections')
    while rclpy.ok() and (base is None or last_cloud is None):
        rclpy.spin_once(node, timeout_sec=0.05)
        if base is not None or latest is None:
            continue
        stamp = Time.from_msg(latest.header.stamp)
        if not buffer.can_transform('map', latest.header.frame_id, stamp):
            continue
        transform = buffer.lookup_transform('map', latest.header.frame_id, stamp)
        candidate, candidate_goal = target_and_goal(latest, transform)
        if not within_limits(candidate_goal) or not goal_free(candidate_goal):
            latest = None
            continue
        stable.append(candidate)
        if len(stable) == 5 and all(np.linalg.norm(a - b) <= 0.02 for a in stable for b in stable):
            base, goal = candidate, candidate_goal
            locked_pub.publish(latest)
            node.get_logger().info(f'Locked target in map: {base.tolist()}')
        latest = None
    # Freeze the octomap during planning after an OMPL path failed collision validation.
    until = time.monotonic() + 1.0
    while rclpy.ok() and time.monotonic() < until:
        rclpy.spin_once(node, timeout_sec=0.05)
    relay_enabled = False
    time.sleep(0.5)
else:
    node.get_logger().info('Waiting for SVO clouds and target timestamp TF')
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
        stamp = Time(nanoseconds=STAMP)
        if base is None and buffer.can_transform('map', 'zed_left_camera_frame_optical', stamp):
            transform = buffer.lookup_transform('map', 'zed_left_camera_frame_optical', stamp)
            p = PointStamped()
            p.point.x, p.point.y, p.point.z = TARGET['point_camera_optical_m']
            base, goal = target_and_goal(p, transform)
            if not within_limits(goal):
                node.get_logger().warning(f'Goal outside joint limits: {goal.tolist()}')
        if last_cloud and time.monotonic() - last_cloud > CLOUD_TIMEOUT:
            break
    time.sleep(1.0)
# Publish trajectories and map-frame markers for RViz.
def publish(paths, trajectories):
    if trajectories:
        display = DisplayTrajectory()
        display.trajectory_start = RobotStateMsg()
        display.trajectory_start.joint_state.name = ['x', 'y', 'z']
        display.trajectory_start.joint_state.position = [0., 0., 0.]
        display.trajectory = trajectories
        trajectory_pub.publish(display)
    # Publish map-frame base, goal, and path markers for RViz.
    markers = MarkerArray()
    for i, (position, color) in enumerate(((base, (1., 0.1, 0.4)), (goal, (1., 1., 1.)))):
        m = Marker()
        m.header.frame_id = 'map'; m.ns = 'points'; m.id = i; m.type = Marker.SPHERE; m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, position)
        m.pose.orientation.w = 1.0; m.scale.x = m.scale.y = m.scale.z = 0.05
        m.color.r, m.color.g, m.color.b = color; m.color.a = 1.0
        markers.markers.append(m)
    # Show the centered tool box at the goal alongside the animated trajectory.
    box = Marker()
    box.header.frame_id = 'map'; box.ns = 'goal_tool'; box.id = 0; box.type = Marker.CUBE; box.action = Marker.ADD
    box.pose.position.x, box.pose.position.y, box.pose.position.z = map(float, goal)
    box.pose.orientation.w = 1.0; box.scale.x, box.scale.y, box.scale.z = 0.10, 0.06, 0.06
    box.color.r, box.color.g, box.color.b, box.color.a = 1.0, 0.5, 0.0, 0.8
    markers.markers.append(box)
    for i, ((planner, (waypoints, _, _)), color) in enumerate(zip(paths.items(), ((0.1, 1., 1.), (1., 0., 1.)))):
        line = Marker()
        line.header.frame_id = 'map'; line.ns = 'path'; line.id = i; line.type = Marker.LINE_STRIP; line.action = Marker.ADD
        line.pose.orientation.w = 1.0; line.scale.x = 0.012
        line.color.r, line.color.g, line.color.b = color; line.color.a = 1.0
        line.points = [Point(x=p[0], y=p[1], z=p[2]) for p in waypoints]
        markers.markers.append(line)
    markers_pub.publish(markers)

# Plan from the gantry origin to the goal using MoveIt and OMPL.
start_state, goal_state = RobotState(model), RobotState(model)
start_state.set_to_default_values(); goal_state.set_to_default_values()
start_state.joint_positions = dict(zip(('x', 'y', 'z'), (0., 0., 0.)))
goal_state.joint_positions = dict(zip(('x', 'y', 'z'), goal))
start_state.update(); goal_state.update()
component.set_start_state(robot_state=start_state)
component.set_goal_state(robot_state=goal_state)
result = component.plan()
paths = {}
trajectories = []
waypoints = []
if result.trajectory is not None:
    trajectory = result.trajectory.get_robot_trajectory_msg()
    order = [trajectory.joint_trajectory.joint_names.index(j) for j in ('x', 'y', 'z')]
    waypoints = [[p.positions[i] for i in order] for p in trajectory.joint_trajectory.points]
    trajectories.append(trajectory)
paths['ompl'] = (waypoints, bool(result), result.planning_time if waypoints else None)
publish(paths, trajectories)

# Run the course RRT* with the same scene and gantry joint limits.
with monitor.read_only() as scene:
    goal_collision = scene.is_state_colliding(robot_state=goal_state, joint_model_group_name='gantry')
    octomap = scene.planning_scene_message.world.octomap.octomap
    check_state = RobotState(model)
    check_state.set_to_default_values()
    def point_free(position):
        check_state.joint_positions = dict(zip(('x', 'y', 'z'), position))
        check_state.update()
        return not scene.is_state_colliding(robot_state=check_state, joint_model_group_name='gantry')
    started = time.perf_counter()
    waypoints, reached = rrt_star([0., 0., 0.], goal, lower, upper, point_free,
                         max_distance=0.10, search_radius=0.20, n_nodes=10000,
                         delta=0.10, max_time=10.0)
    planning_time = time.perf_counter() - started
paths['rrt_star'] = (waypoints, reached, planning_time)
# Convert the RRT* waypoints to a timed trajectory for RViz.
if waypoints:
    trajectory = RobotTrajectory()
    trajectory.joint_trajectory.joint_names = ['x', 'y', 'z']
    elapsed = 0.0
    for i, waypoint in enumerate(waypoints):
        if i:
            elapsed += max(math.dist(waypoints[i - 1], waypoint) / 0.1, 0.001)
        point = JointTrajectoryPoint()
        point.positions = waypoint
        point.time_from_start = Duration(seconds=elapsed).to_msg()
        trajectory.joint_trajectory.points.append(point)
    trajectories.append(trajectory)
publish(paths, trajectories)
# Save path metrics and waypoints for both planners.
for planner, (waypoints, reached, planning_time) in paths.items():
    length = sum(math.dist(a, b) for a, b in zip(waypoints, waypoints[1:]))
    distance = math.dist(waypoints[-1], goal) if waypoints else None
    report = {'success': distance is not None and distance < 0.01, 'planning_time_s': planning_time,
              'distance_to_goal_m': distance,
              'path_length_m': length if waypoints else None, 'waypoints_xyz_m': waypoints,
              'base_map_m': base.tolist(), 'goal_map_m': goal.tolist(), 'goal_collision': goal_collision,
              'planner': planner}
    (OUT / f'path_{planner}.json').write_text(json.dumps(report, indent=2) + '\n')
    with (OUT / f'path_{planner}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x', 'y', 'z'])
        writer.writerows(waypoints)
    node.get_logger().info('Result: ' + json.dumps(report))

# Save the fused cloud as binary PLY with unpacked RGB colors.
if fused_cloud is not None:
    points = point_cloud2.read_points(fused_cloud, field_names=['x', 'y', 'z', 'rgb'])
    points = points[np.isfinite(points['x']) & np.isfinite(points['y']) & np.isfinite(points['z'])]
    rgb = points['rgb'].view(np.uint32)
    ply = np.empty(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                       ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    for field in ('x', 'y', 'z'):
        ply[field] = points[field]
    ply['red'], ply['green'], ply['blue'] = (rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255
    with (OUT / 'fused_cloud.ply').open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\n'
                 f'element vertex {len(ply)}\nproperty float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        ply.tofile(f)
    node.get_logger().info(f'Saved fused cloud: {len(ply)} points')
else:
    node.get_logger().warning('No fused cloud received; fused_cloud.ply was not saved')

# Save the planning scene octree for offline viewing and comparison.
if octomap.id == 'OcTree' and octomap.data:
    data = bytes(octomap.data)
    with (OUT / 'occupancy.ot').open('wb') as f:
        f.write(f'# Octomap OcTree file\nid OcTree\nsize {len(data) // 5}\nres {octomap.resolution}\ndata\n'.encode())
        f.write(data)
else:
    node.get_logger().warning('No OcTree in planning scene; occupancy.ot was not saved')
while rclpy.ok():
    rclpy.spin_once(node, timeout_sec=0.2)
