#!/usr/bin/env python3
"""Detect a node in synchronized ZED images and publish its optical-frame point."""
import json
import sys
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from node_detector import create_session, detect, draw_detection, point_from_depth

model, output, svo = sys.argv[1:]
output = Path(output)
rclpy.init(args=[])
node = rclpy.create_node('detect_live')
session = create_session(model)
node.get_logger().info(f'ONNX providers: {session.get_providers()}')
target_pub = node.create_publisher(PointStamped, '/sucker/target', 10)
image_pub = node.create_publisher(Image, '/sucker/detection_image', 10)
intrinsics = None
recent = {}


def camera_info(msg):
    global intrinsics
    intrinsics = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])


# Detect and back-project the node in timestamp-matched image and depth frames.
def frame(image_msg, depth_msg):
    if intrinsics is None:
        return
    channels = 4 if image_msg.encoding in ('bgra8', 'rgba8') else 3
    raw = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(image_msg.height, image_msg.step)
    image = raw[:, :image_msg.width * channels].reshape(image_msg.height, image_msg.width, channels)
    if channels == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR if image_msg.encoding == 'bgra8' else cv2.COLOR_RGBA2BGR)
    elif image_msg.encoding == 'rgb8':
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    depth = np.frombuffer(depth_msg.data, dtype=np.float32).reshape(depth_msg.height, depth_msg.step // 4)[:, :depth_msg.width]
    score, points, box = detect(session, image)
    point = point_from_depth(points[1], depth, intrinsics) if points[1, 2] >= .5 else None
    if point is None or point[2] <= 0:
        return
    annotated = draw_detection(image, box, points)
    msg = Image()
    msg.header = image_msg.header
    msg.height, msg.width = annotated.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    msg.data = annotated.tobytes()
    image_pub.publish(msg)
    stamp = image_msg.header.stamp
    key = (stamp.sec, stamp.nanosec)
    fx, fy, cx, cy = intrinsics
    recent[key] = (annotated, {'svo': svo, 'model': model, 'svo_timestamp_ns': stamp.sec * 1000000000 + stamp.nanosec,
                    'node_uv': [float(v) for v in points[1, :2]], 'depth_m': point[2],
                    'point_camera_optical_m': point, 'box_score': score, 'node_conf': float(points[1, 2]),
                    'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy})
    if len(recent) > 20:
        del recent[next(iter(recent))]
    target = PointStamped()
    target.header = image_msg.header
    target.point.x, target.point.y, target.point.z = point
    target_pub.publish(target)


# Save the image and metadata for the detection chosen by the planner.
def locked(msg):
    key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
    if key in recent:
        image, target = recent[key]
        output.mkdir(parents=True, exist_ok=True)
        (output / 'target.json').write_text(json.dumps(target, indent=2, allow_nan=False) + '\n')
        cv2.imwrite(str(output / 'target.png'), image)
        node.get_logger().info(f'Saved locked target in {output}')


node.create_subscription(CameraInfo, '/zed/zed_node/rgb/color/rect/camera_info', camera_info, qos_profile_sensor_data)
node.create_subscription(PointStamped, '/sucker/locked_target', locked, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
image_sub = message_filters.Subscriber(node, Image, '/zed/zed_node/rgb/color/rect/image', qos_profile=latest)
depth_sub = message_filters.Subscriber(node, Image, '/zed/zed_node/depth/depth_registered', qos_profile=latest)
sync = message_filters.TimeSynchronizer([image_sub, depth_sub], 5)
sync.registerCallback(frame)
rclpy.spin(node)
