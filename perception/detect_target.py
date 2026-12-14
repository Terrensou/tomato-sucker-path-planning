#!/usr/bin/env python3
"""Find a node in a ZED recording and save its 3-D point and annotated image."""
import argparse
import json
from pathlib import Path

import cv2
import pyzed.sl as sl
from node_detector import create_session, detect, point_from_depth, draw_detection

# Choose the recording, model, and minimum node confidence.
ROOT = Path(__file__).resolve().parent.parent
SVO = ROOT / 'data/svo/2026-08-04T15_02_36P07.svo2'
MODEL = ROOT / 'perception_model/onnx/M2G_FULL_yolo11m_heatmap_paf_bbox_batch2_seed71_best_b1_640_fp32_opset17.onnx'

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--svo', type=Path, default=SVO)
parser.add_argument('--model', type=Path, default=MODEL)
args = parser.parse_args()
SVO, MODEL = args.svo.resolve(), args.model.resolve()
OUTPUT = ROOT / 'outputs' / SVO.stem

# Open the model and recording; depth is returned in meters.
session = create_session(MODEL)
init = sl.InitParameters()
init.set_from_svo_file(str(SVO))
init.svo_real_time_mode = False
init.depth_mode = sl.DEPTH_MODE.NEURAL_PLUS
init.coordinate_units = sl.UNIT.METER
camera = sl.Camera()
assert camera.open(init) == sl.ERROR_CODE.SUCCESS
intr = camera.get_camera_information().camera_configuration.calibration_parameters.left_cam
fx, fy, cx, cy = map(float, (intr.fx, intr.fy, intr.cx, intr.cy))
image_mat, depth_mat = sl.Mat(), sl.Mat()
best_score = -1.0
best = None

# Check the top-scoring detection in each frame and keep the best valid node.
while True:
    status = camera.grab()
    if status == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
        break
    assert status == sl.ERROR_CODE.SUCCESS, status
    assert camera.retrieve_image(image_mat, sl.VIEW.LEFT) == sl.ERROR_CODE.SUCCESS
    image = cv2.cvtColor(image_mat.get_data(), cv2.COLOR_BGRA2BGR)
    detection = detect(session, image)
    score, points, box = detection
    if score <= best_score or points[1, 2] < 0.5:
        continue
    assert camera.retrieve_measure(depth_mat, sl.MEASURE.DEPTH) == sl.ERROR_CODE.SUCCESS
    u, v, confidence = map(float, points[1])
    point = point_from_depth(points[1], depth_mat.get_data(), (fx, fy, cx, cy))
    if point is None:
        continue
    z = point[2]
    best_score = score
    # Back-project the node into the left camera optical frame, in meters.
    best = {'svo': str(SVO), 'model': str(MODEL), 'frame_idx': int(camera.get_svo_position()),
            'svo_timestamp_ns': int(camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()),
            'node_uv': [u, v], 'depth_m': z,
            'point_camera_optical_m': point,
            'box_score': score, 'node_conf': confidence, 'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy}
    best_image, best_box, best_points = image.copy(), box.copy(), points.copy()

# Save the selected target metadata and an image showing the box and keypoints.
camera.close()
assert best is not None, 'No valid node found'
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / 'target.json').write_text(json.dumps(best, indent=2, allow_nan=False) + '\n')
best_image = draw_detection(best_image, best_box, best_points)
assert cv2.imwrite(str(OUTPUT / 'target.png'), best_image)
