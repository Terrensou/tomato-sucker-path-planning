"""Shared ONNX node detection and depth projection."""
import cv2
import numpy as np
import onnxruntime as ort

NAMES = ('main_stem_up', 'node', 'main_stem_down', 'petiole', 'sucker')


def create_session(model):
    ort.preload_dlls()
    return ort.InferenceSession(str(model), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])


def detect(session, image):
    # Letterbox the image to the model's 640 x 640 input.
    h, w = image.shape[:2]
    gain = min(640 / h, 640 / w)
    size = (round(w * gain), round(h * gain))
    pad_x, pad_y = (640 - size[0]) / 2, (640 - size[1]) / 2
    resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR) if size != (w, h) else image
    padded = cv2.copyMakeBorder(resized, round(pad_y - .1), round(pad_y + .1),
                                round(pad_x - .1), round(pad_x + .1),
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    # output0 stores box score at 4 and five (x, y, confidence) keypoints at 37:52.
    rows = session.run(['output0'], {session.get_inputs()[0].name: tensor})[0][0].T
    row = rows[np.argmax(rows[:, 4])]
    points = row[37:52].reshape(5, 3).copy()
    points[:, 0] = (points[:, 0] - pad_x) / gain
    points[:, 1] = (points[:, 1] - pad_y) / gain
    box = np.r_[row[:2] - row[2:4] / 2, row[:2] + row[2:4] / 2]
    box[[0, 2]] = np.clip((box[[0, 2]] - pad_x) / gain, 0, w)
    box[[1, 3]] = np.clip((box[[1, 3]] - pad_y) / gain, 0, h)
    return float(row[4]), points, box


def point_from_depth(node, depth, intrinsics):
    u, v = map(float, node[:2])
    fx, fy, cx, cy = intrinsics
    h, w = depth.shape
    x, y = min(w - 1, int(u + .5)), min(h - 1, int(v + .5))
    # Use the median finite depth in a 7 x 7 window, then back-project in meters.
    patch = depth[max(0, y-3):min(h, y+4), max(0, x-3):min(w, x+4)]
    z = float(np.nanmedian(np.where(np.isfinite(patch), patch, np.nan)))
    if np.isnan(z):
        return None
    return [(u-cx)*z/fx, (v-cy)*z/fy, z]


def draw_detection(image, box, points):
    image = image.copy()
    cv2.rectangle(image, tuple(map(round, box[:2])), tuple(map(round, box[2:])), (0, 255, 0), 3)
    for i, (u, v, confidence) in enumerate(points):
        point = (round(float(u)), round(float(v)))
        color = (0, 0, 255) if i == 1 else (0, 255, 255)
        cv2.circle(image, point, 7, color, -1)
        cv2.putText(image, NAMES[i], (point[0] + 10, point[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)
    return image
