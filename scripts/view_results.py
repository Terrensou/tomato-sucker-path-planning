#!/usr/bin/env python3
"""Load saved cloud, OctoMap and paths into an interactive viewer without ROS."""
import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[1]


def occupied_leaves(path):
    # Read the OctoMap header and the serialized tree data.
    with path.open('rb') as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError('Missing OctoMap data header')
            if line.strip() == b'data':
                break
            if line.strip():
                header.append(line.split())
        resolution = float(next(line[1] for line in header if line[0] == b'res'))
        data = f.read()
    leaves = []
    offset = 0

    # Each node stores a float log-odds value and a byte of child bits.
    def read_node(origin, size, depth):
        nonlocal offset
        value, mask = struct.unpack_from('<fB', data, offset)
        offset += 5
        if not mask:
            if value > 0:
                leaves.append((*origin, size))
            return
        if depth == 16:
            raise ValueError('OctoMap exceeds depth 16')
        half = size / 2
        for child in range(8):
            if mask & (1 << child):
                read_node(origin + half * np.array([child & 1, (child >> 1) & 1, (child >> 2) & 1]), half, depth + 1)

    # Traverse from the root and return each occupied leaf as x, y, z, size.
    read_node(np.full(3, -32768 * resolution), 65536 * resolution, 0)
    if offset != len(data):
        raise ValueError('Unexpected trailing OctoMap data')
    return np.asarray(leaves, dtype=float).reshape(-1, 4)


def make_scene(folder):
    # Load the cloud and turn occupied OctoMap leaves into displayable boxes.
    cloud = pv.read(folder / 'fused_cloud.ply')
    leaves = occupied_leaves(folder / 'occupancy.ot')
    # Batch all boxes into one mesh, preserving the size of pruned leaves.
    cube = pv.Cube(bounds=(0, 1, 0, 1, 0, 1)).triangulate()
    vertices = (leaves[:, None, :3] + leaves[:, None, 3:] * cube.points).reshape(-1, 3)
    triangles = cube.faces.reshape(-1, 4)[:, 1:]
    indices = triangles[None, :, :] + 8 * np.arange(len(leaves))[:, None, None]
    faces = np.column_stack((np.full(indices.size // 3, 3), indices.reshape(-1, 3)))
    voxels = pv.PolyData(vertices, faces)
    voxels['height'] = np.repeat(leaves[:, 2] + leaves[:, 3] / 2, 8)
    # Load both paths and the map-frame target and goal.
    paths = {}
    for name in ('ompl', 'rrt_star'):
        with (folder / f'path_{name}.csv').open(newline='') as f:
            paths[name] = np.array([[float(row[k]) for k in ('x', 'y', 'z')] for row in csv.DictReader(f)]).reshape(-1, 3)
    report = json.loads((folder / 'path_ompl.json').read_text())
    base, goal = np.array(report['base_map_m']), np.array(report['goal_map_m'])

    # Build the scene and add a checkbox for each display layer.
    plotter = pv.Plotter(title='Saved planning results', window_size=(1100, 800))
    plotter.set_background('#202124')
    layers = {
        'Cloud': [plotter.add_mesh(cloud, scalars='RGB', rgb=True, lighting=False, point_size=3)],
        'Occupied voxels': [plotter.add_mesh(voxels, scalars='height', cmap='coolwarm', show_scalar_bar=False)],
        **{label: [plotter.add_mesh(pv.lines_from_points(paths[name]), color=color, line_width=3)]
           if len(paths[name]) >= 2 else []
           for name, label, color in (('ompl', 'OMPL path', 'cyan'), ('rrt_star', 'RRT* path', 'magenta'))},
        'Base': [plotter.add_mesh(pv.Sphere(radius=0.015, center=base), color='red')],
        'Goal': [plotter.add_mesh(pv.Sphere(radius=0.015, center=goal), color='white')],
        'Tool box': [plotter.add_mesh(pv.Box(bounds=(goal[0] - 0.05, goal[0] + 0.05, goal[1] - 0.03,
                                                      goal[1] + 0.03, goal[2] - 0.03, goal[2] + 0.03)), color='orange')],
        'Origin axes': [plotter.add_mesh(pv.Arrow(direction=direction, scale=0.1), color=color)
                        for direction, color in zip(np.eye(3), ('red', 'green', 'blue'))],
    }
    for i, (name, actors) in enumerate(layers.items()):
        visible = name != 'Occupied voxels'
        for actor in actors:
            actor.SetVisibility(visible)
        def toggle(value, actors=actors):
            for actor in actors:
                actor.SetVisibility(value)
        y = 20 + (len(layers) - i - 1) * 30
        plotter.add_checkbox_button_widget(toggle, value=visible, position=(10, y), size=22)
        plotter.add_text(name, position=(40, y + 2), font_size=11, color='white')

    plotter.add_axes(interactive=False, viewport=(0.7, 0, 1, 0.3), color='white')
    plotter.camera_position = [(3, -3, 3), (0, 0, 0), (0, 0, 1)]
    plotter.reset_camera()
    return plotter


# Open the default results folder or the folder given on the command line.
if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('outputs/2026-08-04T15_02_36P07')
    make_scene(folder if folder.is_absolute() else ROOT / folder).show()
