#!/usr/bin/env python3
"""Compare saved paths and occupied voxels; write plots and a metrics CSV."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from view_results import occupied_leaves

# Load the occupied voxel bounds and prepare three map-frame views.
ROOT = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('outputs/2026-08-04T15_02_36P07')
folder = folder if folder.is_absolute() else ROOT / folder
voxels = occupied_leaves(folder / 'occupancy.ot')
if not len(voxels):
    raise ValueError('No occupied voxels in occupancy.ot; clearance is undefined')
low, high = voxels[:, :3], voxels[:, :3] + voxels[:, 3, None]
centres = (low + high) / 2
fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
views = [(0, 1, 'Top XY'), (0, 2, 'Side XZ'), (1, 2, 'Front YZ')]
for ax, (x, y, title) in zip(axes.flat, views):
    ax.scatter(centres[:, x], centres[:, y], s=1, c='lightgrey', rasterized=True)
    ax.set(title=title, xlabel=f'{"xyz"[x]} (m)', ylabel=f'{"xyz"[y]} (m)')
    ax.set_aspect('equal', adjustable='box')

# Measure each saved path and draw it in the three views.
rows = []
for name, label, color in [('ompl', 'OMPL', 'cyan'), ('rrt_star', 'RRT*', 'magenta')]:
    report = json.loads((folder / f'path_{name}.json').read_text())
    points = np.asarray(report['waypoints_xyz_m'], dtype=float).reshape(-1, 3)
    base, goal = np.asarray(report['base_map_m']), np.asarray(report['goal_map_m'])
    start = points[0] if len(points) else np.zeros(3)
    direct = np.linalg.norm(goal - start)
    length = report['path_length_m']
    minimum = mean = angle = None
    if len(points):
        segments = np.diff(points, axis=0)
        sizes = np.linalg.norm(segments, axis=1)
        # Drop zero-length segments before interpolation and angle calculation.
        keep = np.r_[True, sizes > 1e-12]
        points = points[keep]
        segments = np.diff(points, axis=0)
        sizes = np.linalg.norm(segments, axis=1)
        # Sample the path every 5 mm, including its endpoint.
        distance = np.r_[0., np.cumsum(sizes)]
        samples = np.r_[np.arange(0, distance[-1], 0.005), distance[-1]]
        positions = np.column_stack([np.interp(samples, distance, points[:, i]) for i in range(3)])
        # Measure the gap between each tool box and the nearest occupied voxel.
        clearance = []
        for position in positions:
            box_low = position + [-0.05, -0.03, -0.03]
            box_high = position + [0.05, 0.03, 0.03]
            gap = np.maximum(np.maximum(low - box_high, box_low - high), 0.)
            clearance.append(np.sqrt(np.min(np.sum(gap * gap, axis=1))))
        minimum, mean = float(np.min(clearance)), float(np.mean(clearance))
        # Sum the changes in direction between consecutive segments.
        if len(segments) > 1:
            cosines = np.sum(segments[:-1] * segments[1:], axis=1) / (sizes[:-1] * sizes[1:])
            angle = float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).sum())
        else:
            angle = 0.
        axes[1, 1].plot(samples, clearance, color=color, label=label)
        for ax, (x, y, _) in zip(axes.flat, views):
            ax.plot(points[:, x], points[:, y], color=color, linewidth=2, label=label)
    rows.append({'planner': label, 'success': report['success'], 'planning_time_s': report['planning_time_s'],
                 'path_length_m': length, 'distance_to_goal_m': report.get('distance_to_goal_m'),
                 'waypoints': len(report['waypoints_xyz_m']),
                 'straight_distance_m': direct, 'length_ratio': length / direct if length is not None and direct else None,
                 'min_clearance_m': minimum, 'mean_clearance_m': mean, 'turning_angle_deg': angle})

# Mark the shared start, target base, and goal, then save the comparison.
for ax, (x, y, _) in zip(axes.flat, views):
    for point, label, color, marker in [(start, 'Start', 'green', 'o'), (base, 'Base', 'red', 'x'),
                                         (goal, 'Goal', 'blue', '*')]:
        ax.scatter(point[x], point[y], c=color, marker=marker, s=60, label=label, zorder=3)
    ax.legend(loc='best', fontsize='small')
axes[1, 1].set(title='Tool clearance', xlabel='Distance travelled (m)', ylabel='Clearance (m)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].legend()
fig.savefig(folder / 'compare_paths.png', dpi=160)
with (folder / 'compare_paths.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(' | '.join(rows[0]))
for row in rows:
    print(' | '.join(f'{value:.4f}' if isinstance(value, (float, np.floating)) else str(value) for value in row.values()))
