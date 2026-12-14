#!/usr/bin/env python3
"""Plan a path from start to goal using course RRT* and collision checks."""
import time

import numpy as np


def rrt_star(start, goal, lower, upper, point_free, max_distance=0.05,
             search_radius=0.15, n_nodes=5000, delta=0.05, max_time=None):
    # Initialize the tree at the start and keep each node's parent index.
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    nodes = np.empty((n_nodes + 1, len(start)))
    nodes[0] = start
    parents = [-1]

    # Compute a node's path length back to the root.
    def cost(i):
        total = 0.0
        while parents[i] != -1:
            total += np.linalg.norm(nodes[i] - nodes[parents[i]])
            i = parents[i]
        return total

    def edge_points(a, b):
        # Approximate the intersection by stepping along the edge at most 2 mm.
        steps = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.002)))
        return (a + (b - a) * (i / steps) for i in range(1, steps + 1))

    def edge_free(a, b):
        return all(point_free(p) for p in edge_points(a, b))

    # Grow and improve the tree until a goal path is found.
    started = time.monotonic()
    for k in range(n_nodes):
        # Stop after the time limit.
        if max_time is not None and time.monotonic() - started > max_time:
            break
        # Sample uniformly in configuration space and find the nearest node.
        sample = np.random.uniform(lower, upper)
        count = len(parents)
        distances = np.linalg.norm(nodes[:count] - sample, axis=1)
        nearest = int(np.argmin(distances))
        # Steer at most max_distance from the nearest node.
        if distances[nearest] < max_distance:
            new = sample
        else:
            new = nodes[nearest] + max_distance * (sample - nodes[nearest]) / distances[nearest]
        # If the edge hits an obstacle, stop at its last collision-free point.
        last = nodes[nearest]
        for p in edge_points(nodes[nearest], new):
            if not point_free(p):
                break
            last = p
        new = last
        if np.array_equal(new, nodes[nearest]):
            continue
        nodes[count] = new
        parents.append(nearest)
        neighbors = np.flatnonzero(np.linalg.norm(nodes[:count] - new, axis=1) < search_radius)
        # Choose the least-cost parent among nearby nodes.
        for neighbor in neighbors:
            tentative = cost(neighbor) + np.linalg.norm(nodes[neighbor] - new)
            # The pseudocode omits these edge checks; they ensure a valid path.
            if tentative < cost(count) and edge_free(nodes[neighbor], new):
                parents[count] = int(neighbor)
        # Rewire nearby nodes through the new node when that reduces cost.
        for neighbor in neighbors:
            tentative = cost(count) + np.linalg.norm(nodes[neighbor] - new)
            if tentative < cost(neighbor) and edge_free(new, nodes[neighbor]):
                parents[neighbor] = count
        # Connect to the goal and return its parent chain on success.
        if np.linalg.norm(new - goal) < delta and edge_free(new, goal):
            path = [goal.tolist()]
            i = count
            while i != -1:
                path.append(nodes[i].tolist())
                i = parents[i]
            return path[::-1], True
    # Return best partial path on failure
    i = int(np.argmin(np.linalg.norm(nodes[:len(parents)] - goal, axis=1)))
    path = []
    while i != -1:
        path.append(nodes[i].tolist())
        i = parents[i]
    return path[::-1], False


# Run a small 2-D example with a rectangular obstacle.
if __name__ == '__main__':
    np.random.seed(7)
    def point_free(p):
        return not (0.35 <= p[0] <= 0.65 and 0.25 <= p[1] <= 0.75)
    path, reached = rrt_star([0.1, 0.5], [0.9, 0.5], [0, 0], [1, 1], point_free)
    length = sum(np.linalg.norm(np.asarray(a) - b) for a, b in zip(path, path[1:])) if path else 0
    print(f'success: {reached}, path length: {length:.3f}')
