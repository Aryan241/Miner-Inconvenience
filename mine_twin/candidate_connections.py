"""Propose short connections between image-supported road candidates."""

from itertools import combinations

import numpy as np
from shapely.geometry import LineString, Point


def propose_connections(routes, scores, transform, *, max_gap_m=40):
    """Join facing endpoints where the image model supports the intervening line."""
    endpoints = []
    for index, route in enumerate(routes):
        lookback = min(10, route.length / 2)
        for distance, inner in ((0, lookback), (route.length, route.length - lookback)):
            point = np.asarray(route.interpolate(distance).coords[0])
            direction = point - np.asarray(route.interpolate(inner).coords[0])
            norm = np.linalg.norm(direction)
            if norm > 0:
                endpoints.append((index, point, direction / norm))

    pixel = ~transform
    proposed = []
    for first, second in combinations(range(len(endpoints)), 2):
        i, start, direction = endpoints[first]
        j, end, reverse = endpoints[second]
        if i == j:
            continue
        delta = end - start
        length = np.linalg.norm(delta)
        if not 2 <= length <= max_gap_m:
            continue
        heading = delta / length
        if min(direction @ heading, -reverse @ heading) < .8:
            continue
        line = LineString([start, end])
        if any(route.distance(Point(line.interpolate(.5, normalized=True))) < 2 for route in routes):
            continue
        positions = np.linspace(start, end, int(np.ceil(length)) + 1)
        cols, rows = np.floor([pixel * point for point in positions]).astype(int).T
        if not ((rows >= 0) & (rows < scores.shape[0])
                & (cols >= 0) & (cols < scores.shape[1])).all():
            continue
        support = scores[rows, cols]
        if np.isfinite(support).all() and np.mean(support) >= .35 and np.min(support) >= .1:
            proposed.append((float(np.mean(support)), first, second, line))

    used = set()
    for _, first, second, line in sorted(proposed, key=lambda item: (-item[0], item[3].length)):
        if first not in used and second not in used:
            used.update((first, second))
            yield line
