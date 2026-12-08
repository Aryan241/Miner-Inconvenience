"""Estimate candidate road edges along a supplied approximate image-space route."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates


def trace_edges(rgb, route_xy, min_half_width_px, max_half_width_px):
    """Return left and right edge offsets and image positions per route point.

    Candidate edges are the strongest outward brightness drops. A continuity
    penalty discourages jumps between adjacent stations. Inputs are pixels.
    """
    route = np.asarray(route_xy, dtype=float)
    if len(route) < 3 or not 1 <= min_half_width_px < max_half_width_px:
        raise ValueError("Supply at least three route points and an increasing half-width range")
    tangent = np.gradient(route, axis=0)
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths == 0):
        raise ValueError("The route must have a nonzero tangent at every station")
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / lengths[:, None]
    offsets = np.arange(max_half_width_px + 5)
    brightness = np.asarray(rgb, dtype=float).mean(axis=2)
    widths = np.arange(min_half_width_px, max_half_width_px + 1)
    penalty = 0.55 * np.abs(widths[:, None] - widths)
    edges = []
    for sign in (-1, 1):
        ray = route[:, None, :] + sign * normal[:, None, :] * offsets[None, :, None]
        profiles = map_coordinates(brightness, [ray[..., 1], ray[..., 0]], order=1,
                                   mode="constant", cval=np.nan)
        gradient = -gaussian_filter1d(profiles, 2, axis=1, order=1)[:, widths]
        populated = np.isfinite(gradient).any(axis=1)
        distances = np.full(len(route), np.nan)
        for part in np.split(np.flatnonzero(populated),
                             np.flatnonzero(np.diff(np.flatnonzero(populated)) > 1) + 1):
            if not part.size:
                continue
            scores = np.where(np.isfinite(gradient[part]), gradient[part], -np.inf)
            best = scores[0]
            parents = []
            for row in scores[1:]:
                transitions = best[:, None] - penalty
                parents.append(transitions.argmax(axis=0))
                best = row + transitions.max(axis=0)
            state = best.argmax()
            for position, parent in zip(part[:0:-1], reversed(parents), strict=True):
                distances[position] = widths[state]
                state = parent[state]
            distances[part[0]] = widths[state]
        edges.append((distances, route + sign * normal * distances[:, None]))
    return tuple(edges)
