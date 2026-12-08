"""Check candidate road widths on image transects with unambiguous reference edges."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import rotate


def runs(line):
    return np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(-1, 2)


def compare_edges(reference, prediction, spacing=8):
    """Yield paired edge offsets for complete, single-road transects.

    Coordinates and offsets are pixels. Transects run perpendicular to the estimated
    overall road direction in the reference mask.
    """
    points = np.argwhere(reference)
    if len(points) < 2:
        return
    direction = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    angle = -np.degrees(np.arctan2(direction[1], direction[0]))
    footprint = rotate(np.ones_like(reference), angle, order=0)
    reference = rotate(reference, angle, order=0)
    prediction = rotate(prediction, angle, order=0)
    for station in range(spacing // 2, len(reference), spacing):
        intervals = runs(reference[station])
        if len(intervals) != 1:
            continue
        left, right = intervals[0]
        if left == 0 or right == reference.shape[1] or not footprint[station, [left-1, right]].all():
            continue
        midpoint = (left + right - 1) // 2
        predicted = [(a, b) for a, b in runs(prediction[station]) if a <= midpoint < b]
        pair = predicted[0] if predicted else None
        if (pair is None or pair[0] == 0 or pair[1] == reference.shape[1]
                or not footprint[station, [pair[0]-1, pair[1]]].all()):
            yield station, right - left, None, None
        else:
            yield station, right - left, pair[0] - left, pair[1] - right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison_image", type=Path, help="Three-column 224-pixel Mildred comparison")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with Image.open(args.comparison_image) as image:
        pixels = np.asarray(image.convert("L"))
    if pixels.shape != (1150, 672):
        parser.error("Expected the 672 by 1150 Mildred comparison")
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "transect_px", "reference_span_px", "first_edge_offset_px",
                         "second_edge_offset_px", "span_error_px"])
        for panel in range(5):
            rows = pixels[28 + 224*panel:28 + 224*(panel+1)]
            for station, width, first, second in compare_edges(rows[:, 224:448] > 127, rows[:, 448:] > 127):
                writer.writerow([panel+1, station, width, first, second,
                                 None if first is None else second - first])


if __name__ == "__main__":
    main()
