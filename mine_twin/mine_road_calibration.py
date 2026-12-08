"""Measure road detection with one or four labeled mine-image panels."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import thin

from mine_twin.image_roads import features, predict_mask
from mine_twin.mine_road_transfer import panels
from mine_twin.road_benchmark import train


def centreline_metrics(reference, prediction, tolerance_px):
    reference_line = thin(reference)
    predicted_line = thin(prediction)
    if not predicted_line.any():
        return None, 0.0
    to_reference = distance_transform_edt(~reference_line)
    to_prediction = distance_transform_edt(~predicted_line)
    precision = (to_reference[predicted_line] <= tolerance_px).mean()
    recall = (to_prediction[reference_line] <= tolerance_px).mean()
    return float(precision), float(recall)


def evaluate(examples, output):
    rng = np.random.default_rng(17)
    samples = []
    for rgb, reference in examples:
        values = features(rgb)
        indices = rng.choice(reference.size, min(18000, reference.size), replace=False)
        samples.append((values.reshape(reference.size, -1)[indices],
                        reference.ravel()[indices]))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["held_out_panel", "training_panels", "mask_iou",
                         "centerline_precision_at_3px", "centerline_recall_at_3px"])
        for index, (rgb, reference) in enumerate(examples):
            remaining = [i for i in range(len(samples)) if i != index]
            training_sets = [[i] for i in remaining] + [remaining]
            for subset in training_sets:
                prediction = predict_mask(train([samples[i] for i in subset]), rgb)
                iou = (reference & prediction).sum() / (reference | prediction).sum()
                precision, recall = centreline_metrics(reference, prediction, tolerance_px=3)
                writer.writerow([index + 1, " ".join(str(i+1) for i in subset),
                                 round(iou, 4),
                                 round(precision, 4) if precision is not None else "",
                                 round(recall, 4)])


def main():
    source = Path("data/road-benchmark/figure5.png")
    examples = [
        (np.asarray(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR)),
         np.asarray(Image.fromarray(reference).resize((224, 224), Image.Resampling.NEAREST)))
        for rgb, reference in panels(source)
    ]
    evaluate(examples, Path("output/road-benchmark/omroadnet_calibration.csv"))


if __name__ == "__main__":
    main()
