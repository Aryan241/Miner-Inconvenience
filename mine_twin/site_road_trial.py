"""Site calibration with image-level holdout on the five illustrated Mildred Lake panels."""
import csv
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw

from mine_twin.image_roads import features, predict_mask
from mine_twin.mildred_evaluation import panels
from mine_twin.road_benchmark import train


def external_samples(rng, background_only):
    """Sample labelled pixels from the separate OMRoadNet examples."""
    samples = []
    with Image.open("data/road-benchmark/figure5.png") as figure:
        for top in (24, 434, 846, 1258, 1670):
            rgb = np.asarray(figure.crop((26, top, 420, top+394)).convert("RGB").resize((224, 224)))
            label = np.asarray(figure.crop((465, top, 859, top+394)).convert("L").resize((224, 224)))
            eligible = np.flatnonzero(label.ravel() == 0) if background_only else label.size
            indices = rng.choice(eligible, 6000, replace=False)
            values = features(rgb).reshape(label.size, -1)
            samples.append((values[indices], label.ravel()[indices] > 127))
    return samples


def main(external=None):
    output = Path("output/road-benchmark/site-calibrated")
    if external:
        output = output / ("extra-background" if external == "background" else "pooled")
    output.mkdir(parents=True, exist_ok=True)
    examples = list(panels())
    samples = []
    rng = np.random.default_rng(17)
    for _, rgb, reference in examples:
        values = features(rgb).reshape(reference.size, -1)
        indices = rng.choice(reference.size, 18000, replace=False)
        samples.append((values[indices], reference.ravel()[indices]))
    extra = external_samples(rng, background_only=external == "background") if external else []
    sheet = Image.new("RGB", (672, 1150), "white")
    ImageDraw.Draw(sheet).text((6, 6), "Aerial image                        Published reference                 Held-out site prediction", fill="black")
    with (output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel","road_pixels","predicted_pixels","intersection","union","iou"])
        for index, (row, rgb, reference) in enumerate(examples):
            model = train(samples[:index] + samples[index+1:] + extra)
            mask = predict_mask(model, rgb)
            intersection = (mask & reference).sum()
            union = (mask | reference).sum()
            writer.writerow([row, reference.sum(), mask.sum(), intersection, union,
                             intersection / union if union else ""])
            for col, values in enumerate((rgb, reference, mask)):
                sheet.paste(Image.fromarray(values).convert("RGB"), (224*col, 28+224*index))
    sheet.save(output / "predictions.png")
    joblib.dump(train(samples + extra), output / "mildred_site.joblib", compress=3)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", choices=("background", "all"))
    main(parser.parse_args().external)
