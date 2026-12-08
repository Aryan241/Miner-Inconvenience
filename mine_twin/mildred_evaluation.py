"""Evaluate frozen RGB predictions on the published Mildred Lake Figure 5."""
import csv
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw

from mine_twin.image_roads import predict_mask


def panels(image_side=224):
    figure = Image.open("data/road-benchmark/mildred-000.png").convert("RGB")
    if figure.size != (2952, 2456):
        raise ValueError("Expected the original embedded Figure 5")
    # Coordinates in the 670-pixel-wide preview. Both crops use the same
    # interior margin. Green TP + yellow FN reconstruct positive reference.
    scale = figure.width / 670
    for row, top in enumerate((16,125,234,343,453), 1):
        def crop(left):
            box = tuple(round(v*scale) for v in (left+1,top+1,left+99,top+99))
            return figure.crop(box)
        rgb = np.asarray(crop(15).resize((image_side, image_side), Image.Resampling.BILINEAR if image_side != 224 else Image.Resampling.BICUBIC))
        overlay = np.asarray(crop(565).resize((224, 224)), dtype=np.int16)
        reference = (overlay[:,:,1]-overlay[:,:,2]>45) & (overlay[:,:,1]>=overlay[:,:,0]-15)
        yield row, rgb, reference


def main(weights=None, output=None):
    root = Path("output/road-benchmark")
    if weights:
        import torch
        from mine_twin.unet_roads import load_model, predict_tiled
        torch.set_num_threads(4)
        model = load_model(weights).eval()
        predictor = predict_tiled
    else:
        model = joblib.load(root / "image_roads.joblib")
        predictor = predict_mask
    suffix = "_centralia_unet" if weights else ""
    if output:
        root = output
        root.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (672, 1150), "white")
    ImageDraw.Draw(sheet).text((5, 6), "RGB input                         Recovered reference                  Frozen prediction", fill="black")
    with (root / f"mildred{suffix}_scores.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel","reference_pixels","predicted_pixels","intersection","union","iou"])
        for row, rgb, reference in panels():
            prediction = predictor(model, rgb)
            intersection = np.sum(reference & prediction)
            union = np.sum(reference | prediction)
            writer.writerow([row, reference.sum(),prediction.sum(),intersection,union,
                             intersection/union if union else ""])
            for col, values in enumerate((rgb,reference,prediction)):
                sheet.paste(Image.fromarray(values).convert("RGB"),(224*col,28+224*(row-1)))
    sheet.save(root / f"mildred{suffix}_predictions.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Fine-tuned aerial U-Net weights")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.weights, args.output)
