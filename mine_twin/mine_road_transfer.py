"""Test the frozen Centralia road models on published mine imagery and labels."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.special import expit
from skimage.morphology import skeletonize


def panels(path):
    with Image.open(path) as figure:
        if figure.size != (3088, 2266):
            raise ValueError("Expected the original OMRoadNet Figure 5 PNG")
        for top in (24, 434, 846, 1258, 1670):
            rgb = np.asarray(figure.crop((26, top, 420, top + 394)).convert("RGB"))
            label = np.asarray(figure.crop((465, top, 859, top + 394)).convert("L")) > 127
            yield rgb, label


def main():
    import torch

    from mine_twin.unet_roads import load_model, predict_tiled_logits

    torch.set_num_threads(4)
    source = Path("output/centralia")
    root = Path("output/road-benchmark")
    original = load_model(source / "site-calibrated/centralia_unet.pth").eval()
    adapted = load_model(source / "dark_road_adapted.pth").eval()
    side = 394
    sheet = Image.new("RGB", (side * 4, side * 5 + 24), "white")
    draw = ImageDraw.Draw(sheet)
    for index, label in enumerate(("Published image", "Published road label",
                                   "Centralia baseline", "Centralia two-model mean")):
        draw.text((index * side + 5, 5), label, fill="black")
    with (root / "omroadnet_transfer.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "inference_side_px", "model", "label_px", "predicted_px", "intersection_px",
                         "mask_iou", "reference_centerline_on_mask_pct"])
        for index, (rgb, label) in enumerate(panels(Path("data/road-benchmark/figure5.png"))):
            photo = Image.fromarray(rgb)
            centerline = skeletonize(label)
            native_predictions = []
            for inference_side in (side, 224, 128):
                image = np.asarray(photo.resize((inference_side, inference_side),
                                                Image.Resampling.BILINEAR))
                score = expit(predict_tiled_logits(original, image))
                ensemble = (score + expit(predict_tiled_logits(adapted, image))) / 2
                for model, probability in (("baseline", score), ("ensemble", ensemble)):
                    restored = Image.fromarray(probability).resize(label.shape[::-1],
                                                                   Image.Resampling.BILINEAR)
                    prediction = np.asarray(restored) >= 0.5
                    if inference_side == side:
                        native_predictions.append(prediction)
                    intersection = np.count_nonzero(label & prediction)
                    union = np.count_nonzero(label | prediction)
                    centerline_covered = np.count_nonzero(centerline & prediction)
                    writer.writerow([index + 1, inference_side, model, np.count_nonzero(label),
                                     np.count_nonzero(prediction), intersection,
                                     round(intersection / union, 4) if union else "",
                                     round(100 * centerline_covered / centerline.sum(), 2)
                                     if centerline.any() else ""])
            for column, pixels in enumerate((rgb, label, *native_predictions)):
                sheet.paste(Image.fromarray(pixels).convert("RGB"),
                            (column * side, 24 + index * side))
    sheet.save(root / "omroadnet_transfer.png")


if __name__ == "__main__":
    main()
