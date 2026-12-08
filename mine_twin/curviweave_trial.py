"""Evaluate the released DeepGlobe CurviWeave checkpoint on Mildred Lake."""
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
import yaml

from mine_twin.mildred_evaluation import panels


def main(side=256, centralia=False):
    directory = Path("data/road-models/curviweave")
    source = directory / "CurviWeave-main"
    sys.path.insert(0, str(source / "src"))
    from roadx.infer import pad_to, sliding_predict
    from roadx.models.factory import build_model

    torch.set_num_threads(4)
    config = yaml.safe_load((source / "configs/curviweave_deepglobe.yaml").read_text())
    config["pretrained"] = None
    model = build_model(config).eval()
    checkpoint = torch.load(directory / "deepglobe.pt", weights_only=True, map_location="cpu")
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    model.load_state_dict({key.removeprefix("module."): val for key, val in state.items()})
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")
    if centralia:
        import rasterio
        from rasterio.windows import Window

        from mine_twin.centralia_transfer_trial import LEFT, RIGHT, ROWS

        # Native 10 cm pixels on a 120 m section around the curve.
        col_offset, row_offset = 550, 1250
        with rasterio.open("data/centralia/photo.tif") as photo:
            window = Window(4400 + col_offset, 2300 + row_offset, 1200, 1200)
            rgb = photo.read([1, 2, 3], window=window).transpose(1, 2, 0)
        values = (rgb.astype(np.float32) / 255 - mean) / std
        tensor, (height, width) = pad_to(torch.from_numpy(values.transpose(2, 0, 1))[None], 256)
        # Standard window and stride. Disable rotation/flip averaging for this CPU trial.
        probability = sliding_predict(model, tensor, window=512, stride=256, tta=False)
        prediction = probability[0, 0, :height, :width].numpy() >= .5
        columns = (np.arange(width) + col_offset + .5) / 5
        rows = (np.arange(height)[:, None] + row_offset + .5) / 5
        reference = (columns >= np.interp(rows, ROWS, LEFT)) & (columns < np.interp(rows, ROWS, RIGHT))
        overlap = int((prediction & reference).sum())
        union = int((prediction | reference).sum())
        output = Path("output/centralia/site-calibrated")
        with (output / "curviweave_native.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["reference_pixels", "predicted_pixels", "intersection", "union"])
            writer.writerow([reference.sum(), prediction.sum(), overlap, union])
        rgb[reference & ~prediction] = (255, 211, 65)
        rgb[prediction & ~reference] = (235, 91, 55)
        rgb[prediction & reference] = (35, 181, 107)
        Image.fromarray(rgb).save(output / "curviweave_native.png")
        print(f"IoU={overlap / union:.3f}, recall={overlap / reference.sum():.3f}")
        return
    output = Path("output/road-benchmark")
    suffix = "" if side == 256 else f"_{side}px"
    sheet = Image.new("RGB", (672, 1150), "white")
    ImageDraw.Draw(sheet).text((5, 6), "Aerial image                        Published reference                 CurviWeave prediction", fill="black")
    with (output / f"mildred_curviweave{suffix}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "reference_pixels", "predicted_pixels", "intersection", "union"])
        for row, rgb, target in panels(side if side != 256 else 224):
            image = Image.fromarray(rgb).resize((side, side), Image.Resampling.BILINEAR)
            values = (np.asarray(image, dtype="float32") / 255 - mean) / std
            tensor = torch.from_numpy(values.transpose(2, 0, 1))[None]
            probability = sliding_predict(model, tensor, window=side, stride=side//2, tta=True)
            probability = torch.nn.functional.interpolate(probability, size=target.shape,
                                                          mode="bilinear", align_corners=False)
            prediction = probability[0, 0].numpy() >= .5
            writer.writerow([row, target.sum(), prediction.sum(),
                             (prediction & target).sum(), (prediction | target).sum()])
            for col, values in enumerate((rgb, target, prediction)):
                sheet.paste(Image.fromarray(values).convert("RGB").resize((224, 224)), (224*col, 28+224*(row-1)))
    sheet.save(output / f"mildred_curviweave{suffix}.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, choices=(256, 512), default=256)
    parser.add_argument("--centralia", action="store_true")
    args = parser.parse_args()
    main(args.side, args.centralia)
