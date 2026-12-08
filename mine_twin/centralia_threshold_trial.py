"""Compare fixed confidence thresholds on the Centralia development corridor."""
import csv
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.special import expit
import torch

from mine_twin.centralia_transfer_trial import LEFT, RIGHT, ROWS
from mine_twin.unet_roads import load_model, predict_tiled_logits


def main():
    torch.set_num_threads(4)
    output = Path("output/centralia/site-calibrated")
    with rasterio.open("data/centralia/photo.tif") as source:
        rgb = source.read([1, 2, 3], window=Window(4400, 2300, 3400, 3300),
                          out_shape=(3, 1320, 1360)).transpose(1, 2, 0)
    x = (np.arange(rgb.shape[1]) + .5) / 2
    y = (np.arange(rgb.shape[0])[:, None] + .5) / 2
    valid = (y >= 25) & (y < 580)
    truth = (x >= np.interp(y, ROWS, LEFT)) & (x < np.interp(y, ROWS, RIGHT))
    checkpoints = {"Centralia": output / "centralia_unet.pth",
                   "Mixed": output / "cross-site-unet/centralia_unet.pth"}
    probabilities = {
        name: expit(predict_tiled_logits(load_model(path).eval(), rgb))[np.broadcast_to(valid, truth.shape)]
        for name, path in checkpoints.items()
    }
    probabilities["Equal ensemble"] = np.mean(list(probabilities.values()), axis=0)
    truth = truth[np.broadcast_to(valid, truth.shape)]
    with (output / "threshold_tradeoff.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "threshold", "precision", "recall", "iou"])
        for name, probability in probabilities.items():
            for threshold in (.2, .3, .4, .5, .6, .7, .8):
                mask = probability >= threshold
                hits = np.count_nonzero(mask & truth)
                writer.writerow([name, threshold, hits / max(1, mask.sum()), hits / truth.sum(),
                                 hits / (mask | truth).sum()])


if __name__ == "__main__":
    main()
