"""Fine-tune aerial U-Net on straight-corridor crops and test on the separate bend."""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image
from scipy.ndimage import rotate
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from mine_twin.centralia_edge_trial import corridor_images
from mine_twin.centralia_transfer_trial import LEFT, RIGHT, ROWS


from mine_twin.unet_roads import load_model, predict_tiled, tensor


def fit(model, multiscale=False, external=()):
    rgb, labels, _ = corridor_images()
    rng = np.random.default_rng(17)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00015)
    for update in range(128 if external else 96):
        step = update - update // 4 if external else update
        if external and update % 4 == 3:
            _, image, label = external[(update // 4) % len(external)]
            top, left = rng.integers(0, 33, size=2)
            photo = image[top:top+192, left:left+192]
            mask = label[top:top+192, left:left+192]
        else:
            source_x = [0, 820][step % 2]
            side = (128, 192, 256, 288)[(step // 2) % 4] if multiscale else 192
            left = source_x + rng.integers(0, 301 - side)
            upper = rng.integers(160 if step % 4 else 20, 260 if step % 4 else 80)
            photo = rgb[upper:upper+side, left:left+side]
            mask = labels[upper:upper+side, left:left+side]
            if side != 192:
                photo = np.asarray(Image.fromarray(photo).resize((192, 192), Image.Resampling.BILINEAR))
                mask = np.asarray(Image.fromarray(mask).resize((192, 192), Image.Resampling.NEAREST))
        angle = rng.uniform(0, 360)
        photo = rotate(photo, angle, reshape=False, order=1, mode="reflect")
        mask = rotate(mask, angle, reshape=False, order=0, mode="reflect")
        logits = model(tensor(photo)[None])[0, 0]
        truth = torch.from_numpy(mask).float()
        weight = torch.where(truth > 0, 4.0, 1.0)
        loss = binary_cross_entropy_with_logits(logits, truth, weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def main(multiscale=False, cross_site=False):
    torch.manual_seed(17)
    torch.set_num_threads(4)
    model = load_model()
    if cross_site:
        from mine_twin.mildred_evaluation import panels

        fit(model, external=tuple(panels()))
    else:
        fit(model, multiscale)
    model.eval()
    with rasterio.open("data/centralia/photo.tif") as source:
        rgb = source.read([1, 2, 3], window=Window(4400, 2300, 3400, 3300),
                          out_shape=(3, 1320, 1360)).transpose(1, 2, 0)
    prediction = predict_tiled(model, rgb)
    xx = np.arange(rgb.shape[1]) / 2
    yy = np.arange(rgb.shape[0])[:, None] / 2
    valid = (yy >= 25) & (yy < 580)
    reference = (xx >= np.interp(yy, ROWS, LEFT)) & (xx < np.interp(yy, ROWS, RIGHT))
    tp = (prediction & reference & valid).sum()
    union = ((prediction | reference) & valid).sum()
    scores = f"IoU={tp/union:.3f}, precision={tp/max(1,(prediction & valid).sum()):.3f}, recall={tp/(reference & valid).sum():.3f}"
    output = Path("output/centralia/site-calibrated")
    if multiscale:
        output = output / "multiscale-unet"
    if cross_site:
        output = output / "cross-site-unet"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "centralia_unet.pth")
    (output / "unet_transfer_scores.txt").write_text(scores + "\n")
    mask = rgb.copy()
    mask[prediction & ~reference & valid] = (235, 91, 55)
    mask[reference & ~prediction & valid] = (255, 211, 65)
    mask[prediction & reference & valid] = (35, 181, 107)
    Image.fromarray(mask).save(output / "unet_transfer.png")
    print(scores)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--multiscale", action="store_true")
    mode.add_argument("--cross-site", action="store_true")
    args = parser.parse_args()
    main(args.multiscale, args.cross_site)
