"""Evaluate one mine image at a time, training only on the other published panels."""
import csv
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
from sklearn.ensemble import ExtraTreesClassifier

from mine_twin.image_roads import features, predict_mask


def train(samples):
    model = ExtraTreesClassifier(n_estimators=48, min_samples_leaf=4, class_weight="balanced", random_state=17, n_jobs=2)
    x, y = zip(*samples)
    return model.fit(np.concatenate(x), np.concatenate(y))


def main(zoom=False):
    figure = Image.open("data/road-benchmark/figure5.png").convert("RGB")
    if figure.size != (3088,2266):
        raise ValueError("Expected the original publisher PNG")
    output = Path("output/road-benchmark")
    if zoom:
        output = output / "zoom-experiment"
    output.mkdir(parents=True, exist_ok=True)
    samples, images, labels = [], [], []
    rng = np.random.default_rng(17)
    for top in (24,434,846,1258,1670):
        rgb = np.array(figure.crop((26,top,420,top+394)).resize((224,224)))
        label = np.array(figure.crop((465,top,859,top+394)).convert("L").resize((224,224))) > 127
        # Group every magnification with its original panel during cross-validation.
        sample_x, sample_y = [], []
        photo = figure.crop((26, top, 420, top+394))
        mask = figure.crop((465, top, 859, top+394)).convert("L")
        scales = ((394, 1), (160, 4), (64, 8), (32, 10)) if zoom else ((394, 1),)
        for side, count in scales:
            for _ in range(count):
                left, upper = rng.integers(0, 395-side, size=2) if side < 394 else (0, 0)
                box = (left, upper, left+side, upper+side)
                crop = np.asarray(photo.crop(box).resize((224, 224)))
                target = np.asarray(mask.crop(box).resize((224, 224))) > 127
                values = features(crop).reshape(target.size, -1)
                indices = rng.choice(target.size, 1500 if zoom else 18000, replace=False)
                sample_x.append(values[indices])
                sample_y.append(target.ravel()[indices])
        samples.append((np.concatenate(sample_x), np.concatenate(sample_y)))
        images.append(rgb)
        labels.append(label)
    sheet = Image.new("RGB",(672,1148),"white")
    ImageDraw.Draw(sheet).text((4,5),"Published image                         Published road label                     Held-out prediction",fill="black")
    with (output/"scores.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["held_out_panel","road_iou","precision","recall"])
        for i,(rgb,label) in enumerate(zip(images,labels)):
            model=train(samples[:i]+samples[i+1:])
            pred=predict_mask(model,rgb)
            tp=np.count_nonzero(label & pred)
            writer.writerow([i+1,tp/(label|pred).sum(),tp/max(1,pred.sum()),tp/label.sum()])
            for col,img in enumerate((rgb,label,pred)):
                sheet.paste(Image.fromarray(img).convert("RGB"),(224*col,28+224*i))
    sheet.save(output/"held_out.png")
    joblib.dump(train(samples),output/"image_roads.joblib",compress=3)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoom", action="store_true")
    main(parser.parse_args().zoom)
