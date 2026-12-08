"""Experimental aerial road extraction at the benchmark image scale."""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.morphology import remove_small_objects


def features(rgb):
    rgb = np.asarray(rgb, dtype=np.float32) / 255
    gray = rgb.mean(axis=2)
    channels = [gray, rgb.max(axis=2)-rgb.min(axis=2), rgb[:,:,0]-rgb[:,:,2]]
    # Relative brightness is more comparable across mines with different rock colours.
    mean = gaussian_filter(gray, 12)
    deviation = np.sqrt(np.maximum(0, gaussian_filter(gray**2, 12) - mean**2))
    contrast = (gray - mean) / np.maximum(deviation, .025)
    for sigma in (1, 2, 4, 8):
        local = gaussian_filter(contrast, sigma)
        xx = gaussian_filter(contrast, sigma, order=(0, 2))
        yy = gaussian_filter(contrast, sigma, order=(2, 0))
        xy = gaussian_filter(contrast, sigma, order=(1, 1))
        spread = np.hypot(xx - yy, 2 * xy)
        channels.extend([local, sigma**2 * (xx + yy - spread),
                         sigma**2 * (xx + yy + spread)])
    for sigma in (1, 2, 4, 8, 16):
        local = gaussian_filter(gray, sigma)
        channels.extend([gray-local, local-gaussian_filter(gray, sigma*3)])
        xx = gaussian_filter(gray, sigma, order=(0,2))*sigma**2
        yy = gaussian_filter(gray, sigma, order=(2,0))*sigma**2
        xy = gaussian_filter(gray, sigma, order=(1,1))*sigma**2
        spread = np.hypot(xx-yy, 2*xy)
        channels.extend([(xx+yy-spread)/2, (xx+yy+spread)/2,
                         np.sqrt(np.maximum(0, gaussian_filter(gray**2,sigma)-local**2))])
    return np.stack(channels, axis=-1)


def predict_mask(model, rgb):
    values = features(rgb)
    probability = model.predict_proba(values.reshape(-1,values.shape[-1]))[:,1]
    mask = gaussian_filter(probability.reshape(rgb.shape[:2]), 1) >= .5
    return remove_small_objects(mask, min_size=25)


def read_survey_rgb(ortho_path, dem_source):
    """Align an RGB orthophoto and its coverage mask to a cropped DEM grid."""
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling

    if dem_source.width * dem_source.height > 2_000_000:
        raise ValueError("Crop the DEM to at most 2 million cells for the experimental RGB detector")
    with rasterio.open(ortho_path) as source:
        if source.count < 3 or source.dtypes[:3] != ("uint8",)*3:
            raise ValueError("Expected a georeferenced 8-bit RGB orthophoto")
        with WarpedVRT(source, crs=dem_source.crs, transform=dem_source.transform,
                       width=dem_source.width, height=dem_source.height,
                       resampling=Resampling.bilinear, add_alpha=source.count==3) as aligned:
            rgb = aligned.read([1,2,3]).transpose(1,2,0)
            valid = aligned.dataset_mask() > 0
    return rgb, valid


def dark_road_mask(ortho_path, dem_source, model_mask):
    """Find locally dark strips within six metres of model-supported pixels."""
    from scipy.ndimage import distance_transform_edt

    rgb, valid = read_survey_rgb(ortho_path, dem_source)
    if not model_mask.any():
        return np.zeros_like(model_mask)
    grid = dem_source.transform
    spacing = (np.hypot(grid.b, grid.e), np.hypot(grid.a, grid.d))
    gray = rgb.astype(np.float32).mean(axis=2) / 255
    darkness = gaussian_filter(gaussian_filter(gray, 14) - gray, 2)
    near = distance_transform_edt(~model_mask, sampling=spacing) <= 6
    return valid & near & (darkness >= 0.04)


def contrast_review_mask(path, dem_source):
    """Rasterize reviewer-selected WGS84 search polygons on the DEM grid."""
    import json
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    from shapely.geometry import shape

    with open(path, encoding="utf-8") as stream:
        collection = json.load(stream)
    if collection.get("type") != "FeatureCollection" or "crs" in collection:
        raise ValueError("Expected a WGS84 GeoJSON FeatureCollection for the review area")
    polygons = []
    for feature in collection.get("features", []):
        geometry = shape(feature["geometry"])
        if (geometry.geom_type not in {"Polygon", "MultiPolygon"} or geometry.is_empty
                or not geometry.is_valid):
            raise ValueError("The review area must contain valid, nonempty polygons")
        west, south, east, north = geometry.bounds
        if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
            raise ValueError("Review area coordinates must be longitude and latitude")
        polygons.append(transform_geom("EPSG:4326", dem_source.crs, feature["geometry"]))
    if not polygons:
        raise ValueError("Supply at least one review polygon")
    result = rasterize(polygons, out_shape=dem_source.shape,
                       transform=dem_source.transform, dtype="uint8").astype(bool)
    if not result.any():
        raise ValueError("The review polygons contain no DEM pixel centres")
    return result


def predict_survey_crop(model_path, ortho_path, dem_source, *, road_score=False):
    """Predict RGB candidates on a cropped DEM grid, respecting imagery coverage."""
    import joblib

    rgb, valid = read_survey_rgb(ortho_path, dem_source)
    if str(model_path).endswith(".pth"):
        from scipy.special import expit
        from mine_twin.unet_roads import load_model, predict_tiled_logits

        logits = predict_tiled_logits(load_model(model_path).eval(), rgb)
        return np.where(valid, expit(logits), np.nan) if road_score else (logits >= 0) & valid
    if road_score:
        raise ValueError("Road scores currently require a U-Net checkpoint (.pth)")
    return predict_mask(joblib.load(model_path), rgb) & valid
