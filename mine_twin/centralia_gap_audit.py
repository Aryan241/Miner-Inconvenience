"""Audit model scores along gaps in the Centralia candidate export."""
import csv,json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_geom
from shapely.geometry import shape
from scipy.ndimage import maximum_filter
import torch
from mine_twin.image_roads import predict_survey_crop

def main():
    torch.set_num_threads(4)
    root=Path('output/centralia')
    with rasterio.open('data/centralia/combined_dem.tif') as dem:
        scores=sum(predict_survey_crop(root/model,'data/centralia/photo.tif',dem,road_score=True)
                   for model in ('site-calibrated/centralia_unet.pth','dark_road_adapted.pth'))/2
        scores=np.nan_to_num(scores,nan=-1)
        # Search a square of approximately 5 m either side of each trace point.
        radius=round(5/abs(dem.transform.a))
        nearby=maximum_filter(scores,size=2*radius+1)
        with (root/'reference_gap_score_audit.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['reference','gap_m','median_score_on_trace','fraction_on_trace_ge_0_5',
                             'fraction_nearby_ge_0_5'])
            for f in json.loads((root/'reference_gaps.geojson').read_text())['features']:
                gap=shape(transform_geom('EPSG:4326',dem.crs,f['geometry']))
                points=[(~dem.transform)*gap.interpolate(t).coords[0]
                        for t in np.linspace(0,gap.length,max(2,int(np.ceil(gap.length))))]
                c,r=np.floor(points).astype(int).T
                values=scores[r,c]
                writer.writerow([f['properties']['reference'],round(gap.length,2),
                                 round(float(np.median(values)),3),round(float(np.mean(values>=.5)),3),
                                 round(float(np.mean(nearby[r,c]>=.5)),3)])


if __name__ == "__main__":
    main()
