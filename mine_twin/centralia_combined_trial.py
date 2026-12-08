import csv
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_geom
from rasterio.windows import Window
from shapely.geometry import LineString, box, mapping
from shapely.ops import unary_union
import torch
from PIL import Image, ImageDraw
from mine_twin import centralia_south_validation as south
from mine_twin import centralia_transfer_trial as curve
from mine_twin.pipeline_phase2 import extract_candidate_centerlines, extract_centerline
from mine_twin.image_roads import predict_survey_crop

torch.set_num_threads(4)
root=Path('output/centralia')
with rasterio.open('data/centralia/photo.tif') as photo:
    window=Window(0,2300,7800,7700)
    # Read the combined scene at 60 cm to stay under the Phase 2 crop limit.
    # Use MemoryFile for the common output grid.
    width,height=1300,1284
    rgb=photo.read([1,2,3],window=window,out_shape=(3,height,width)).transpose(1,2,0)
    from affine import Affine
    grid=photo.window_transform(window)*Affine.scale(window.width/width,window.height/height)
    with rasterio.io.MemoryFile() as memory:
        with memory.open(driver='GTiff',height=height,width=width,count=1,dtype='float32',crs=photo.crs,transform=grid) as target:
            scores=predict_survey_crop(root/'site-calibrated/centralia_unet.pth',photo.name,target,road_score=True)
    references={}
    for name, labels, refwin, ratio, limits in [
        ('southern',south,Window(0,8650,1800,1350),2.5,(50,535)),
        ('curved',curve,Window(4400,2300,3400,3300),5,(25,580))]:
        transform=photo.window_transform(refwin)
        a=transform*(0,ratio*limits[1]); b=transform*(refwin.width,ratio*limits[0])
        line=LineString([transform*(x*ratio,y*ratio) for x,y in zip((np.asarray(labels.LEFT)+labels.RIGHT)/2,labels.ROWS)])
        references[name]=line.intersection(box(*a,*b))
    mask=scores>=.5
    main=extract_centerline(mask,grid)
    routes=list(extract_candidate_centerlines(mask,grid,25))
    with (root/'combined_scene.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['method','corridor','reference_length_m','within_5m_m','candidate_length_m'])
        for name,lines in [('single',[main] if main is not None else []),('all_components',routes)]:
            network=unary_union(lines)
            for key,ref in references.items():
                writer.writerow([name,key,ref.length,ref.intersection(network.buffer(5)).length,network.length])
    ranks = []
    for route in routes:
        stations = np.linspace(0, route.length, max(2, int(route.length/2)+1))
        pixels = np.floor([(~grid)*route.interpolate(t).coords[0] for t in stations]).astype(int)
        values = scores[pixels[:,1], pixels[:,0]]
        ranks.append((route, float(np.nanmedian(values))))
    with (root / 'combined_route_ranking.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['ranking','rank','length_m','median_model_score','southern_gain_m','curved_gain_m'])
        for label, order in (
            ('score', sorted(ranks, key=lambda item: item[1], reverse=True)),
            ('length', sorted(ranks, key=lambda item: item[0].length, reverse=True)),
        ):
            covered = dict.fromkeys(references, 0.0)
            for rank, (route, score) in enumerate(order, 1):
                if rank == 1:
                    offered = route.buffer(5)
                else:
                    offered = offered.union(route.buffer(5))
                new = {name: ref.intersection(offered).length for name, ref in references.items()}
                writer.writerow([label, rank, route.length, score,
                                 *(new[name]-covered[name] for name in references)])
                covered = new
    length_order = sorted(ranks, key=lambda item: item[0].length, reverse=True)
    length_ranks = {line.wkb: rank for rank, (line, _) in enumerate(length_order, 1)}
    features = []
    for rank, (line, score) in enumerate(sorted(ranks, key=lambda item: item[1], reverse=True), 1):
        features.append({
            "type": "Feature",
            "geometry": transform_geom(photo.crs, "EPSG:4326", mapping(line)),
            "properties": {"score_rank": rank, "length_rank": length_ranks[line.wkb],
                           "length_m": round(line.length, 2), "median_model_score": score,
                           "status": "candidate_for_review"},
        })
    (root / "combined_candidates.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2, allow_nan=False) + "\n"
    )
    sheet=Image.fromarray(rgb); draw=ImageDraw.Draw(sheet)
    def plot(line,color):
        for segment in getattr(line,'geoms',[line]):
            draw.line([(~grid)*p for p in segment.coords],fill=color,width=3)
    for line in routes: plot(line,'#57e89a')
    if main is not None: plot(main,'#00d8ff')
    for ref in references.values(): plot(ref,'#ffd646')
    draw.rectangle((0,0,width,30),fill='#132b38')
    draw.text((8,8),'Yellow: reference | Cyan: main route | Green: other candidates | Centralia Mine 2023, OpenTopography, CC BY 4.0',fill='white')
    sheet.save(root/'combined_scene.png')
