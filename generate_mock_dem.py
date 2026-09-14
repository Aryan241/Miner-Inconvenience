import numpy as np
import rasterio
from rasterio.transform import from_origin

def create_mock_dem(filename, width=500, height=500):
    # Create a simple mock DEM: a flat road (elev 10) surrounded by slopes
    dem = np.full((height, width), 20.0, dtype=np.float32)
    
    # A road vertically down the middle
    # Center 100 pixels wide (at 1m/pixel, 100m wide road)
    dem[:, 200:300] = 10.0
    
    # Add a slope to the road (0.05 slope)
    for y in range(height):
        dem[y, 200:300] += y * 0.05
    
    # Add some noise
    dem += np.random.normal(0, 0.1, dem.shape)

    transform = from_origin(0.0, height, 1.0, 1.0) # 1m per pixel
    
    with rasterio.open(
        filename,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=dem.dtype,
        crs='+proj=latlong', # Mock CRS
        transform=transform,
    ) as dst:
        dst.write(dem, 1)

if __name__ == "__main__":
    create_mock_dem("mock_dem.tif")
    print("Mock DEM created: mock_dem.tif")
