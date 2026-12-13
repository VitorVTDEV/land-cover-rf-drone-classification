"""Generate a dissolved vector footprint mask from a raster by excluding background nodata pixels."""

from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from shapely.geometry import shape


def create_valid_footprint_mask(
    input_raster: str,
    output_shapefile: str,
    nodata_value: int | float = 255,
) -> None:
    """Extract contiguous valid data regions from a raster and save as a single dissolved polygon."""
    input_path = Path(input_raster)
    output_path = Path(output_shapefile)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        band = src.read(1)
        valid_mask = band != nodata_value
        transform = src.transform
        crs = src.crs

    shapes = features.shapes(
        valid_mask.astype(np.uint8),
        mask=valid_mask,
        transform=transform,
    )
    geometries = [shape(geom) for geom, _ in shapes]

    gdf = gpd.GeoDataFrame(geometry=geometries, crs=crs)
    dissolved_gdf = gdf.dissolve()
    dissolved_gdf.to_file(output_path)

    print(f"Mask saved successfully to: {output_path.as_posix()}")


if __name__ == "__main__":
    INPUT_TIF = "data/input/orthomosaic.tif"
    OUTPUT_SHP = "data/output/masks/footprint_mask.shp"
    BACKGROUND_VALUE = 255

    create_valid_footprint_mask(
        input_raster=INPUT_TIF,
        output_shapefile=OUTPUT_SHP,
        nodata_value=BACKGROUND_VALUE,
    )