"""Spatial utility functions for vector-raster conversion and polygon generalization via median filtering."""

from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine, from_bounds
from scipy.ndimage import median_filter


def vector_to_raster(
    input_vector: str,
    output_raster: str | None = None,
    value_column: str | None = None,
    width: int = 500,
    height: int = 500,
    nodata_value: int = 0,
) -> tuple[np.ndarray, Affine, object]:
    """Rasterize a vector layer onto a regular grid defined by pixel dimensions."""
    vec_path = Path(input_vector)
    if not vec_path.exists():
        raise FileNotFoundError(f"Input vector not found: {vec_path.as_posix()}")

    gdf = gpd.read_file(vec_path)
    if gdf.empty:
        raise ValueError(f"Vector layer is empty: {vec_path.name}")

    if value_column is None:
        non_geom_cols = [c for c in gdf.columns if c != gdf.geometry.name]
        if not non_geom_cols:
            raise ValueError("No attribute column found to rasterize.")
        value_column = non_geom_cols[0]
    elif value_column not in gdf.columns:
        raise KeyError(f"Column '{value_column}' not found in {vec_path.name}.")

    minx, miny, maxx, maxy = gdf.total_bounds
    transform = from_bounds(minx, miny, maxx, maxy, width, height)

    geoms_values = (
        (geom, int(val))
        for geom, val in zip(gdf.geometry, gdf[value_column])
        if geom is not None
    )
    raster = rasterize(
        shapes=geoms_values,
        out_shape=(height, width),
        transform=transform,
        fill=nodata_value,
        dtype=np.int32,
    )

    if output_raster:
        out_path = Path(output_raster)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=raster.dtype,
            crs=gdf.crs,
            transform=transform,
            nodata=nodata_value,
            compress="lzw",
        ) as dst:
            dst.write(raster, 1)

    return raster, transform, gdf.crs


def raster_to_vector(
    raster: np.ndarray,
    transform: Affine,
    crs: object,
    output_vector: str,
    value_field: str = "class_id",
    nodata_value: int = 0,
    dissolve: bool = False,
) -> gpd.GeoDataFrame:
    """Polygonize a discrete classification raster into a vector file."""
    out_path = Path(output_vector)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    valid_mask = raster != nodata_value
    feature_gen = (
        {"properties": {value_field: int(val)}, "geometry": geom}
        for geom, val in shapes(raster.astype(np.int32), mask=valid_mask, transform=transform)
    )

    gdf = gpd.GeoDataFrame.from_features(feature_gen, crs=crs)
    if dissolve and not gdf.empty:
        gdf = gdf.dissolve(by=value_field, as_index=False)

    gdf.to_file(out_path)
    return gdf


def smooth_vector_polygons(
    input_vector: str,
    output_vector: str,
    value_column: str | None = None,
    grid_size: tuple[int, int] = (500, 500),
    kernel_size: int = 3,
    dissolve: bool = False,
    show_plot: bool = False,
) -> gpd.GeoDataFrame:
    """Generalize noisy vector classification polygons via rasterization, median filtering, and re-vectorization."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")

    width, height = grid_size
    raster, transform, crs = vector_to_raster(
        input_vector=input_vector,
        value_column=value_column,
        width=width,
        height=height,
        nodata_value=0,
    )

    filtered_raster = median_filter(raster, size=kernel_size)
    filtered_raster = np.where(raster != 0, filtered_raster, 0).astype(np.int32)

    gdf_out = raster_to_vector(
        raster=filtered_raster,
        transform=transform,
        crs=crs,
        output_vector=output_vector,
        value_field=value_column or "class_id",
        nodata_value=0,
        dissolve=dissolve,
    )

    print(f"Smoothed vector saved to: {Path(output_vector).as_posix()}")

    if show_plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(raster, cmap="tab10", interpolation="none")
        axes[0].set_title("Rasterized Input")
        axes[1].imshow(filtered_raster, cmap="tab10", interpolation="none")
        axes[1].set_title(f"Median Filtered ({kernel_size}x{kernel_size})")
        plt.tight_layout()
        plt.show()

    return gdf_out


if __name__ == "__main__":
    INPUT_SHP = "data/input/classified_polygons.shp"
    OUTPUT_SHP = "data/output/classified_polygons_smoothed.shp"

    smooth_vector_polygons(
        input_vector=INPUT_SHP,
        output_vector=OUTPUT_SHP,
        value_column=None,
        grid_size=(500, 500),
        kernel_size=3,
        dissolve=True,
        show_plot=False,
    )