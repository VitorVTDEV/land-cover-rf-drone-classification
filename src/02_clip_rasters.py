"""Detect background NoData values along raster borders, apply an internal GDAL transparency mask, and preserve colormaps."""

from pathlib import Path
import numpy as np
import rasterio


def apply_nodata_transparency_mask(
    input_raster: str,
    output_raster: str,
    forced_background_value: int | None = None,
) -> None:
    """Detect border background value, set NoData metadata, and write an internal transparency mask."""
    input_path = Path(input_raster)
    output_path = Path(output_raster)

    if not input_path.exists():
        raise FileNotFoundError(f"Input raster not found: {input_path.as_posix()}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        img = src.read()
        meta = src.meta.copy()

        try:
            colormap = src.colormap(1)
        except Exception:
            colormap = None

        first_band = img[0]

        if forced_background_value is not None:
            bg_value = int(forced_background_value)
        else:
            edges = np.concatenate([
                first_band[0, :],
                first_band[-1, :],
                first_band[:, 0],
                first_band[:, -1],
            ])
            vals, counts = np.unique(edges, return_counts=True)
            bg_value = int(vals[np.argmax(counts)])

        if img.shape[0] == 1:
            valid_mask = first_band != bg_value
        else:
            valid_mask = np.any(img != bg_value, axis=0)

        mask_uint8 = valid_mask.astype(np.uint8) * 255
        meta.update(driver="GTiff", nodata=bg_value)

    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(img)
        dst.write_mask(mask_uint8)
        if colormap is not None:
            dst.write_colormap(1, colormap)

    print(f"Masked raster saved to: {output_path.as_posix()} (NoData={bg_value})")


if __name__ == "__main__":
    INPUT_TIF = "data/input/classified_orthomosaic.tif"
    OUTPUT_TIF = "data/output/classified_orthomosaic_masked.tif"
    FORCED_BG = None  # Set integer (e.g., 0 or 255) or keep None for automatic edge detection

    apply_nodata_transparency_mask(
        input_raster=INPUT_TIF,
        output_raster=OUTPUT_TIF,
        forced_background_value=FORCED_BG,
    )