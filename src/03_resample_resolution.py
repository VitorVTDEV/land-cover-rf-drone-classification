"""Resample a projected orthomosaic raster to a target Ground Sample Distance (GSD) in centimeters."""

from pathlib import Path
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine


def resample_raster_gsd(
    input_raster: str,
    output_raster: str,
    target_resolution_cm: float = 10.0,
    resampling_method: Resampling = Resampling.bilinear,
) -> None:
    """Resample raster spatial resolution to target_resolution_cm (requires metric CRS, e.g., UTM)."""
    input_path = Path(input_raster)
    output_path = Path(output_raster)

    if not input_path.exists():
        raise FileNotFoundError(f"Input raster not found: {input_path.as_posix()}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        if src.crs is None or not src.crs.is_projected:
            raise ValueError("Input raster must use a projected CRS with metric units (e.g., UTM).")

        original_res_cm = abs(src.transform.a) * 100.0
        scale_factor = original_res_cm / target_resolution_cm

        new_width = max(1, int(round(src.width * scale_factor)))
        new_height = max(1, int(round(src.height * scale_factor)))

        resampled_data = src.read(
            out_shape=(src.count, new_height, new_width),
            resampling=resampling_method,
        )

        new_transform = Affine(
            src.transform.a / scale_factor,
            src.transform.b,
            src.transform.c,
            src.transform.d,
            src.transform.e / scale_factor,
            src.transform.f,
        )

        profile = src.profile.copy()
        profile.update(
            height=new_height,
            width=new_width,
            transform=new_transform,
            compress="lzw",
        )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(resampled_data)

    print(
        f"Raster resampled from {original_res_cm:.2f} cm to {target_resolution_cm:.2f} cm/pixel: "
        f"{output_path.as_posix()}"
    )


if __name__ == "__main__":
    INPUT_TIF = "data/input/orthomosaic.tif"
    OUTPUT_TIF = "data/output/orthomosaic_10cm.tif"
    TARGET_GSD_CM = 10.0

    resample_raster_gsd(
        input_raster=INPUT_TIF,
        output_raster=OUTPUT_TIF,
        target_resolution_cm=TARGET_GSD_CM,
        resampling_method=Resampling.bilinear,  # Use Resampling.nearest for classified maps
    )