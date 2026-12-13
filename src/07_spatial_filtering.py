"""Apply a spatial median filter to a classified land cover raster to remove salt-and-pepper noise."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import median_filter


def apply_median_filter(
    input_raster: str,
    output_raster: str,
    kernel_size: int = 3,
    preserve_nodata: bool = True,
    show_plot: bool = False,
) -> None:
    """Smooth isolated pixel noise using a square moving-window median filter."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}.")

    input_path = Path(input_raster)
    output_path = Path(output_raster)

    if not input_path.exists():
        raise FileNotFoundError(f"Input raster not found: {input_path.as_posix()}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        band = src.read(1)
        profile = src.profile.copy()
        nodata_val = src.nodata if src.nodata is not None else 0

    filtered = median_filter(band, size=kernel_size)

    if preserve_nodata:
        valid_mask = band != nodata_val
        filtered = np.where(valid_mask, filtered, nodata_val).astype(band.dtype)
    else:
        filtered = filtered.astype(band.dtype)

    profile.update(
        count=1,
        dtype=filtered.dtype,
        nodata=nodata_val,
        compress="lzw",
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(filtered, 1)

    print(
        f"Filtered raster ({kernel_size}x{kernel_size} median) saved to: "
        f"{output_path.as_posix()}"
    )

    if show_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        axes[0].imshow(band, cmap="tab10", interpolation="none")
        axes[0].set_title("Original Classification")
        axes[1].imshow(filtered, cmap="tab10", interpolation="none")
        axes[1].set_title(f"Median Filtered ({kernel_size}x{kernel_size})")
        for ax in axes:
            ax.set_xlabel("Column (px)")
            ax.set_ylabel("Row (px)")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    INPUT_TIF = "data/output/classified_orthomosaic.tif"
    OUTPUT_TIF = "data/output/classified_orthomosaic_filtered.tif"
    WINDOW_SIZE = 3  # Must be odd (e.g., 3, 5, 7)

    apply_median_filter(
        input_raster=INPUT_TIF,
        output_raster=OUTPUT_TIF,
        kernel_size=WINDOW_SIZE,
        preserve_nodata=True,
        show_plot=False,
    )