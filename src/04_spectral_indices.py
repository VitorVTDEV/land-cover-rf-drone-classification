"""Compute visible-spectrum (RGB) vegetation and soil indices and export summary statistics to CSV."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import rasterio


def read_rgb_bands(
    raster_path: Path,
    band_order: tuple[int, int, int] = (1, 2, 3),
    treat_zeros_as_nodata: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray]:
    """Read R, G, and B bands from a GeoTIFF and build a boolean validity mask."""
    with rasterio.open(raster_path) as src:
        if src.count < 3:
            raise ValueError(f"Expected at least 3 bands (RGB), got {src.count} in {raster_path.name}")

        r = src.read(band_order[0]).astype(np.float32)
        g = src.read(band_order[1]).astype(np.float32)
        b = src.read(band_order[2]).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata

        valid_mask = np.ones(r.shape, dtype=bool)
        if nodata is not None:
            valid_mask &= (r != nodata) & (g != nodata) & (b != nodata)
        if treat_zeros_as_nodata:
            valid_mask &= (r != 0) & (g != 0) & (b != 0)

    return r, g, b, profile, valid_mask


def compute_vari(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Visible Atmospherically Resistant Index (VARI)."""
    return (g - r) / (g + r - b + 1e-6)


def compute_vigreen(r: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Visible Green Index (VIgreen)."""
    return (g - r) / (g + r + 1e-6)


def compute_gli(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Green Leaf Index (GLI)."""
    return (2.0 * g - r - b) / (2.0 * g + r + b + 1e-6)


def compute_rgb_ndwi(g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalized Green-Blue Difference Index (water/shadow proxy in RGB)."""
    return (g - b) / (g + b + 1e-6)


def compute_si(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Visible Spectral/Soil Index (SI)."""
    return (r - g) / (r + g + b + 1e-6)


def get_pixel_area_km2(profile: dict) -> tuple[float, bool]:
    """Compute pixel area in square kilometers and verify if CRS uses metric units."""
    transform = profile["transform"]
    crs = profile.get("crs")
    is_projected = bool(crs is not None and crs.is_projected)
    area_m2 = abs(transform.a) * abs(transform.e)
    return area_m2 / 1e6, is_projected


def process_folder(
    input_dir: str,
    output_dir: str,
    treat_zeros_as_nodata: bool = True,
) -> pd.DataFrame:
    """Calculate RGB indices and area statistics for all GeoTIFF files in a directory."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tif_files = sorted(
        p for p in in_path.iterdir()
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
    )

    if not tif_files:
        print(f"No GeoTIFF files found in: {in_path.as_posix()}")
        return pd.DataFrame()

    records = []
    for idx, fpath in enumerate(tif_files, start=1):
        print(f"[{idx}/{len(tif_files)}] Processing: {fpath.name}")
        r, g, b, profile, valid_mask = read_rgb_bands(
            fpath, treat_zeros_as_nodata=treat_zeros_as_nodata
        )

        r[~valid_mask] = np.nan
        g[~valid_mask] = np.nan
        b[~valid_mask] = np.nan

        indices = {
            "VARI": compute_vari(r, g, b),
            "VIgreen": compute_vigreen(r, g),
            "GLI": compute_gli(r, g, b),
            "MNDWI": compute_rgb_ndwi(g, b),
            "SI": compute_si(r, g, b),
        }

        pix_area_km2, is_projected = get_pixel_area_km2(profile)
        if not is_projected:
            warnings.warn(f"CRS of {fpath.name} is not projected in meters; area values may be inaccurate.")

        stats = {}
        for name, arr in indices.items():
            finite_mask = np.isfinite(arr)
            n_valid = int(np.count_nonzero(finite_mask))

            if n_valid == 0:
                mean_val = std_val = pct_pos = area_km2 = np.nan
            else:
                valid_vals = arr[finite_mask]
                n_pos = int(np.count_nonzero(valid_vals > 0))
                mean_val = float(np.mean(valid_vals))
                std_val = float(np.std(valid_vals))
                pct_pos = float(n_pos / n_valid * 100.0)
                area_km2 = float(n_pos * pix_area_km2)

            stats[f"{name}_mean"] = mean_val
            stats[f"{name}_std"] = std_val
            stats[f"{name}_pct_positive"] = pct_pos
            stats[f"{name}_area_km2"] = area_km2

        record = {
            "filename": fpath.name,
            "width": profile.get("width"),
            "height": profile.get("height"),
            "crs": str(profile.get("crs")),
        }
        record.update(stats)
        records.append(record)

    df = pd.DataFrame.from_records(records)
    csv_out = out_path / "summary_indices.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8")
    print(f"Summary saved to: {csv_out.as_posix()}")
    return df


if __name__ == "__main__":
    INPUT_DIR = "data/input"
    OUTPUT_DIR = "data/output/indices"

    summary_df = process_folder(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        treat_zeros_as_nodata=True,
    )
    if not summary_df.empty:
        print(summary_df.head())