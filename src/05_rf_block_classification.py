"""Train a Random Forest classifier from vector training samples and perform memory-safe block inference on orthomosaics."""

from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import train_test_split


def train_and_classify_orthomosaic(
    input_raster: str,
    training_shapefile: str,
    output_raster: str,
    class_column: str = "id",
    use_rgb_only: bool = True,
    sample_fraction: float = 0.7,
    test_size: float = 0.2,
    block_size: int = 50_000,
    random_state: int = 42,
    show_plot: bool = False,
) -> None:
    """Rasterize training polygons, fit a Random Forest model, evaluate metrics, and classify the full raster in blocks."""
    raster_path = Path(input_raster)
    shp_path = Path(training_shapefile)
    out_path = Path(output_raster)

    if not raster_path.exists():
        raise FileNotFoundError(f"Input raster not found: {raster_path.as_posix()}")
    if not shp_path.exists():
        raise FileNotFoundError(f"Training shapefile not found: {shp_path.as_posix()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(raster_path) as src:
        img_height, img_width = src.height, src.width
        transform = src.transform
        crs = src.crs
        meta = src.meta.copy()
        nodata_val = src.nodata if src.nodata is not None else 0

        band_indexes = [1, 2, 3] if (use_rgb_only and src.count >= 3) else list(range(1, src.count + 1))
        img = src.read(band_indexes, out_dtype=np.uint16)

    gdf = gpd.read_file(shp_path)
    if class_column not in gdf.columns:
        raise KeyError(f"Column '{class_column}' not found in {shp_path.name}. Available: {list(gdf.columns)}")

    if crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)

    shapes = [(geom, int(val)) for geom, val in zip(gdf.geometry, gdf[class_column]) if geom is not None]
    label_raster = rasterize(
        shapes=shapes,
        out_shape=(img_height, img_width),
        transform=transform,
        fill=0,
        dtype=np.int32,
    )

    # Vectorized pixel extraction
    sample_mask = label_raster != 0
    X = img[:, sample_mask].T
    y = label_raster[sample_mask]

    if len(y) == 0:
        raise ValueError("No overlapping pixels found between raster and training polygons.")

    if 0 < sample_fraction < 1.0:
        X, _, y, _ = train_test_split(
            X, y, train_size=sample_fraction, stratify=y, random_state=random_state
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    print(f"Training samples: {len(y_train)} | Validation samples: {len(y_test)}")

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    kappa = cohen_kappa_score(y_test, y_pred)
    print(f"Cohen's Kappa: {kappa:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Block inference preserving background NoData pixels
    valid_pixels_mask = np.any(img != nodata_val, axis=0).ravel()
    flat_pixels = img.reshape(img.shape[0], -1).T
    valid_indices = np.flatnonzero(valid_pixels_mask)

    predicted_flat = np.zeros(flat_pixels.shape[0], dtype=np.int16)
    for start in range(0, len(valid_indices), block_size):
        end = min(start + block_size, len(valid_indices))
        idx_slice = valid_indices[start:end]
        predicted_flat[idx_slice] = clf.predict(flat_pixels[idx_slice])

    classified_raster = predicted_flat.reshape(img_height, img_width)

    meta.update(
        count=1,
        dtype="int16",
        nodata=0,
        compress="lzw",
    )
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(classified_raster, indexes=1)

    print(f"Classified raster saved to: {out_path.as_posix()}")

    if show_plot:
        plt.figure(figsize=(10, 10))
        plt.imshow(classified_raster, cmap="tab10", interpolation="none")
        plt.title("Classified Land Cover Map")
        plt.colorbar(label="Class ID")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    INPUT_TIF = "data/input/orthomosaic.tif"
    TRAINING_SHP = "data/input/training_samples.shp"
    OUTPUT_TIF = "data/output/classified_orthomosaic.tif"

    train_and_classify_orthomosaic(
        input_raster=INPUT_TIF,
        training_shapefile=TRAINING_SHP,
        output_raster=OUTPUT_TIF,
        class_column="id",
        use_rgb_only=True,
        sample_fraction=0.7,
        test_size=0.2,
        block_size=50_000,
        show_plot=False,
    )