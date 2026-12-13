"""Compute per-class and global classification validation metrics (Precision, Recall, F1, Overall Accuracy, Cohen's Kappa) from confusion matrix CSVs."""

from pathlib import Path
import numpy as np
import pandas as pd


def evaluate_confusion_matrix(matrix: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Calculate per-class and overall accuracy metrics from a square confusion matrix (rows=reference, cols=predicted)."""
    n = max(matrix.shape[0], matrix.shape[1])
    sq_matrix = matrix.reindex(index=range(n), columns=range(n), fill_value=0)

    classes = [str(i + 1) for i in range(n)]
    sq_matrix.index = classes
    sq_matrix.columns = classes

    total_pixels = int(sq_matrix.values.sum())
    per_class_rows = []

    for cls in classes:
        row_sum = int(sq_matrix.loc[cls].sum())  # Reference total
        col_sum = int(sq_matrix[cls].sum())      # Predicted total
        tp = int(sq_matrix.loc[cls, cls])
        fn = row_sum - tp
        fp = col_sum - tp

        omission_pct = (fn / row_sum * 100.0) if row_sum > 0 else 0.0
        commission_pct = (fp / col_sum * 100.0) if col_sum > 0 else 0.0
        users_acc = (tp / col_sum) if col_sum > 0 else 0.0      # Precision
        producers_acc = (tp / row_sum) if row_sum > 0 else 0.0  # Recall
        f1 = (
            2.0 * users_acc * producers_acc / (users_acc + producers_acc)
            if (users_acc + producers_acc) > 0
            else 0.0
        )

        per_class_rows.append({
            "class_id": cls,
            "reference_pixels": row_sum,
            "predicted_pixels": col_sum,
            "true_positives": tp,
            "omission_error_pct": round(omission_pct, 2),
            "commission_error_pct": round(commission_pct, 2),
            "users_accuracy": round(users_acc, 4),
            "producers_accuracy": round(producers_acc, 4),
            "f1_score": round(f1, 4),
        })

    diagonal_sum = int(np.trace(sq_matrix.values))
    overall_accuracy_pct = (diagonal_sum / total_pixels * 100.0) if total_pixels > 0 else 0.0

    row_totals = sq_matrix.sum(axis=1).values
    col_totals = sq_matrix.sum(axis=0).values
    expected_agreement = (
        float(np.sum(row_totals * col_totals)) / total_pixels if total_pixels > 0 else 0.0
    )
    kappa = (
        (diagonal_sum - expected_agreement) / (total_pixels - expected_agreement)
        if total_pixels != expected_agreement
        else 0.0
    )

    summary = {
        "total_pixels": total_pixels,
        "overall_accuracy_pct": round(overall_accuracy_pct, 2),
        "kappa": round(kappa, 4),
        "formatted_matrix": sq_matrix,
    }
    return pd.DataFrame(per_class_rows), summary


def validate_folder(
    input_dir: str,
    output_dir: str,
    skip_rows: int = 2,
) -> pd.DataFrame:
    """Batch-process confusion matrix CSV files and export consolidated TXT and CSV reports."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(in_path.glob("*.csv"))
    if not csv_files:
        print(f"No confusion matrix CSV files found in: {in_path.as_posix()}")
        return pd.DataFrame()

    report_txt = out_path / "validation_report.txt"
    summary_records = []

    with open(report_txt, "w", encoding="utf-8") as f:
        for csv_file in csv_files:
            raw_df = pd.read_csv(csv_file, skiprows=skip_rows, header=None)
            matrix = raw_df.fillna(0).astype(int)

            class_df, metrics = evaluate_confusion_matrix(matrix)

            f.write(f"==================== {csv_file.stem} ====================\n")
            f.write("--- Confusion Matrix (Rows=Reference, Cols=Predicted) ---\n")
            f.write(metrics["formatted_matrix"].to_string())
            f.write("\n\n--- Per-Class Metrics ---\n")
            f.write(class_df.to_string(index=False))
            f.write(f"\n\nOverall Accuracy: {metrics['overall_accuracy_pct']:.2f}%\n")
            f.write(f"Cohen's Kappa: {metrics['kappa']:.4f}\n")
            f.write("---------------------------------------------------------\n\n")

            summary_records.append({
                "dataset": csv_file.stem,
                "total_pixels": metrics["total_pixels"],
                "overall_accuracy_pct": metrics["overall_accuracy_pct"],
                "kappa": metrics["kappa"],
                "mean_f1_score": round(float(class_df["f1_score"].mean()), 4),
            })
            print(f"Validated: {csv_file.name} | OA={metrics['overall_accuracy_pct']:.2f}% | Kappa={metrics['kappa']:.4f}")

    summary_df = pd.DataFrame(summary_records)
    summary_csv = out_path / "validation_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    print(f"Detailed report saved to: {report_txt.as_posix()}")
    print(f"Summary table saved to: {summary_csv.as_posix()}")
    return summary_df


if __name__ == "__main__":
    INPUT_DIR = "data/input/confusion_matrices"
    OUTPUT_DIR = "data/output/validation"

    validate_folder(
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        skip_rows=2,
    )