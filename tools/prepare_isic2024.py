from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ID_COLUMNS = ("isic_id", "image", "image_id", "image_name")


def find_column(frame: pd.DataFrame, requested: str | None, candidates: tuple[str, ...], description: str) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(f"{description} column {requested!r} is not in CSV; columns: {list(frame.columns)}")
        return requested
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    raise ValueError(f"Could not find {description} column. Tried {candidates}; columns: {list(frame.columns)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a patient-grouped ISIC 2024 binary classification manifest from JPEGs and CSV metadata"
    )
    parser.add_argument("--metadata", required=True, help="ISIC 2024 training metadata CSV (Kaggle train-metadata.csv)")
    parser.add_argument("--images", required=True, help="Directory of extracted ISIC 2024 JPEG files named by isic_id")
    parser.add_argument("--output", required=True, help="Output manifest CSV")
    parser.add_argument("--ground-truth", help="Optional separate CSV containing image IDs and binary target labels")
    parser.add_argument("--id-column", help="Image ID column; auto-detected by default")
    parser.add_argument("--label-column", default="target", help="Binary label column (default: target)")
    parser.add_argument("--patient-column", default="patient_id", help="Patient grouping column (default: patient_id)")
    args = parser.parse_args()

    metadata = pd.read_csv(args.metadata)
    metadata_id = find_column(metadata, args.id_column, ID_COLUMNS, "image ID")
    metadata[metadata_id] = metadata[metadata_id].astype(str).str.strip()
    if metadata[metadata_id].duplicated().any():
        raise ValueError(f"Metadata has duplicate image IDs in {metadata_id!r}")

    if args.label_column not in metadata.columns:
        if not args.ground_truth:
            raise ValueError(
                f"Metadata has no {args.label_column!r} column; provide --ground-truth with the binary labels"
            )
        truth = pd.read_csv(args.ground_truth)
        truth_id = find_column(truth, args.id_column, ID_COLUMNS, "ground-truth image ID")
        if args.label_column not in truth.columns:
            raise ValueError(f"Ground-truth CSV must contain {args.label_column!r}")
        truth[truth_id] = truth[truth_id].astype(str).str.strip()
        if truth[truth_id].duplicated().any():
            raise ValueError(f"Ground-truth CSV has duplicate image IDs in {truth_id!r}")
        metadata = metadata.merge(
            truth[[truth_id, args.label_column]], left_on=metadata_id, right_on=truth_id,
            how="left", validate="one_to_one",
        )
        if truth_id != metadata_id:
            metadata.drop(columns=[truth_id], inplace=True)

    labels = pd.to_numeric(metadata[args.label_column], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("ISIC 2024 labels must be complete binary values 0 (benign) and 1 (malignant)")
    metadata["label"] = labels.astype(int).map({0: "benign", 1: "malignant"})

    if args.patient_column not in metadata.columns:
        raise ValueError(
            f"Metadata is missing {args.patient_column!r}. Patient IDs are required to prevent patient leakage."
        )
    patient = metadata[args.patient_column].astype("string").str.strip()
    if patient.isna().any() or patient.eq("").any():
        raise ValueError("Patient IDs contain missing values; repair the metadata before splitting")
    metadata["patient_id"] = patient.astype(str)

    image_dir = Path(args.images)
    paths: dict[str, Path] = {}
    duplicates: set[str] = set()
    for path in image_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
            if path.stem in paths:
                duplicates.add(path.stem)
            else:
                paths[path.stem] = path.resolve()
    if duplicates:
        raise ValueError(f"Multiple JPEG files found for image ID {sorted(duplicates)[0]!r}")
    metadata["image_path"] = metadata[metadata_id].map(lambda image_id: str(paths.get(image_id, "")))
    missing = metadata.image_path.eq("")
    if missing.any():
        examples = ", ".join(metadata.loc[missing, metadata_id].head(5).tolist())
        raise FileNotFoundError(
            f"{int(missing.sum())} images were not found under {image_dir}; examples: {examples}"
        )

    age_column = next((name for name in ("age_approx", "age") if name in metadata.columns), None)
    sex_column = "sex" if "sex" in metadata.columns else None
    site_column = next(
        (name for name in ("anatom_site_general", "anatom_site_1", "site") if name in metadata.columns),
        None,
    )
    metadata["age"] = pd.to_numeric(metadata[age_column], errors="coerce") if age_column else float("nan")
    metadata["sex"] = metadata[sex_column].fillna("unknown") if sex_column else "unknown"
    metadata["site"] = metadata[site_column].fillna("unknown") if site_column else "unknown"
    metadata["image_id"] = metadata[metadata_id]
    metadata["lesion_id"] = metadata["lesion_id"].fillna("").astype(str) if "lesion_id" in metadata else ""

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["image_path", "label", "patient_id", "image_id", "lesion_id", "age", "sex", "site"]
    metadata[columns].to_csv(output, index=False)
    print(f"Patient groups: {metadata.patient_id.nunique()}")
    print("Image counts by label:")
    print(metadata.label.value_counts().sort_index().to_string())
    print(f"Wrote {len(metadata)} rows to {output.resolve()}")


if __name__ == "__main__":
    main()
