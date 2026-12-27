"""Create headline and per-class test tables with bootstrap confidence intervals."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def confusion_metrics(matrix: np.ndarray) -> tuple[dict[str, float], list[dict[str, float]]]:
    matrix = np.asarray(matrix, dtype=np.float64)
    total = float(matrix.sum())
    tp = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = support > 0
    headline = {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "balanced_accuracy": float(recall[present].mean()) if present.any() else 0.0,
        # Matches the project's macro_f1: fixed class list, zero_division=0.
        "macro_f1": float(f1.mean()) if len(f1) else 0.0,
    }
    per_class = [
        {"precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "support": int(support[i])}
        for i in range(len(tp))
    ]
    return headline, per_class


def bootstrap_intervals(
    targets: np.ndarray, predictions: np.ndarray, groups: np.ndarray | None,
    class_count: int, replicates: int, seed: int,
) -> tuple[dict[str, tuple[float, float]], list[dict[str, tuple[float, float]]], str]:
    y = np.asarray(targets, dtype=int)
    pred = np.asarray(predictions, dtype=int)
    if y.shape != pred.shape or y.ndim != 1:
        raise ValueError("Targets and predictions must be matching one-dimensional arrays")
    if groups is None or len(groups) != len(y):
        groups = np.arange(len(y)).astype(str)
        method = "image bootstrap (group IDs unavailable)"
    else:
        groups = np.asarray(groups).astype(str)
        method = "patient/lesion-group bootstrap"

    _, inverse = np.unique(groups, return_inverse=True)
    group_count = int(inverse.max()) + 1 if len(inverse) else 0
    # Store one confusion matrix per sampling unit. Resampling units then only
    # requires summing these small matrices, even for large test sets.
    code = y * class_count + pred
    per_group = np.zeros((group_count, class_count * class_count), dtype=np.int64)
    np.add.at(per_group, (inverse, code), 1)
    per_group = per_group.reshape(group_count, class_count, class_count)
    rng = np.random.default_rng(seed)
    headline_values = {key: np.empty(replicates, dtype=np.float64)
                       for key in ("accuracy", "balanced_accuracy", "macro_f1")}
    class_values = [{key: np.empty(replicates, dtype=np.float64)
                     for key in ("precision", "recall", "f1")} for _ in range(class_count)]
    for b in range(replicates):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        multiplicity = np.bincount(sampled_groups, minlength=group_count)
        matrix = np.einsum("g,gij->ij", multiplicity, per_group, optimize=True)
        headline, per_class = confusion_metrics(matrix)
        for key, value in headline.items():
            headline_values[key][b] = value
        for i, values in enumerate(per_class):
            for key in ("precision", "recall", "f1"):
                class_values[i][key][b] = values[key]
    def bounds(values: np.ndarray) -> tuple[float, float]:
        low, high = np.quantile(values, [0.025, 0.975])
        return float(low), float(high)
    return ({key: bounds(values) for key, values in headline_values.items()},
            [{key: bounds(values) for key, values in values_by_metric.items()}
             for values_by_metric in class_values], method)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True,
                        help="Run directory containing test_predictions.npz; repeat for multiple runs")
    parser.add_argument("--output-prefix", default="runs/test_report")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    headline_rows: list[dict] = []
    class_rows: list[dict] = []
    for run in args.run:
        run_dir = Path(run)
        arrays = load_npz(run_dir / "test_predictions.npz")
        names = [str(v) for v in arrays["class_names"].tolist()]
        if "combined_targets" in arrays:
            targets = arrays["combined_targets"]
            groups = arrays.get("combined_group_ids")
            pipelines = {
                "raw_argmax": arrays["combined_raw_predictions"],
                "selected": arrays["combined_selected_predictions"],
            }
        else:
            targets = arrays["targets"]
            groups = arrays.get("group_ids")
            selected_key = "selected_predictions" if "selected_predictions" in arrays else "predicted_labels"
            pipelines = {"raw_argmax": arrays["raw_predictions"], "selected": arrays[selected_key]}
        for pipeline, predictions in pipelines.items():
            matrix = np.bincount(
                np.asarray(targets, dtype=int) * len(names) + np.asarray(predictions, dtype=int),
                minlength=len(names) ** 2,
            ).reshape(len(names), len(names))
            point, point_per_class = confusion_metrics(matrix)
            overall_ci, class_ci, method = bootstrap_intervals(
                targets, predictions, groups, len(names), args.bootstrap,
                args.seed + len(headline_rows),
            )
            headline_rows.append({
                "run": str(run_dir), "pipeline": pipeline, "n_test": int(len(targets)),
                "bootstrap_method": method, "bootstrap_replicates": args.bootstrap,
                **{f"{metric}_estimate": value for metric, value in point.items()},
                **{f"{metric}_ci95_low": overall_ci[metric][0] for metric in point},
                **{f"{metric}_ci95_high": overall_ci[metric][1] for metric in point},
            })
            for name, point_values, ci_values in zip(names, point_per_class, class_ci):
                class_rows.append({
                    "run": str(run_dir), "pipeline": pipeline, "class": name,
                    "support": point_values["support"], "bootstrap_method": method,
                    "bootstrap_replicates": args.bootstrap,
                    **{f"{metric}_estimate": point_values[metric] for metric in ("precision", "recall", "f1")},
                    **{f"{metric}_ci95_low": ci_values[metric][0] for metric in ci_values},
                    **{f"{metric}_ci95_high": ci_values[metric][1] for metric in ci_values},
                })

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    headline_path = prefix.with_name(prefix.name + "_headline.csv")
    class_path = prefix.with_name(prefix.name + "_per_class.csv")
    headline_frame = pd.DataFrame(headline_rows)
    class_frame = pd.DataFrame(class_rows)
    headline_frame.to_csv(headline_path, index=False)
    class_frame.to_csv(class_path, index=False)
    print("Headline results (accuracy, balanced accuracy, macro-F1 with 95% CIs):")
    print(headline_frame.to_string(index=False))
    print(f"Saved per-run headline table: {headline_path}")
    print(f"Saved per-class precision/recall/F1 table: {class_path}")


if __name__ == "__main__":
    main()
