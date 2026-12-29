"""Evaluate a heterogeneous model/checkpoint ensemble on a shared held-out split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from skinfed.calibration import apply_decision_rule, fit_temperature, select_decision_rule
from skinfed.config import load_config
from skinfed.data import METADATA_FEATURE_DIM, cache_resized_images, read_manifest
from skinfed.federated import predict_logits
from skinfed.metrics import classification_metrics
from skinfed.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate a shared-split checkpoint ensemble")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="Repeat for each compatible run's best_model.pt (same split and class order required)")
    parser.add_argument("--output", default="runs/centralized_ensemble")
    args = parser.parse_args()
    if len(args.checkpoint) < 2:
        parser.error("provide at least two --checkpoint paths")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame, class_names = read_manifest(args.manifest)
    models, configs = [], []
    reference_assignments = None
    split_data = {}
    for checkpoint_path in args.checkpoint:
        run_dir = Path(checkpoint_path).resolve().parent
        config = load_config(run_dir / "config.yaml")
        if configs and (
            config.use_metadata != configs[0].use_metadata
            or config.partition_mode != configs[0].partition_mode
            or config.decision_metric != configs[0].decision_metric
        ):
            raise ValueError("Ensemble members must use the same metadata, partition mode, and selection metric")
        if config.cache_resized_images:
            cache = Path(args.manifest).resolve().parent / f".resized_cache_{config.image_size}"
            run_frame = cache_resized_images(frame.copy(), config.image_size, cache)
        else:
            run_frame = frame
        assignment_columns = ["manifest_index", "image_path", "split", "label", "patient_id"]
        saved_assignments = pd.read_csv(run_dir / "split_assignments.csv")
        if "hospital_id" in saved_assignments.columns:
            assignment_columns.append("hospital_id")
        assignments = saved_assignments.sort_values("manifest_index")[assignment_columns].reset_index(drop=True)
        if reference_assignments is None:
            reference_assignments = assignments
            split_data = {name: assignments.loc[assignments.split == name, "manifest_index"].to_numpy(dtype=int)
                          for name in ("validation", "test")}
        elif not reference_assignments.equals(assignments):
            raise ValueError("All checkpoints must use identical manifest rows, labels, groups, and split assignments")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if checkpoint["class_names"] != class_names:
            raise ValueError(f"Class order differs in {checkpoint_path}")
        model = build_model(
            len(class_names), pretrained=False, use_cbam=config.use_cbam,
            classifier_hidden_dim=config.classifier_hidden_dim,
            classifier_dropout=config.classifier_dropout,
            drop_path_rate=config.drop_path_rate, model_name=checkpoint.get("model_name", config.model_name),
            metadata_dim=checkpoint.get("metadata_dim", METADATA_FEATURE_DIM if config.use_metadata else 0),
            multiscale_head=checkpoint.get("multiscale_head", config.multiscale_head),
            multiscale_feature_dim=checkpoint.get("multiscale_feature_dim", config.multiscale_feature_dim),
            pooling=checkpoint.get("pooling", config.pooling),
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        models.append((model, run_frame, config))
        configs.append(config)

    val_probabilities, test_probabilities = [], []
    val_targets = test_targets = None
    for model, run_frame, config in models:
        val, y_val = predict_logits(model, run_frame, split_data["validation"], config, device)
        test, y_test = predict_logits(model, run_frame, split_data["test"], config, device)
        if val_targets is not None and (not np.array_equal(val_targets, y_val) or not np.array_equal(test_targets, y_test)):
            raise ValueError("Target order differs between ensemble members")
        val_targets, test_targets = y_val, y_test
        # Calibrate members separately before averaging. EfficientNet and
        # ConvNeXt can produce logits on different scales, so raw logit
        # averaging can let one architecture dominate the ensemble.
        temperature = fit_temperature(val, y_val)
        val_probabilities.append(torch.softmax(torch.as_tensor(val) / temperature, dim=1).numpy())
        test_probabilities.append(torch.softmax(torch.as_tensor(test) / temperature, dim=1).numpy())

    mean_val_probabilities = np.mean(val_probabilities, axis=0)
    mean_test_probabilities = np.mean(test_probabilities, axis=0)
    # The decision-rule helper accepts logits. Log of the mean probability
    # distribution preserves the ensemble ranking and sums back to that mean.
    mean_val_logits = np.log(np.clip(mean_val_probabilities, 1e-12, 1.0))
    mean_test_logits = np.log(np.clip(mean_test_probabilities, 1e-12, 1.0))
    train_rows = reference_assignments[reference_assignments.split == "train"]
    target_map = {name: index for index, name in enumerate(class_names)}
    train_counts = train_rows.label.astype(str).map(target_map).value_counts().reindex(
        range(len(class_names)), fill_value=0
    ).to_numpy()
    decision = select_decision_rule(
        mean_val_logits, val_targets, class_names, train_counts,
        metric=configs[0].decision_metric,
        preserve_melanoma_sensitivity=configs[0].preserve_melanoma_sensitivity,
        accuracy_loss_cap=configs[0].decision_accuracy_loss_cap,
    )
    raw_probabilities = mean_test_probabilities
    raw_predictions = mean_test_logits.argmax(axis=1)
    raw_metrics, raw_matrix = classification_metrics(test_targets, raw_probabilities, class_names, raw_predictions)
    probabilities, predicted_labels = apply_decision_rule(mean_test_logits, decision, class_names)
    metrics, matrix = classification_metrics(test_targets, probabilities, class_names, predicted_labels)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "decision_selection.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps({"members": [str(Path(p).resolve()) for p in args.checkpoint], "tta_views": [c.tta_views if c.tta else 1 for c in configs], "decision_selection": decision, "raw_argmax": raw_metrics, "selected": metrics, "test": metrics}, indent=2), encoding="utf-8")
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(output / "confusion_matrix.csv")
    pd.DataFrame(raw_matrix, index=class_names, columns=class_names).to_csv(output / "confusion_matrix_raw_argmax.csv")
    np.savez_compressed(output / "test_predictions.npz", class_names=np.asarray(class_names), targets=test_targets,
                        group_ids=reference_assignments.loc[reference_assignments.split == "test", "patient_id"].astype(str).to_numpy(dtype="U"),
                        raw_probabilities=raw_probabilities, raw_predictions=raw_predictions,
                        probabilities=probabilities, predicted_labels=predicted_labels)
    print(f"Ensemble results saved to: {output}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
