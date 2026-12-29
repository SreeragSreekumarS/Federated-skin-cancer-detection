# Compact Federated Skin-Lesion Classifier

This project implements a privacy-preserving, non-IID federated learning workflow, redesigned for a laptop NVIDIA GTX 1650 (usually 4 GB VRAM). It uses a pretrained MobileNetV3-Large instead of ViT-B/16: 5.5 M parameters rather than about 86 M. A lightweight CBAM feature-attention head brings lesion-focused local and spatial attention without the memory cost of a Swin-plus-DenseNet hybrid. Client updates are trained one at a time, so GPU memory does not grow with the number of simulated hospitals.

## Important clinical note

This is a research tool, not a medical device. Do not use its output to diagnose, triage, or treat patients. Accuracy can only be established on a patient-level held-out test set that matches the intended clinical population; no implementation can honestly guarantee it exceeds every published result.

## What is improved over the reference paper

- Patient/lesion groups are assigned to one simulated hospital first, then split into train/validation/test within that hospital, preventing group leakage across partitions.
- Deterministic, class-dependent Dirichlet hospital assignment creates non-IID clients; class-balanced focal loss, pretrained transfer learning, and early stopping improve robust performance rather than training accuracy alone.
- FedProx reduces client drift. Sample-count FedAvg is the default; supported-class validation-quality weighting is an explicit comparison option.
- Macro F1, balanced accuracy, per-class sensitivity/specificity, ROC-AUC, and a confusion matrix are reported, not only accuracy.
- The supplied classifier profiles cover 288, 320, and 384 px inputs. Mixed precision, resized-image caching, sequential client simulation, adaptive learning-rate reduction, and gradient accumulation support the supplied hardware profiles.
- The optional CBAM head adapts the attention idea from multi-task lesion research to a classification-only dataset. A compact LayerNorm/dropout classifier head regularizes the CBAM-refined features without failing on small hospital batches. It does **not** claim segmentation, because segmentation masks are not part of this project's manifest.
- `tools/audit_manifest.py` identifies exact visual duplicates before combining datasets or splitting by patient, addressing the duplicate-image risk highlighted in transformer dataset research.

## Setup

1. Create and activate a Python 3.10+ environment.
2. Install the CUDA build of PyTorch suitable for your NVIDIA driver from [pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -r requirements.txt`.
3. Prepare a CSV manifest with `image_path,label,patient_id` columns. Metadata-enabled profiles also require canonical `age,sex,site` columns. Paths may be absolute or relative to the manifest. A true patient identifier is preferred; a lesion identifier groups images of the same lesion but does not guarantee that separate lesions from one patient stay together.
4. For HAM10000 and ISIC 2019, include metadata so lesion IDs and the approved age/sex/site fields are retained, then audit the manifest:

```powershell
python tools/prepare_ham10000.py --metadata C:\data\HAM10000_metadata.csv --images C:\data\HAM10000_images --output data\ham10000_metadata_manifest.csv
python tools/audit_manifest.py --manifest data\ham10000_manifest.csv --output runs\ham10000_duplicate_audit.csv
python tools/prepare_isic2019.py --ground-truth data\ISIC2019\ISIC_2019_Training_GroundTruth.csv --images data\ISIC2019\images\ISIC_2019_Training_Input --metadata data\ISIC2019\ISIC_2019_Training_Metadata.csv --output data\ISIC2019\isic2019_metadata_manifest.csv
python tools/audit_manifest.py --manifest data\ISIC2019\isic2019_manifest.csv --output runs\isic2019_duplicate_audit.csv
python train.py --manifest data\ham10000_manifest.csv --config config\gtx1650.yaml
```

The audit exits with status `1` when it finds duplicates. Review the CSV before training: remove accidental cross-dataset copies, resolve conflicting labels, and keep every duplicate group within one patient-level split. Near-duplicates are not automatically removed because doing so needs a clinical review.

The first run downloads ImageNet weights unless `--no-pretrained` is supplied. Training artifacts are kept in `runs/<name>/`: `best_model.pt`, `metrics.json`, `confusion_matrix.csv`, `hospital_metrics.json`, per-hospital confusion matrices in `hospital_metrics/`, class names, and `test_predictions.npz`. No raw images or per-client weights are copied there.

### Single-run 384 px accuracy-focused profile

For one HAM10000 federated run without a seed sweep, use the accuracy-focused MobileNetV3-Large + CBAM + metadata profile. It selects the checkpoint by validation accuracy, uses ordinary unweighted cross-entropy and mild randomized training-only contrast/sharpness enhancement plus DullRazor-style hair detection and inpainting, with the existing geometric/color augmentations, EMA, and 8-view test-time augmentation. Hair removal requires `opencv-python-headless` from `requirements.txt`:

```bash
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_384_accuracy.yaml
```

The held-out test split remains untouched during training and checkpoint selection. This profile is aimed at improving top-line accuracy, so rare-class recall may decrease; no training recipe can guarantee 90% accuracy. Check `runs/ham10000_v3_384_accuracy/metrics.json` for final raw-argmax and selected test accuracy and class-level metrics.

For a follow-up to a weak federated run, use `config/ham10000_v3_384_fedprox_accuracy.yaml`. It keeps `seed: 42`, `split_seed: 42`, the same hospital-first split settings, model, and image size; it uses the paper's 50 rounds, 3 local epochs per round, and batch size 32, while testing stronger FedProx (`0.01`), lower learning rates, and raw inputs without hair removal or extra contrast/sharpness transforms. Run it as a separate experiment:

```bash
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_384_fedprox_accuracy.yaml
```

Compare validation accuracy and then the final held-out test accuracy in `runs/ham10000_v3_384_fedprox_accuracy/metrics.json`. This isolates a plausible federation-drift and preprocessing improvement; it does not guarantee 95% accuracy.

Each completed training run also creates `runs/<name>/plots/` with client training accuracy/loss by federated round, global validation curves, combined and per-hospital held-out confusion-matrix heatmaps, per-class ROC AUC, ROC curves, and precision-recall curves. ROC and precision-recall curves are omitted for classes that do not have both positive and negative examples in the evaluated split. Client training curves are computed during local optimization; global curves use validation data, and final confusion matrices/ROC plots use held-out test data.

Each patient/lesion group is assigned to one simulated hospital before that hospital's train, validation, and held-out test subsets are made. Even with `dirichlet_alpha: 1.0` on HAM10000, rare classes such as DF and VASC may have very few examples at some hospitals; use combined test metrics as the primary result and interpret rare-class per-hospital metrics cautiously. `hospital_metrics.json` reports test metrics for every hospital, the combined test metrics, mean/standard deviation across hospitals, and worst-hospital macro F1. `metrics.json` also records local validation metrics for each selected hospital in every training round.

## Centralized baseline

Run the centralized comparison with the same manifest and config as the federated run:

```bash
python -m centralized_baseline.train --manifest data/HAM10000/ham10000_manifest.csv --config config/ham10000_gpu.yaml
```

Centralized runs also accept `--seed`, `--run-name`, `--image-size`, and `--model-name`. During training, a live batch progress line shows running loss, accuracy, elapsed time, and milliseconds per step; after each epoch it prints validation loss and accuracy. Final paired profiles keep `split_seed: 42` while varying the training seed. Validation selects among raw argmax, smoothed per-class thresholds, and prior logit adjustment using `decision_metric`, subject to `decision_accuracy_loss_cap` versus raw argmax validation accuracy. Candidate rules are also disallowed if melanoma sensitivity falls below raw argmax. Test reports always include raw argmax and selected-rule metrics.

If training reports non-finite logits or loss, retry with `--no-amp`; if it persists, lower `learning_rate` and `backbone_learning_rate` in a separate config. Use a new run name for the retry. A failed run has not produced final held-out test metrics.

To compare centralized MobileNetV3 with and without CBAM on the same data split, use a distinct run name:

```bash
python -m centralized_baseline.train --manifest data/HAM10000/ham10000_manifest.csv --config config/ham10000_gpu.yaml --no-cbam --run-name ham10000_mobilenetv3_no_cbam
```

The saved `config.yaml` records `use_cbam: false`; results are written to `runs/centralized/ham10000_mobilenetv3_no_cbam/`. Compare against the CBAM run using the same manifest, config, and split seed.

It trains one model over the full centralized training partition; FedProx and server aggregation do not apply centrally. The final paired profiles set `partition_mode: hospital_first`: patient/lesion groups are assigned to simulated hospitals, then each hospital is split, and the centralized runner merges those hospital partitions for training. This makes its train/validation/test rows identical to the matching federated run while still training centrally. `split_assignments.csv` records hospital and split for auditing.

Every metric report includes accuracy, balanced accuracy, micro/macro/weighted precision-recall-F1, one-vs-rest ROC-AUC, average precision, top-2 accuracy, Cohen's kappa, Matthews correlation coefficient, and log loss. For every class it includes precision (PPV), sensitivity/recall, specificity, negative predictive value, F1, ROC-AUC, average precision, false-positive/false-negative rates, TP/TN/FP/FN counts, and support. Confusion matrices are saved separately.

## Verify before using medical data

Run `python tools/check_setup.py`. For the GTX 1650 setup, confirm it identifies the GPU and reports `CUDA available: True`. On a CPU-only laptop, `CUDA available: False` is expected; continue with `python tools/smoke_test.py`. This creates temporary artificial images, performs one federated training round, checks evaluation and aggregation, prints `SMOKE TEST PASSED`, and leaves no data or model files behind.

## Optional lesion segmentation preprocessing

The ISIC 2018 Task 1 images and ground-truth masks can train an auxiliary U-Net. The segmenter can then predict lesion regions in HAM10000 and ISIC 2019 images and create padded lesion crops for a separate classifier run. It does not alter the original images or manifests. Segmentation can help focus the classifier, but accuracy gains are not guaranteed.

From the project root, train the segmenter on the extracted ISIC 2018 folders:

```bash
python -m tools.train_segmenter \
  --images data/ISIC2018_segmentation/images/ISIC2018_Task1-2_Training_Input \
  --masks data/ISIC2018_segmentation/masks/ISIC2018_Task1_Training_GroundTruth \
  --output runs/isic2018_segmenter/best_segmenter.pt \
  --epochs 40 --batch-size 8 --size 256
```

Apply the trained segmenter to each classification dataset, then train with the new manifest:

```bash
python -m tools.apply_segmenter \
  --manifest data/HAM10000/ham10000_manifest.csv \
  --checkpoint runs/isic2018_segmenter/best_segmenter.pt \
  --output-dir data/HAM10000/segmented_images \
  --output-manifest data/HAM10000/ham10000_segmented_manifest.csv
python train.py --manifest data/HAM10000/ham10000_segmented_manifest.csv --config config/ham10000_gpu.yaml

python -m tools.apply_segmenter \
  --manifest data/ISIC2019/isic2019_manifest.csv \
  --checkpoint runs/isic2018_segmenter/best_segmenter.pt \
  --output-dir data/ISIC2019/segmented_images \
  --output-manifest data/ISIC2019/isic2019_segmented_manifest.csv
python train.py --manifest data/ISIC2019/isic2019_segmented_manifest.csv --config config/isic2019_gpu.yaml
```

Keep the original manifests and baseline run outputs. Each classifier config uses the same fixed seed and split logic, so the original and segmented runs can be compared on the same held-out rows. Before claiming test performance, check for duplicate images between the ISIC 2018 segmenter training images and the HAM10000/ISIC 2019 test images; overlapping images can leak information into the evaluation. Review predicted crops from several images, especially rare or unusually large lesions, before relying on the segmented run.

## Full-image resolution and MobileNet comparisons

The default HAM10000 and ISIC 2019 GPU configs use 288 px inputs. The 320 and 384 configs create and reuse square, pre-resized JPEG copies in `.resized_cache_<size>` beside the manifest. Preprocessing preserves the complete image by fitting and padding rather than cropping or stretching. Use the original manifest, not an optional segmented manifest:

```bash
python train.py --manifest data/HAM10000/ham10000_manifest.csv --config config/ham10000_gpu.yaml
python train.py --manifest data/ISIC2019/isic2019_manifest.csv --config config/isic2019_gpu.yaml
python -m centralized_baseline.train --manifest data/HAM10000/ham10000_manifest.csv --config config/ham10000_320.yaml
python -m centralized_baseline.train --manifest data/HAM10000/ham10000_manifest.csv --config config/ham10000_384.yaml
```

For ISIC, use the matching `isic2019_320.yaml` and `isic2019_384.yaml`. Higher resolution can retain more detail but needs more GPU memory and does not guarantee better scores.

Recent `timm` releases provide MobileNetV4. Install requirements, then check the installed version and model name:

```bash
python -c "import timm; print(timm.__version__, 'mobilenetv4_conv_medium' in timm.list_models())"
python -m centralized_baseline.train --manifest data/HAM10000/ham10000_manifest.csv --config config/ham10000_v4_medium_320.yaml
```

For the HAM10000 MobileNetV3 ensemble, train three V3-320 centralized runs with distinct training seeds while keeping the same partition:

```bash
python tools/run_seed_sweep.py --mode centralized --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seeds 42 123 2026
python -m centralized_baseline.ensemble --manifest data/HAM10000/ham10000_metadata_manifest.csv --checkpoint runs/centralized/ham10000_v3_320_no_cbam_seed42/best_model.pt --checkpoint runs/centralized/ham10000_v3_320_no_cbam_seed123/best_model.pt --checkpoint runs/centralized/ham10000_v3_320_no_cbam_seed2026/best_model.pt --output runs/ham10000_v3_320_ensemble
python tools/summarize_seed_runs.py --run runs/centralized/ham10000_v3_320_no_cbam_seed42 --run runs/centralized/ham10000_v3_320_no_cbam_seed123 --run runs/centralized/ham10000_v3_320_no_cbam_seed2026 --output runs/ham10000_v3_seed_summary.csv
```

The ensemble verifies that saved group splits and label order match, applies each member's configured TTA, temperature-calibrates each member on the shared validation split, averages probabilities, and selects the final decision rule on validation predictions. It accepts different supported backbones when their class order, metadata setting, partition mode, and decision metric agree.

## EfficientNetV2-S + ConvNeXt ensemble

The matched HAM10000 profiles below use the same lesion-grouped split (`split_seed: 42`) and training recipe; only the backbone changes. Run three training seeds for each architecture, then combine all six best checkpoints. This uses the same held-out test patients for both models and the ensemble:

```bash
python tools/run_seed_sweep.py --mode federated --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_efficientnetv2_s_384_ensemble.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode federated --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_convnext_tiny_384_ensemble.yaml --seeds 42 123 2026
python -m centralized_baseline.ensemble --manifest data/HAM10000/ham10000_metadata_manifest.csv \
  --checkpoint runs/ham10000_efficientnetv2_s_384_ensemble_seed42/best_model.pt \
  --checkpoint runs/ham10000_efficientnetv2_s_384_ensemble_seed123/best_model.pt \
  --checkpoint runs/ham10000_efficientnetv2_s_384_ensemble_seed2026/best_model.pt \
  --checkpoint runs/ham10000_convnext_tiny_384_ensemble_seed42/best_model.pt \
  --checkpoint runs/ham10000_convnext_tiny_384_ensemble_seed123/best_model.pt \
  --checkpoint runs/ham10000_convnext_tiny_384_ensemble_seed2026/best_model.pt \
  --output runs/ham10000_effnet_convnext_6model_ensemble
python tools/report_run_metrics.py --run runs/ham10000_effnet_convnext_6model_ensemble \
  --output-prefix runs/ham10000_effnet_convnext_ensemble_report
```

For the two model seed summaries, run `tools/summarize_seed_runs.py` once with the three EfficientNet run directories and once with the three ConvNeXt run directories. Compare melanoma ROC-AUC/AP and the ROC curves as ranking measures, alongside sensitivity and false-positive behavior. A higher AUC does not guarantee fewer false alarms at every sensitivity; that requires the ROC curve to dominate at the operating point. The ensemble is evaluated once on the held-out test split after validation calibration and selection.

## Final metadata-enabled V3 profiles and federated comparison

Rebuild the metadata manifests with the commands in Setup. HAM10000 uses `age`, `sex`, and `localization`; ISIC 2019 uses `age_approx`, `sex`, and `anatom_site_general`. Missing values map to explicit unknown encodings. Age is scaled by 100 with a missing-value indicator. Only these three fields enter the model; the preparers omit `dx_type`.

The V3 classifier projects the metadata through a small MLP and concatenates it with pooled image features before the classifier. The same metadata pipeline is used in centralized and federated training. Run every profile at the same seeds for a direct comparison; `split_seed: 42` is fixed independently of training seeds. Mean ± standard deviation here describes variation across training seeds on the same held-out partition, not uncertainty from different test splits:

```bash
# Centralized seed runs, using the hospital-first partition merged into one training set
python tools/run_seed_sweep.py --mode centralized --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode centralized --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode centralized --manifest data/ISIC2019/isic2019_metadata_manifest.csv --config config/isic2019_v3_320_no_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode centralized --manifest data/ISIC2019/isic2019_metadata_manifest.csv --config config/isic2019_v3_320_cbam.yaml --seeds 42 123 2026

# Federated runs on the exact same partitions
python tools/run_seed_sweep.py --mode federated --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode federated --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode federated --manifest data/ISIC2019/isic2019_metadata_manifest.csv --config config/isic2019_v3_320_no_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode federated --manifest data/ISIC2019/isic2019_metadata_manifest.csv --config config/isic2019_v3_320_cbam.yaml --seeds 42 123 2026
```

For the controlled HAM10000 2×2 comparison (federated/centralized × metadata/no metadata), use the metadata profile above and the matching `config/ham10000_v3_320_no_cbam_nometa.yaml` profile. Apart from the run name, only `use_metadata` differs. Run each mode three times:

```bash
python tools/run_seed_sweep.py --mode federated --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode federated --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam_nometa.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode centralized --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seeds 42 123 2026
python tools/run_seed_sweep.py --mode centralized --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam_nometa.yaml --seeds 42 123 2026
```

Federated aggregation defaults to sample-count FedAvg. To compare the optional supported-class validation-quality weighting on one matched seed, run the same config and seed once with each weighting:

```bash
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seed 42 --run-name ham10000_v3_seed42_samples --aggregation-weighting samples
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_320_no_cbam.yaml --seed 42 --run-name ham10000_v3_seed42_quality --aggregation-weighting quality
```

`make_federated_splits` tries to assign at least three groups of each class to each hospital when the dataset has enough groups. If that minimum is impossible for a rare class, it warns and distributes the available groups as evenly as possible. At startup it prints the hospital × split × class group-count table and warns about missing class/split combinations. The saved `split_assignments.csv` records the exact partition.

`aggregation_weighting: samples` is plain FedAvg by client sample count. `quality` multiplies sample count by validation macro-F1 over classes present in that client's validation labels. Clients submit their EMA model state, matching the state used for quality evaluation.

## ISIC 2019 → HAM10000 external evaluation

This experiment trains on the non-HAM portion of ISIC 2019 and evaluates HAM10000 only after checkpoint and decision-rule selection are complete. The HAM test set must not be used to tune augmentation, thresholds, checkpoints, or hyperparameters. The ISIC training manifest must include metadata (`lesion_id`) so source institutions and lesion groups can be identified.

Prepare both harmonized label variants and audit perceptual duplicates. In this data release, ISIC metadata uses `HAM_`, `BCN_`, and `MSK4_` lesion ID prefixes; missing lesion IDs are grouped as MSK images, with each missing-ID image treated as its own group. The builder confirms the source counts and removes exact HAM image-ID overlaps plus ISIC images within pHash Hamming distance 4 of a HAM image. Review `preparation_summary.json`, `isic_source_audit.csv`, and `cross_dataset_phash_duplicates.csv` before training:

```bash
python tools/prepare_isic2019_external_ham.py \
  --isic-manifest data/ISIC2019/isic2019_metadata_manifest.csv \
  --isic-metadata data/ISIC2019/ISIC_2019_Training_Metadata.csv \
  --ham-metadata data/HAM10000/HAM10000_metadata.csv \
  --ham-images data/HAM10000/images \
  --output-dir data/ISIC2019_HAM_external
```

The `merged` manifest maps ISIC `AK` and `SCC` to `akiec`; `scc_excluded` drops SCC and maps AK to `akiec`. HAM remains the same seven classes in both views. For example, run the source-institution clients with color constancy, no metadata, 384px images, and the separate HAM external test:

```bash
python train.py \
  --manifest data/ISIC2019_HAM_external/isic2019_train_merged.csv \
  --external-test-manifest data/ISIC2019_HAM_external/ham10000_external_merged.csv \
  --config config/isic2019_to_ham10000_source.yaml
```

Use `config/isic2019_to_ham10000_dirichlet.yaml` with the same manifests for the three-client simulated-partition comparison. To report the alternate label mapping, switch both manifest filenames from `_merged.csv` to `_scc_excluded.csv` and use a distinct run name/config copy so outputs remain separate. The internal ISIC train/validation/test partitions are lesion-grouped within each client; validation selects checkpoints and the decision rule, internal test reports the in-domain comparison, and external HAM metrics are written to `external_test_metrics.json` with confusion matrices and predictions alongside it. Reports include accuracy, balanced accuracy, macro-F1, and per-class sensitivity for raw argmax and the validation-selected rule. Exact image-ID overlap is checked again by the trainer. The standalone `tools/audit_cross_dataset_duplicates.py` can repeat the pHash audit for any two manifests.

If the ISIC V4 reference run used `--no-amp`, add `--no-amp` to the corresponding sweeps for an apples-to-apples optimization recipe. Summarize a seed group with repeated `--run` arguments, for example:

```bash
python tools/summarize_seed_runs.py --run runs/ham10000_v3_320_no_cbam_seed42 --run runs/ham10000_v3_320_no_cbam_seed123 --run runs/ham10000_v3_320_no_cbam_seed2026 --output runs/ham10000_federated_v3_seed_summary.csv
```

Use the same summarizer separately for each of the four 2×2 groups. For example, centralized metadata-off results are under `runs/centralized/ham10000_v3_320_no_cbam_nometa_seed<seed>/`; federated results use `runs/ham10000_v3_320_no_cbam_nometa_seed<seed>/`. Keep each group separate so the metadata and federation effects can be compared independently.

## Classifier runs with segmentation

After `runs/isic2018_segmenter/best_segmenter.pt` has been created, first apply it to each dataset's original manifest. Then train using the new segmented manifest and the matching segmented config. These commands create a lesion-centered crop with padding, and the classifier resizes that crop to 288 px while preserving its proportions:

```bash
python -m tools.apply_segmenter \
  --manifest data/HAM10000/ham10000_manifest.csv \
  --checkpoint runs/isic2018_segmenter/best_segmenter.pt \
  --output-dir data/HAM10000/segmented_images \
  --output-manifest data/HAM10000/ham10000_segmented_manifest.csv
python train.py --manifest data/HAM10000/ham10000_segmented_manifest.csv --config config/ham10000_segmented_288.yaml

python -m tools.apply_segmenter \
  --manifest data/ISIC2019/isic2019_manifest.csv \
  --checkpoint runs/isic2018_segmenter/best_segmenter.pt \
  --output-dir data/ISIC2019/segmented_images \
  --output-manifest data/ISIC2019/isic2019_segmented_manifest.csv
python train.py --manifest data/ISIC2019/isic2019_segmented_manifest.csv --config config/isic2019_segmented_288.yaml
```

The segmented configs use the same 288 px input size as the full-image configs. Review some generated crops before training. Segmentation may improve focus, but an accuracy increase is not guaranteed.

## Tune safely

- If CUDA reports out-of-memory, keep `image_size: 288`, reduce `batch_size`, and raise `gradient_accumulation` to preserve the effective batch size.
- Start with `rounds: 8` to verify data. The default 30 rounds is a realistic fine-tuning run, not a claim of clinical readiness.
- Use `clients: 3` to reproduce the paper's simulation. Federated simulation is not a substitute for real institutional deployment; raw data still stays in each configured local client in a real deployment.
- Set `use_cbam: false` if you need the original MobileNetV3 head for an ablation. The GTX 1650 profile also uses 288 px inputs with a smaller batch and gradient accumulation; 4 GB VRAM may still require further batch-size reduction.
- The GPU configs enable strong augmentation and apply MixUp or CutMix to half of training batches. Weight decay is `0.01`; stochastic depth is applied through MobileNetV3 residual blocks.
- `learning_rate` sets the classifier-head rate (`0.001`). The backbone starts at `backbone_learning_rate: 0.0001`, with `layerwise_lr_decay` reducing rates for earlier feature layers. Validation-driven reductions scale all rates together.
- Validation and final test metrics use EMA weights rather than raw weights. Local and centralized EMAs update per optimizer step (`ema_decay: 0.995`); the federated server EMA updates once per round (`server_ema_decay: 0.9`).
- The global validation macro-F1 controls the learning-rate schedule. After `lr_patience` rounds without improvement, each client scales future rates by `lr_factor`, down to `min_learning_rate`.

## MobileNetV3 multi-scale feature head

The optional `multiscale_head` keeps the pretrained MobileNetV3-Large backbone and combines pooled outputs from three feature stages (40, 112, and 960 channels) before the classifier. This gives the classifier earlier fine-texture features as well as later semantic features; the existing CBAM remains on the final feature map. The HAM profile keeps the 384px, 50-round, 3-epoch, batch-32, FedProx 0.01 training setup and lesion-group split. It also enables client-local inverse-frequency sampling, mild client-specific log-prior adjustment (`0.1`), and validation selection by balanced accuracy with at most a 1 percentage-point accuracy loss versus raw argmax:

```bash
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_384_multiscale.yaml
python -m centralized_baseline.train --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_v3_384_multiscale.yaml --run-name ham10000_v3_384_multiscale_centralized
```

Compare `runs/ham10000_v3_384_multiscale_balanced/metrics.json` with `runs/ham10000_v3_384_fedprox_accuracy/metrics.json`, especially combined raw-argmax test accuracy, balanced accuracy, macro-F1, and per-class sensitivity. This run changes the feature head and rare-class recipe together, so the comparison measures their combined effect. The decision-rule cap is measured on validation only; raw and selected test metrics are both reported. Class-balanced sampling cannot create examples for a class absent from a client's training partition. Existing configs leave `multiscale_head: false` and client logit adjustment off.

## Previewing preprocessing effects

Create a contact sheet of random images showing the original alongside hair removal, auto-contrast, sharpness, equalization, color constancy, and a combined diagnostic preview:

```bash
python tools/preview_preprocessing.py \
  --manifest data/HAM10000/ham10000_metadata_manifest.csv \
  --config config/ham10000_v3_384_accuracy.yaml \
  --samples 6 --seed 42 \
  --output runs/preprocessing_preview
```

Open `runs/preprocessing_preview/preprocessing_contact_sheet.png`. Each effect is forced separately so it is easy to inspect; training applies the enabled effects stochastically. The accuracy config enables enhancement operations (auto-contrast p=0.10, sharpness p=0.10, equalization p=0.05) and hair removal p=0.15. The current multi-scale config has those operations disabled (`image_enhancement: false`, `hair_removal_probability: 0.0`, `color_constancy: false`), so choose the config from the run whose preprocessing you want to inspect. Hair removal requires `opencv-python-headless`.

## Rare-class comparison and confidence intervals

For HAM10000, the EfficientNetV2-S profiles below keep the same lesion-grouped split and training recipe. Each changes only the balancing option; use the same seed for a controlled comparison:

```bash
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_efficientnetv2_s_384_macro_f1_control.yaml
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_efficientnetv2_s_384_macro_f1_sampling_075.yaml
python train.py --manifest data/HAM10000/ham10000_metadata_manifest.csv --config config/ham10000_efficientnetv2_s_384_macro_f1_inverse_frequency.yaml
```

All three select checkpoints and validation decision rules by macro-F1. The sampling profile uses `balanced_sampling_power: 0.75`; the inverse-frequency profile turns sampling off and uses `class_weighting: inverse_frequency`. Avoid combining both in this comparison because their effects would be confounded.

Create 95% patient/lesion-group bootstrap intervals and per-class precision, recall, and F1 tables from saved predictions:

```bash
python tools/report_run_metrics.py \
  --run runs/ham10000_efficientnetv2_s_384_macro_f1_control \
  --run runs/ham10000_efficientnetv2_s_384_macro_f1_sampling_075 \
  --run runs/ham10000_efficientnetv2_s_384_macro_f1_inverse_frequency \
  --output-prefix runs/ham10000_rareclass_report
```

This writes `ham10000_rareclass_report_headline.csv` (accuracy, balanced accuracy, macro-F1 and 95% intervals) and `ham10000_rareclass_report_per_class.csv` (per-class precision, recall and F1 with intervals). New prediction files retain patient IDs so bootstrap resampling keeps each patient's images together. Older prediction files without those IDs use image-level bootstrap and are labeled as such in the report.
