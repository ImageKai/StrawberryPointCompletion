# Strawberry point cloud completion

## Data availability

The supplementary archive `PC_release.zip` contains trained PCN and P2C weights, paired partial and complete strawberry point clouds for field testing, and measured fruit weights and model estimates for the 59-fruit field analysis. Both models use the same 59 fruits in the same order. Training data, laboratory validation data and model source code are outside this release.

## Field test set

| Model | Default test index | Partial and complete pairs |
| --- | --- | ---: |
| PCN | `PCN/PCN.json` | 59 |
| P2C | `P2C/EPN3D.json` | 59 |

Each row of `manifest.csv` links a fruit ID to its measured weight and four point cloud files. Join tables by `model_id`. In `field_predictions.csv`, `weight_g` is measured mass in grams. The other weight columns are estimates. The columns ending in `_ml` give convex hull volumes in milliliters for the reference, partial input and model outputs.

## Point clouds and reference correction

Both formats contain the same 59 pairs. Each input and reference has 2,048 XYZ points. P2C uses NumPy float64 arrays of shape (2048, 3) under `P2C/strawberry/{partial,complete}`. PCN uses binary float32 PCD under `PCN/test`, with taxonomy `12345678` (strawberry) and one partial view, `00.pcd`. The coordinates match after conversion to float32. Use partial clouds as inputs and complete clouds for scoring.

Both test sets already include the corrected reference for `1_BRILLIANCE_Fruit2_0`. To meet PCN’s 2,048-point requirement, both files retain all 2,039 corrected XYZ rows and append nine repeats (zero-based rows 0, 227, …, 1816). The repeats preserve the 20.1331 mL convex hull volume and can affect point-averaged metrics. The first 2,039 rows recover the corrected XYZ cloud without padding. Use the indexed files directly. To reproduce the reference and partial volumes, compute the 3D convex hull volume of the PCD coordinates and multiply by 1,000.

## Model evaluation

| File | Implementation | Source run | Saved epoch |
| --- | --- | --- | ---: |
| `PCN/weights.pth` | PoinTr PCN | PCN_strawberry/PCN_models/strawberry_pcn_scratch | 135 |
| `P2C/weights.pth` | Partial2Complete P2C | P2C/EPN3DComplete_models/2026 | 24 |

Each PyTorch file retains the original `base_model`, `epoch` and `metrics` from the best checkpoint used in the test log. The stored metrics describe checkpoint selection. Optimizer state is omitted. Use the supplied YAML files for testing only.

Install the respective project dependencies and compiled extensions. From each project root, make the extracted folder accessible as `PC_release` (a symbolic link works). Ensure the project's taxonomy lookup maps `12345678` to `strawberry`. Run the corresponding command in that project's environment.

```bash
# PoinTr
python main.py --test --config PC_release/PCN/model.yaml --ckpts PC_release/PCN/weights.pth

# Partial2Complete
python main.py --test --config PC_release/P2C/model.yaml --ckpts PC_release/P2C/weights.pth
```

## Verify the download

From the extracted `PC_release` directory, run `sha256sum -c SHA256SUMS` before editing any files.
