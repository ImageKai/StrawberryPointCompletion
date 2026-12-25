# Strawberry point cloud completion

## Data availability

The supplementary archive `PC_release.zip` contains trained PCN and P2C weights, paired partial and complete strawberry point clouds for field testing, and measured fruit weights and model estimates for the 59-fruit field analysis. Both models use the same 59 fruits in the same order. The release includes standalone inference code. Training data, laboratory validation data and the full training repositories are outside this release.

## Field test set

Both scripts read the same `manifest.csv` and the same 59 pairs under `test/strawberry/`. Keep the `PCN`, `P2C` and `test` folders together in `PC_release`.

- `test/strawberry/partial/` contains 59 model inputs.
- `test/strawberry/complete/` contains 59 corresponding ground-truth clouds.

Each row of `manifest.csv` links a fruit ID to its measured weight and both NumPy files. Join tables by `model_id`. In `field_predictions.csv`, `weight_g` is measured mass in grams. The other weight columns are estimates. The columns ending in `_ml` give convex hull volumes in milliliters for the reference, partial input and model outputs.

## Point clouds and reference correction

Each NumPy file contains 2,048 XYZ points in a float64 array of shape (2048, 3). Both scripts convert the arrays to float32 before inference and scoring.

## Model evaluation

| File | Implementation | Source run | Saved epoch |
| --- | --- | --- | ---: |
| `PCN/weights.pth` | PoinTr PCN | PCN_strawberry/PCN_models/strawberry_pcn_scratch | 135 |
| `P2C/weights.pth` | Partial2Complete P2C | P2C/EPN3DComplete_models/2026 | 24 |

Each PyTorch file retains the original `base_model`, `epoch` and `metrics` from the best checkpoint used in the test log. The stored metrics describe checkpoint selection. Optimizer state is omitted. Use the supplied YAML files for testing only.

### Run the standalone scripts

From the extracted `PC_release` directory, run these commands with Python 3.10 or later.

```bash
python -m pip install "torch>=2.0" numpy scipy PyYAML
python PCN/main.py
python P2C/main.py
```

Each script also runs as `python main.py` from its own model folder. CPU is the default. Use `--device cuda` with a compatible GPU and PyTorch build. The CPU evaluation was tested with PyTorch 2.7.

Each script writes 59 predicted PLY files, `volumes.csv` and `metrics.csv` to its own `results/` folder. Use `--output PATH` to select a different directory. Repeating a run replaces matching outputs. The scripts calculate convex hull volumes in mL and report R², RMSE in mL and MAPE in percent against the complete clouds.

The standalone scripts use the included model definitions, weights, model YAML and shared manifest. The unchanged project entry points in `PCN/original/main.py` and `P2C/original/main.py` are provided for reference and require the full PoinTr and Partial2Complete repositories respectively. Each model folder includes its project license.

For the Python environment required by `P2C/original/main.py`, see the [official P2C installation instructions](https://github.com/CuiRuikai/Partial2Complete#installation). The standalone `P2C/main.py` script only needs the packages listed above.

## Verify the download

From the extracted `PC_release` directory, run `sha256sum -c SHA256SUMS` before editing any files.
