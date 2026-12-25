"""Standalone field evaluation adapted from the model implementation. See LICENSE."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import yaml
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent
MODEL = "P2C"


class Encoder(nn.Module):
    def __init__(self, feat_dim):
        """
        PCN based encoder
        """
        super().__init__()

        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, feat_dim, 1)
        )

    def forward(self, x):
        bs, n, _ = x.shape
        feature = self.first_conv(x.transpose(2, 1))  # B 256 n
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]  # B 256 1
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)  # B 512 n
        feature = self.second_conv(feature)  # B 1024 n
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # B 1024
        return feature_global


class Decoder(nn.Module):
    def __init__(self, latent_dim=1024, num_output=2048):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_output = num_output

        self.mlp1 = nn.Sequential(
            nn.Linear(latent_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 3 * self.num_output)
        )

    def forward(self, z):
        bs = z.size(0)

        pcd = self.mlp1(z).reshape(bs, -1, 3)  #  B M C(3)

        return pcd



class P2C(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder(config.feat_dim)
        self.generator = Decoder(config.feat_dim, config.n_points)

    def forward(self, partial):
        return self.generator(self.encoder(partial)).contiguous()


def samples():
    release = ROOT.parent
    with (release / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            yield row["model_id"], release / row["partial_npy"], release / row["complete_npy"]


def read_cloud(path):
    points = np.load(path, allow_pickle=False).astype(np.float32)
    if points.shape != (2048, 3) or not np.isfinite(points).all():
        raise ValueError(f"Invalid XYZ cloud: {path}")
    return points


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=f"Evaluate {MODEL} on the strawberry field test set")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = SimpleNamespace(**yaml.safe_load((ROOT / "model.yaml").read_text())["model"])
    model = P2C(config)
    checkpoint = torch.load(ROOT / "weights.pth", map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in checkpoint["base_model"].items()}
    model.load_state_dict(state, strict=True)
    model.to(args.device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, partial, complete in samples():
        x = torch.from_numpy(read_cloud(partial)).unsqueeze(0).to(args.device)
        result = model(x)
        prediction = (result[-1] if isinstance(result, tuple) else result)[0].cpu().numpy()
        if prediction.shape != (2048, 3) or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid prediction for {name}")
        with (args.output / (name + ".ply")).open("wb") as f:
            f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 2048\n"
                    b"property float x\nproperty float y\nproperty float z\nend_header\n")
            f.write(prediction.astype("<f4").tobytes())
        gt = ConvexHull(read_cloud(complete)).volume * 1000
        pred = ConvexHull(prediction).volume * 1000
        rows.append(dict(model_id=name, ground_truth_ml=gt, predicted_ml=pred, error_ml=pred-gt))
    errors = np.array([row["error_ml"] for row in rows])
    volumes = np.array([row["ground_truth_ml"] for row in rows])
    metrics = dict(model=MODEL, count=len(rows),
                   R2=1 - np.sum(errors**2) / np.sum((volumes - volumes.mean())**2),
                   RMSE_ml=np.sqrt(np.mean(errors**2)),
                   MAPE_pct=100 * np.mean(np.abs(errors / volumes)))
    write_csv(args.output / "volumes.csv", rows)
    write_csv(args.output / "metrics.csv", [metrics])
    print((args.output / "metrics.csv").read_text(), args.output)


if __name__ == "__main__":
    main()
