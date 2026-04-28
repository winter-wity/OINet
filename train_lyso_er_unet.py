import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from train_two_channel_unet import SmallSEUNet, read_two_channel_tif, robust_normalize_cyx, tiled_predict


@dataclass(frozen=True)
class Sample:
    key: str
    input_path: Path
    er_mask_path: Path
    lyso_mask_path: Path


def discover_samples(input_dir: Path, mask_dir: Path) -> list[Sample]:
    samples: list[Sample] = []
    for input_path in sorted(input_dir.glob("*.tif")):
        key = input_path.stem
        er = mask_dir / f"{key}_er_mask.tif"
        lyso = mask_dir / f"{key}_lyso_mask.tif"
        if er.exists() and lyso.exists():
            samples.append(Sample(key, input_path, er, lyso))
    if len(samples) < 3:
        raise RuntimeError(f"Need at least 3 paired samples, found {len(samples)}")
    return samples


class PatchDataset(Dataset):
    def __init__(
        self,
        samples: list[Sample],
        patch_size: int,
        patches_per_epoch: int,
        train: bool,
        min_foreground: float,
        foreground_sample_prob: float,
        seed: int,
    ):
        self.samples = samples
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch
        self.train = train
        self.min_foreground = min_foreground
        self.foreground_sample_prob = foreground_sample_prob
        self.rng = random.Random(seed)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.fixed_patches = self._make_fixed_patches() if not train else None

    def __len__(self) -> int:
        return self.patches_per_epoch

    def _load_sample(self, sample: Sample) -> tuple[np.ndarray, np.ndarray]:
        if sample.key in self.cache:
            return self.cache[sample.key]
        x = robust_normalize_cyx(read_two_channel_tif(sample.input_path))
        er = tifffile.imread(str(sample.er_mask_path)).astype(np.float32)
        lyso = tifffile.imread(str(sample.lyso_mask_path)).astype(np.float32)
        y = np.stack([(er > 0).astype(np.float32), (lyso > 0).astype(np.float32)], axis=0)
        self.cache[sample.key] = (x, y)
        return x, y

    def _make_fixed_patches(self) -> list[tuple[int, int, int]]:
        patches: list[tuple[int, int, int]] = []
        for sample_idx, sample in enumerate(self.samples):
            x, _ = self._load_sample(sample)
            _, h, w = x.shape
            ps = min(self.patch_size, h, w)
            coords = [
                (0, 0),
                (0, max(0, w - ps)),
                (max(0, h - ps), 0),
                (max(0, h - ps), max(0, w - ps)),
                (max(0, (h - ps) // 2), max(0, (w - ps) // 2)),
            ]
            for top, left in coords:
                patches.append((sample_idx, top, left))
        return patches

    def _crop(self, x: np.ndarray, y: np.ndarray, top: int, left: int) -> tuple[np.ndarray, np.ndarray]:
        ps = min(self.patch_size, x.shape[1], x.shape[2])
        return x[:, top : top + ps, left : left + ps], y[:, top : top + ps, left : left + ps]

    def _random_patch(self) -> tuple[np.ndarray, np.ndarray]:
        want_foreground = self.rng.random() < self.foreground_sample_prob
        fallback: Optional[tuple[np.ndarray, np.ndarray]] = None
        for _ in range(32):
            sample = self.rng.choice(self.samples)
            x, y = self._load_sample(sample)
            _, h, w = x.shape
            ps = min(self.patch_size, h, w)
            top = self.rng.randint(0, max(0, h - ps))
            left = self.rng.randint(0, max(0, w - ps))
            px, py = self._crop(x, y, top, left)
            is_foreground = py.mean() >= self.min_foreground
            if fallback is None:
                fallback = (px, py)
            if want_foreground and is_foreground:
                return px, py
            if not want_foreground and not is_foreground:
                return px, py
        assert fallback is not None
        return fallback

    def _fixed_patch(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.fixed_patches is not None
        sample_idx, top, left = self.fixed_patches[idx % len(self.fixed_patches)]
        x, y = self._load_sample(self.samples[sample_idx])
        return self._crop(x, y, top, left)

    def _augment(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.rng.random() < 0.5:
            x = x[:, :, ::-1]
            y = y[:, :, ::-1]
        if self.rng.random() < 0.5:
            x = x[:, ::-1, :]
            y = y[:, ::-1, :]
        k = self.rng.randint(0, 3)
        if k:
            x = np.rot90(x, k, axes=(1, 2))
            y = np.rot90(y, k, axes=(1, 2))
        if self.rng.random() < 0.25:
            x = np.clip(x + self.rng.uniform(0.0, 0.015) * np.random.randn(*x.shape), 0.0, 1.0)
        return np.ascontiguousarray(x), np.ascontiguousarray(y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.train:
            x, y = self._random_patch()
            x, y = self._augment(x, y)
        else:
            x, y = self._fixed_patch(idx)
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = (0, 2, 3)
    intersection = torch.sum(pred * target, dim=dims)
    denom = torch.sum(pred + target, dim=dims)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


def channel_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    bce = (bce * weights.view(1, -1, 1, 1)).mean()
    d = dice_loss(pred, target)
    loss = bce + d
    return loss, {"bce": float(bce.detach().cpu()), "dice": float(d.detach().cpu())}


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    weights: torch.Tensor,
) -> tuple[float, dict[str, float]]:
    train = optimizer is not None
    model.train(train)
    total = 0.0
    terms = {"bce": 0.0, "dice": 0.0}
    count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            pred = model(x)
            loss, batch_terms = channel_loss(pred, y, weights)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        bs = x.shape[0]
        total += float(loss.detach().cpu()) * bs
        for key in terms:
            terms[key] += batch_terms[key] * bs
        count += bs
    return total / max(1, count), {key: value / max(1, count) for key, value in terms.items()}


def save_prediction_preview(model: nn.Module, sample: Sample, output_dir: Path, device: torch.device) -> None:
    x = robust_normalize_cyx(read_two_channel_tif(sample.input_path))
    pred = tiled_predict(model, x, device, tile_size=512, overlap=256)
    tifffile.imwrite(str(output_dir / f"{sample.key}_pred_er.tif"), pred[0].astype(np.float32))
    tifffile.imwrite(str(output_dir / f"{sample.key}_pred_lyso.tif"), pred[1].astype(np.float32))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ER/Lyso 2-channel U-Net from pseudo-label masks.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--mask_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--patches_per_epoch", type=int, default=180)
    parser.add_argument("--val_patches", type=int, default=20)
    parser.add_argument("--val_count", type=int, default=1)
    parser.add_argument("--base", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--er_weight", type=float, default=1.0)
    parser.add_argument("--lyso_weight", type=float, default=1.2)
    parser.add_argument("--min_foreground", type=float, default=0.002)
    parser.add_argument(
        "--foreground_sample_prob",
        type=float,
        default=0.65,
        help="Probability of sampling a foreground-rich patch; remaining patches teach clean background.",
    )
    parser.add_argument("--patience", type=int, default=14)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    samples = discover_samples(args.input_dir, args.mask_dir)
    val_count = min(args.val_count, len(samples) - 1)
    train_samples = samples[:-val_count]
    val_samples = samples[-val_count:]
    print(f"Samples: train={len(train_samples)}, val={len(val_samples)}")
    print("Validation samples:", ", ".join(sample.key for sample in val_samples))

    train_ds = PatchDataset(
        train_samples,
        args.patch_size,
        args.patches_per_epoch,
        True,
        args.min_foreground,
        args.foreground_sample_prob,
        args.seed,
    )
    val_ds = PatchDataset(val_samples, args.patch_size, args.val_patches, False, 0.0, 1.0, args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0, pin_memory=device.type == "cuda")

    model = SmallSEUNet(base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    weights = torch.tensor([args.er_weight, args.lyso_weight], dtype=torch.float32, device=device)

    best_val = math.inf
    stale = 0
    history_path = args.output_dir / "loss_history.csv"
    history_path.write_text("epoch,train_loss,val_loss,train_bce,train_dice,val_bce,val_dice,lr\n", encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_terms = run_epoch(model, train_loader, optimizer, device, weights)
        val_loss, val_terms = run_epoch(model, val_loader, None, device, weights)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        with history_path.open("a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{train_loss:.6f},{val_loss:.6f},"
                f"{train_terms['bce']:.6f},{train_terms['dice']:.6f},"
                f"{val_terms['bce']:.6f},{val_terms['dice']:.6f},{lr:.8g}\n"
            )

        improved = val_loss < best_val - 1e-5
        if improved:
            best_val = val_loss
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "best_val_loss": best_val,
                    "args": vars(args),
                },
                args.output_dir / "best_lyso_er_unet.pth",
            )
            for sample in val_samples:
                save_prediction_preview(model, sample, args.output_dir, device)
        else:
            stale += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train={train_loss:.5f} val={val_loss:.5f} "
            f"bce={val_terms['bce']:.5f} dice={val_terms['dice']:.5f} "
            f"lr={lr:.2e} {'*' if improved else ''}"
        )
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}; best val loss={best_val:.6f}")
            break


if __name__ == "__main__":
    main()
