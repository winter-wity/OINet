import argparse
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


SAMPLE_RE = re.compile(r"^COS7_LYSO_MITO_(\d+)H_(\d+)\.tif$", re.IGNORECASE)


def read_two_channel_tif(path: Path) -> np.ndarray:
    arr = tifffile.imread(str(path)).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 2-channel 2D tif, got shape {arr.shape}: {path}")
    if arr.shape[0] == 2:
        cyx = arr
    elif arr.shape[-1] == 2:
        cyx = np.moveaxis(arr, -1, 0)
    else:
        raise ValueError(f"Cannot infer channel axis from shape {arr.shape}: {path}")
    return cyx


def robust_normalize_cyx(arr: np.ndarray, low: float = 0.5, high: float = 99.8) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[0]):
        x = arr[c].astype(np.float32)
        if np.nanmin(x) >= -1e-6 and np.nanmax(x) <= 1.5:
            out[c] = np.clip(x, 0.0, 1.0)
            continue
        lo = np.percentile(x, low)
        hi = np.percentile(x, high)
        if hi <= lo:
            out[c] = np.zeros_like(x, dtype=np.float32)
        else:
            out[c] = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return out


def sample_key_from_input(path: Path) -> str:
    match = SAMPLE_RE.match(path.name)
    if not match:
        raise ValueError(f"Input filename does not match COS7_LYSO_MITO_*H_*.tif: {path.name}")
    hour, idx = match.groups()
    return f"cos7{hour}h{idx}"


@dataclass(frozen=True)
class Sample:
    key: str
    input_path: Path
    lyso_path: Path
    mito_path: Path


def discover_samples(input_dir: Path, target_dir: Path) -> list[Sample]:
    samples = []
    for input_path in sorted(input_dir.glob("*.tif")):
        if not SAMPLE_RE.match(input_path.name):
            continue
        key = sample_key_from_input(input_path)
        lyso = target_dir / f"{key}lyso.tif"
        mito = target_dir / f"{key}mito.tif"
        if lyso.exists() and mito.exists():
            samples.append(Sample(key, input_path, lyso, mito))
        else:
            missing = [str(p) for p in (lyso, mito) if not p.exists()]
            raise FileNotFoundError(f"Missing pseudo labels for {input_path.name}: {missing}")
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
        seed: int = 123,
    ):
        self.samples = samples
        self.patch_size = patch_size
        self.patches_per_epoch = patches_per_epoch
        self.train = train
        self.rng = random.Random(seed)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.fixed_patches = self._make_fixed_patches() if not train else None

    def __len__(self) -> int:
        return self.patches_per_epoch

    def _load_sample(self, sample: Sample) -> tuple[np.ndarray, np.ndarray]:
        if sample.key in self.cache:
            return self.cache[sample.key]
        x = robust_normalize_cyx(read_two_channel_tif(sample.input_path))
        y_lyso = robust_normalize_cyx(tifffile.imread(str(sample.lyso_path))[None, ...].astype(np.float32))[0]
        y_mito = robust_normalize_cyx(tifffile.imread(str(sample.mito_path))[None, ...].astype(np.float32))[0]
        y = np.stack([y_lyso, y_mito], axis=0).astype(np.float32)
        self.cache[sample.key] = (x, y)
        return x, y

    def _make_fixed_patches(self) -> list[tuple[int, int, int]]:
        patches = []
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

    def _random_patch(self) -> tuple[np.ndarray, np.ndarray]:
        sample = self.rng.choice(self.samples)
        x, y = self._load_sample(sample)
        _, h, w = x.shape
        ps = min(self.patch_size, h, w)
        top = self.rng.randint(0, max(0, h - ps))
        left = self.rng.randint(0, max(0, w - ps))
        return x[:, top : top + ps, left : left + ps], y[:, top : top + ps, left : left + ps]

    def _fixed_patch(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.fixed_patches is not None
        sample_idx, top, left = self.fixed_patches[idx % len(self.fixed_patches)]
        x, y = self._load_sample(self.samples[sample_idx])
        ps = min(self.patch_size, x.shape[1], x.shape[2])
        return x[:, top : top + ps, left : left + ps], y[:, top : top + ps, left : left + ps]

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
        return np.ascontiguousarray(x), np.ascontiguousarray(y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.train:
            x, y = self._random_patch()
            x, y = self._augment(x, y)
        else:
            x, y = self._fixed_patch(idx)
        return torch.from_numpy(x), torch.from_numpy(y)


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.SiLU(inplace=True),
        )
        self.se = SqueezeExcite(out_ch) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.conv(x))


class SmallSEUNet(nn.Module):
    def __init__(self, in_channels: int = 2, out_channels: int = 2, base: int = 32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.bottleneck = ConvBlock(base * 4, base * 6)

        self.up3 = nn.ConvTranspose2d(base * 6, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return torch.sigmoid(self.out(d1))


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target).pow(2) + eps * eps).mean()


def masked_charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    eps: float = 1e-3,
) -> torch.Tensor:
    diff = torch.sqrt((pred - target).pow(2) + eps * eps)
    mask = (target > threshold).to(diff.dtype)
    return (diff * mask).sum() / mask.sum().clamp_min(1.0)


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    padding = window_size // 2
    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=padding)
    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x = F.avg_pool2d(pred * pred, window_size, stride=1, padding=padding) - mu_x2
    sigma_y = F.avg_pool2d(target * target, window_size, stride=1, padding=padding) - mu_y2
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=padding) - mu_xy
    ssim = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2) + 1e-8)
    return (1.0 - ssim.clamp(0.0, 1.0)).mean()


def sobel_gradient(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    c = x.shape[1]
    gx = F.conv2d(x, kernel_x.repeat(c, 1, 1, 1), padding=1, groups=c)
    gy = F.conv2d(x, kernel_y.repeat(c, 1, 1, 1), padding=1, groups=c)
    return gx, gy


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pgx, pgy = sobel_gradient(pred)
    tgx, tgy = sobel_gradient(target)
    return F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)


def background_suppression_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.03,
) -> torch.Tensor:
    bg_mask = (target < threshold).to(pred.dtype)
    denom = bg_mask.sum().clamp_min(1.0)
    return (pred * bg_mask).sum() / denom


def total_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    grad_weight: float,
    bg_weight: float,
    bg_threshold: float,
    masked_lyso_weight: float,
    lyso_mask_threshold: float,
    ssim_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    if masked_lyso_weight > 0:
        l_lyso = masked_charbonnier_loss(
            pred[:, 0:1],
            target[:, 0:1],
            threshold=lyso_mask_threshold,
        )
        l_mito = charbonnier_loss(pred[:, 1:2], target[:, 1:2])
        l_char = masked_lyso_weight * l_lyso + l_mito
    else:
        l_char = charbonnier_loss(pred, target)
    l_grad = gradient_loss(pred, target)
    l_bg = background_suppression_loss(pred, target, threshold=bg_threshold)
    l_ssim = ssim_loss(pred, target)
    loss = l_char + grad_weight * l_grad + bg_weight * l_bg + ssim_weight * l_ssim
    return loss, {
        "char": float(l_char.detach().cpu()),
        "grad": float(l_grad.detach().cpu()),
        "bg": float(l_bg.detach().cpu()),
        "ssim": float(l_ssim.detach().cpu()),
    }


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    grad_weight: float,
    bg_weight: float,
    bg_threshold: float,
    masked_lyso_weight: float,
    lyso_mask_threshold: float,
    ssim_weight: float,
    train: bool,
) -> tuple[float, dict[str, float]]:
    model.train(train)
    total = 0.0
    terms = {"char": 0.0, "grad": 0.0, "bg": 0.0, "ssim": 0.0}
    count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            pred = model(x)
            loss, batch_terms = total_loss(
                pred,
                y,
                grad_weight,
                bg_weight,
                bg_threshold,
                masked_lyso_weight,
                lyso_mask_threshold,
                ssim_weight,
            )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        bs = x.shape[0]
        total += float(loss.detach().cpu()) * bs
        for k in terms:
            terms[k] += batch_terms[k] * bs
        count += bs
    return total / max(1, count), {k: v / max(1, count) for k, v in terms.items()}


def tiled_predict(
    model: nn.Module,
    x: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 64,
) -> np.ndarray:
    _, h, w = x.shape
    pred_sum = np.zeros((2, h, w), dtype=np.float32)
    weight_sum = np.zeros((1, h, w), dtype=np.float32)
    stride = max(1, tile_size - overlap)
    y_starts = list(range(0, max(1, h - tile_size + 1), stride))
    x_starts = list(range(0, max(1, w - tile_size + 1), stride))
    if y_starts[-1] != max(0, h - tile_size):
        y_starts.append(max(0, h - tile_size))
    if x_starts[-1] != max(0, w - tile_size):
        x_starts.append(max(0, w - tile_size))

    def _blend_window(height: int, width: int) -> np.ndarray:
        wy = np.hanning(height) if height > 1 else np.ones(1, dtype=np.float32)
        wx = np.hanning(width) if width > 1 else np.ones(1, dtype=np.float32)
        window = np.outer(wy, wx).astype(np.float32)
        # Keep tile borders from becoming zero-weight when an edge has no neighbor.
        return np.maximum(window, 0.05)[None, ...]

    model.eval()
    with torch.no_grad():
        for top in y_starts:
            for left in x_starts:
                patch = x[:, top : top + tile_size, left : left + tile_size]
                inp = torch.from_numpy(patch[None]).to(device)
                out = model(inp).squeeze(0).cpu().numpy().astype(np.float32)
                ph, pw = patch.shape[1:]
                weight = _blend_window(ph, pw)
                pred_sum[:, top : top + ph, left : left + pw] += out[:, :ph, :pw] * weight
                weight_sum[:, top : top + ph, left : left + pw] += weight
    return pred_sum / np.maximum(weight_sum, 1e-6)


def save_prediction_preview(model: nn.Module, sample: Sample, output_dir: Path, device: torch.device) -> None:
    x = robust_normalize_cyx(read_two_channel_tif(sample.input_path))
    pred = tiled_predict(model, x, device)
    tifffile.imwrite(str(output_dir / f"{sample.key}_pred_lyso.tif"), pred[0])
    tifffile.imwrite(str(output_dir / f"{sample.key}_pred_mito.tif"), pred[1])


def parse_args():
    parser = argparse.ArgumentParser(description="Train a small SE U-Net for 2-channel COS7 pseudo-label enhancement.")
    parser.add_argument("--input_dir", required=True, type=Path, help="Folder with original COS7_LYSO_MITO_* tif files.")
    parser.add_argument("--target_dir", required=True, type=Path, help="Folder with cos7*h*lyso/mito pseudo-label tif files.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Folder for checkpoints and validation predictions.")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patches_per_epoch", type=int, default=240)
    parser.add_argument("--val_patches", type=int, default=20)
    parser.add_argument("--val_count", type=int, default=2)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_weight", type=float, default=0.08)
    parser.add_argument("--bg_weight", type=float, default=0.03)
    parser.add_argument("--bg_threshold", type=float, default=0.03)
    parser.add_argument("--masked_lyso_weight", type=float, default=0.0)
    parser.add_argument("--lyso_mask_threshold", type=float, default=0.05)
    parser.add_argument("--ssim_weight", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples = discover_samples(args.input_dir, args.target_dir)
    train_samples = samples[:-args.val_count]
    val_samples = samples[-args.val_count:]
    print(f"Samples: train={len(train_samples)}, val={len(val_samples)}")
    print("Validation samples:", ", ".join(s.key for s in val_samples))

    train_ds = PatchDataset(train_samples, args.patch_size, args.patches_per_epoch, train=True, seed=args.seed)
    val_ds = PatchDataset(val_samples, args.patch_size, args.val_patches, train=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    model = SmallSEUNet(base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    best_val = math.inf
    stale = 0
    history_path = args.output_dir / "loss_history.csv"
    history_path.write_text(
        "epoch,train_loss,val_loss,train_char,train_grad,train_bg,train_ssim,val_char,val_grad,val_bg,val_ssim,lr\n",
        encoding="utf-8",
    )

    for epoch in range(1, args.epochs + 1):
        train_loss, train_terms = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.grad_weight,
            args.bg_weight,
            args.bg_threshold,
            args.masked_lyso_weight,
            args.lyso_mask_threshold,
            args.ssim_weight,
            train=True,
        )
        val_loss, val_terms = run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            args.grad_weight,
            args.bg_weight,
            args.bg_threshold,
            args.masked_lyso_weight,
            args.lyso_mask_threshold,
            args.ssim_weight,
            train=False,
        )
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        line = (
            f"{epoch},{train_loss:.6f},{val_loss:.6f},"
            f"{train_terms['char']:.6f},{train_terms['grad']:.6f},{train_terms['bg']:.6f},{train_terms['ssim']:.6f},"
            f"{val_terms['char']:.6f},{val_terms['grad']:.6f},{val_terms['bg']:.6f},{val_terms['ssim']:.6f},{lr:.8g}\n"
        )
        with history_path.open("a", encoding="utf-8") as f:
            f.write(line)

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
                args.output_dir / "best_two_channel_unet.pth",
            )
            for sample in val_samples:
                save_prediction_preview(model, sample, args.output_dir, device)
        else:
            stale += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train={train_loss:.5f} val={val_loss:.5f} "
            f"char={val_terms['char']:.5f} grad={val_terms['grad']:.5f} bg={val_terms['bg']:.5f} ssim={val_terms['ssim']:.5f} "
            f"lr={lr:.2e} {'*' if improved else ''}"
        )

        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}; best val loss={best_val:.6f}")
            break


if __name__ == "__main__":
    main()
