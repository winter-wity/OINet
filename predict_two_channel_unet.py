import argparse
import re
from pathlib import Path

import numpy as np
import tifffile
import torch

from train_two_channel_unet import SmallSEUNet, read_two_channel_tif, robust_normalize_cyx, tiled_predict


SAMPLE_RE = re.compile(r"^COS7_LYSO_MITO_(\d+)H_(\d+)\.tif$", re.IGNORECASE)


def sample_key(path: Path) -> str:
    match = SAMPLE_RE.match(path.name)
    if not match:
        raise ValueError(f"Input filename does not match COS7_LYSO_MITO_*H_*.tif: {path.name}")
    hour, idx = match.groups()
    return f"cos7{hour}h{idx}"


def load_model(checkpoint_path: Path, device: torch.device) -> SmallSEUNet:
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    args = checkpoint.get("args", {})
    base = int(args.get("base", 32))
    model = SmallSEUNet(base=base).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  epoch={checkpoint.get('epoch')}, best_val_loss={checkpoint.get('best_val_loss')}")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Run trained 2-channel SE U-Net on COS7 tif images.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint, device)

    input_paths = sorted(p for p in args.input_dir.glob("*.tif") if SAMPLE_RE.match(p.name))
    if not input_paths:
        raise RuntimeError(f"No COS7 input tif files found in {args.input_dir}")

    for input_path in input_paths:
        key = sample_key(input_path)
        x = robust_normalize_cyx(read_two_channel_tif(input_path))
        pred = tiled_predict(model, x, device, tile_size=args.tile_size, overlap=args.overlap)
        pred = np.clip(pred, 0.0, 1.0).astype(np.float32)

        tifffile.imwrite(str(args.output_dir / f"{key}lyso_unet.tif"), pred[0])
        tifffile.imwrite(str(args.output_dir / f"{key}mito_unet.tif"), pred[1])
        tifffile.imwrite(str(args.output_dir / f"{key}unet_stack_cyx.tif"), pred)
        print(f"Saved: {key} lyso/mito/stack")

    print(f"Done. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
