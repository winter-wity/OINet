import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch

from train_two_channel_unet import SmallSEUNet, read_two_channel_tif, robust_normalize_cyx, tiled_predict


def load_model(checkpoint_path: Path, device: torch.device) -> SmallSEUNet:
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    args = checkpoint.get("args", {})
    base = int(args.get("base", 24))
    model = SmallSEUNet(base=base).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  epoch={checkpoint.get('epoch')}, best_val_loss={checkpoint.get('best_val_loss')}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run trained ER/Lyso U-Net on 2-channel TIFF images.")
    parser.add_argument("--input_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint, device)

    input_paths = sorted(args.input_dir.glob("*.tif"))
    if not input_paths:
        raise RuntimeError(f"No input tif files found in {args.input_dir}")

    for input_path in input_paths:
        key = input_path.stem
        x = robust_normalize_cyx(read_two_channel_tif(input_path))
        pred = tiled_predict(model, x, device, tile_size=args.tile_size, overlap=args.overlap)
        pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
        tifffile.imwrite(str(args.output_dir / f"{key}_er_unet.tif"), pred[0])
        tifffile.imwrite(str(args.output_dir / f"{key}_lyso_unet.tif"), pred[1])
        print(f"Saved: {key}_er_unet.tif, {key}_lyso_unet.tif")

    print(f"Done. Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
