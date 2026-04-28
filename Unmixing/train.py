import argparse
import glob
import os

import matplotlib.pyplot as plt
import torch

from data_loader import OrganelleDataModule
from model import (
    build_training_checkpoint,
    load_model_module,
    load_checkpoint_artifacts,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train or fine-tune the organelle unmixing model.")
    parser.add_argument("--project_root", default=r"G:\OINet", help="Project root directory.")
    parser.add_argument("--data_folder", default=None, help="Dataset folder containing the raw/unmixed CZI files.")
    parser.add_argument("--raw_path", default=None, help="Path to the raw input CZI file.")
    parser.add_argument("--unmixed_path", default=None, help="Path to the unmixed supervision CZI file.")
    parser.add_argument("--checkpoint_dir", default=None, help="Directory for checkpoints and plots.")
    parser.add_argument(
        "--model_variant",
        choices=["baseline", "draft"],
        default="draft",
        help="Select which model code variant to train.",
    )
    parser.add_argument(
        "--from_scratch",
        action="store_true",
        help="Ignore existing model slots and start training from randomly initialized weights.",
    )
    parser.add_argument("--resume_from", default=None, help="Optional checkpoint path to resume or fine-tune from.")
    parser.add_argument("--resume_optimizer", action="store_true", help="Restore optimizer and scheduler state.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size.")
    parser.add_argument("--patch_size", type=int, default=256, help="Random crop size.")
    parser.add_argument(
        "--num_patches_per_timepoint",
        type=int,
        default=10,
        help="Number of random patches sampled from each timepoint.",
    )
    parser.add_argument(
        "--foreground_guided_sampling",
        dest="foreground_guided_sampling",
        action="store_true",
        help="Use weak-supervision foreground to guide patch sampling.",
    )
    parser.add_argument(
        "--no_foreground_guided_sampling",
        dest="foreground_guided_sampling",
        action="store_false",
        help="Disable foreground-guided patch sampling.",
    )
    parser.set_defaults(foreground_guided_sampling=None)
    parser.add_argument(
        "--foreground_sampling_ratio",
        type=float,
        default=0.7,
        help="Fraction of patches that prefer foreground when guided sampling is enabled.",
    )
    parser.add_argument(
        "--foreground_threshold",
        type=float,
        default=0.03,
        help="Foreground threshold applied to weak supervision during guided sampling.",
    )
    parser.add_argument(
        "--weak_supervision_sparsify",
        dest="weak_supervision_sparsify",
        action="store_true",
        help="Sparsify weak-supervision targets before patch sampling and training.",
    )
    parser.add_argument(
        "--no_weak_supervision_sparsify",
        dest="weak_supervision_sparsify",
        action="store_false",
        help="Disable weak-supervision sparsification.",
    )
    parser.set_defaults(weak_supervision_sparsify=None)
    parser.add_argument(
        "--weak_supervision_percentile",
        type=float,
        default=20.0,
        help="Percentile floor subtracted from each organelle weak-supervision channel.",
    )
    parser.add_argument(
        "--weak_supervision_background_clip",
        type=float,
        default=0.01,
        help="Minimum background level removed from each organelle weak-supervision channel.",
    )
    parser.add_argument(
        "--weak_supervision_threshold",
        type=float,
        default=0.015,
        help="Values below this threshold are zeroed after weak-supervision sparsification.",
    )
    parser.add_argument("--random_seed", type=int, default=42, help="Sampling seed for patch generation.")
    parser.add_argument("--normalize_value", type=float, default=3373.0, help="Input normalization divisor.")
    parser.add_argument(
        "--train_timepoint_end",
        type=int,
        default=48,
        help="Training uses timepoints [0, train_timepoint_end). Remaining timepoints are validation.",
    )
    parser.add_argument("--in_channels", type=int, default=28, help="Number of input channels.")
    parser.add_argument("--latent_channels", type=int, default=7, help="Number of latent channels.")
    parser.add_argument("--base_filters", type=int, default=32, help="Base number of convolution filters.")
    parser.add_argument(
        "--norm_type",
        choices=["batch", "group"],
        default="group",
        help="Normalization layer type for the autoencoder.",
    )
    parser.add_argument(
        "--group_norm_groups",
        type=int,
        default=8,
        help="Requested number of groups when --norm_type=group.",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Adam weight decay.")
    parser.add_argument(
        "--grad_clip_norm",
        type=float,
        default=1.0,
        help="Clip gradient norm to this value. Use 0 to disable.",
    )
    parser.add_argument(
        "--scheduler_factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau multiplicative factor. Use 1 to disable scheduling.",
    )
    parser.add_argument(
        "--scheduler_patience",
        type=int,
        default=4,
        help="Epochs without improvement before reducing the learning rate.",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        help="Lower bound for the scheduled learning rate.",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=10,
        help="Epochs without validation improvement before stopping early.",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        type=float,
        default=1e-4,
        help="Required validation-loss improvement to reset early stopping.",
    )
    parser.add_argument(
        "--schedule_mode",
        choices=["stable", "legacy"],
        default="stable",
        help="Loss-weight schedule. 'stable' is recommended for new training.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Training device selection.",
    )
    return parser.parse_args()


def resolve_dataset_paths(project_root, data_folder=None, raw_path=None, unmixed_path=None):
    if raw_path and unmixed_path:
        return raw_path, unmixed_path, data_folder or os.path.dirname(raw_path)

    if data_folder is None:
        dataset_root = os.path.join(project_root, "Dateset")
        subdirs = [path for path in glob.glob(os.path.join(dataset_root, "*")) if os.path.isdir(path)]
        if not subdirs:
            raise FileNotFoundError(f"No dataset folder found under {dataset_root}")
        if len(subdirs) > 1:
            raise FileNotFoundError(
                f"Multiple dataset folders found under {dataset_root}; please pass --data_folder explicitly."
            )
        data_folder = subdirs[0]

    czi_files = sorted(glob.glob(os.path.join(data_folder, "*.czi")))
    if not czi_files:
        raise FileNotFoundError(f"No .czi files found under {data_folder}")

    if raw_path is None:
        raw_keywords = ("原始", "raw")
        raw_candidates = [
            path for path in czi_files if any(keyword.lower() in os.path.basename(path).lower() for keyword in raw_keywords)
        ]
        raw_path = raw_candidates[0] if raw_candidates else czi_files[0]

    if unmixed_path is None:
        unmixed_keywords = ("解混", "unmixed")
        unmixed_candidates = [
            path
            for path in czi_files
            if path != raw_path and any(keyword.lower() in os.path.basename(path).lower() for keyword in unmixed_keywords)
        ]
        if unmixed_candidates:
            unmixed_path = unmixed_candidates[0]
        else:
            fallback = [path for path in czi_files if path != raw_path]
            if not fallback:
                raise FileNotFoundError("Could not infer unmixed supervision file; please pass --unmixed_path.")
            unmixed_path = fallback[0]

    return raw_path, unmixed_path, data_folder


def resolve_device(device_arg):
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        torch.cuda.set_device(0)
        return "cuda:0"
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        return "cuda:0"
    return "cpu"


def move_optimizer_state_to_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def resolve_model_config(args):
    model_config = {
        "in_channels": args.in_channels,
        "latent_channels": args.latent_channels,
        "base_filters": args.base_filters,
        "norm_type": args.norm_type,
        "group_norm_groups": args.group_norm_groups,
    }
    checkpoint_metadata = None

    if args.resume_from:
        _, _, checkpoint_metadata = load_checkpoint_artifacts(
            args.resume_from,
            map_location="cpu",
            model_variant=args.model_variant,
        )
        checkpoint_model_config = checkpoint_metadata.get("model_config", {})
        if checkpoint_model_config:
            model_config.update(checkpoint_model_config)

    return model_config, checkpoint_metadata


def maybe_load_checkpoint(
    model,
    checkpoint_path,
    device,
    optimizer=None,
    scheduler=None,
    resume_optimizer=False,
    model_variant="draft",
):
    if not checkpoint_path:
        return None

    resolved = checkpoint_path
    if not os.path.isabs(resolved):
        resolved = os.path.abspath(resolved)

    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")

    checkpoint, state_dict, metadata = load_checkpoint_artifacts(
        resolved,
        map_location=device,
        model_variant=model_variant,
    )
    model.load_state_dict(state_dict)

    loaded_optimizer = False
    loaded_scheduler = False
    if resume_optimizer and isinstance(checkpoint, dict):
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer is not None and optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            move_optimizer_state_to_device(optimizer, device)
            loaded_optimizer = True

        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler is not None and scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
            loaded_scheduler = True

    return {
        "path": resolved,
        "metadata": metadata,
        "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "loaded_optimizer": loaded_optimizer,
        "loaded_scheduler": loaded_scheduler,
    }


def print_channel_statistics(channel_stats, channel_weights):
    print("\nTarget channel statistics (train split):")
    for idx, (mean_value, nonzero_ratio, weight) in enumerate(
        zip(channel_stats["means"], channel_stats["nonzero_ratios"], channel_weights)
    ):
        print(
            f"  channel {idx}: mean={mean_value:.4f}, "
            f"nonzero_ratio={nonzero_ratio:.4f}, weight={weight:.4f}"
        )


def save_loss_history(history, history_path):
    train_losses = history["train_loss"] if isinstance(history, dict) and "train_loss" in history else history
    val_losses = history.get("val_loss", []) if isinstance(history, dict) else []
    selection_losses = history.get("selection_loss", []) if isinstance(history, dict) else []
    lr_history = history.get("lr_history", []) if isinstance(history, dict) else []

    with open(history_path, "w", encoding="utf-8") as handle:
        for epoch_idx, train_loss in enumerate(train_losses, start=1):
            parts = [f"Epoch {epoch_idx}: train={train_loss:.6f}"]
            if epoch_idx <= len(val_losses):
                parts.append(f"val={val_losses[epoch_idx - 1]:.6f}")
            if epoch_idx <= len(selection_losses):
                parts.append(f"selection={selection_losses[epoch_idx - 1]:.6f}")
            if epoch_idx <= len(lr_history):
                parts.append(f"lr={lr_history[epoch_idx - 1]:.2e}")
            handle.write(", ".join(parts) + "\n")


def save_loss_curve(history, plot_path):
    plt.figure(figsize=(12, 6))
    if isinstance(history, dict) and "train_loss" in history:
        plt.plot(history["train_loss"], linewidth=2, label="Train Loss")
        if "val_loss" in history:
            plt.plot(history["val_loss"], linewidth=2, label="Validation Loss", color="orange")
        if "selection_loss" in history:
            plt.plot(history["selection_loss"], linewidth=2, label="Selection Loss", color="green")
    else:
        plt.plot(history, linewidth=2, label="Train Loss")

    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Training and Validation Loss", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()


def get_model_store_paths(checkpoint_dir, model_variant):
    active_variant = str(model_variant).lower()
    active_model = os.path.join(checkpoint_dir, f"{active_variant}_model.pth")
    return {
        "baseline_model": os.path.join(checkpoint_dir, "baseline_model.pth"),
        "draft_model": os.path.join(checkpoint_dir, "draft_model.pth"),
        "active_model": active_model,
        "active_loss_history": os.path.join(checkpoint_dir, f"{active_variant}_loss_history.txt"),
        "active_loss_curve": os.path.join(checkpoint_dir, f"{active_variant}_loss_curve.png"),
    }


def resolve_resume_path(args, model_store_paths):
    if getattr(args, "from_scratch", False):
        return None

    if args.resume_from:
        return args.resume_from

    if os.path.exists(model_store_paths["active_model"]):
        return model_store_paths["active_model"]

    if args.model_variant == "draft" and os.path.exists(model_store_paths["baseline_model"]):
        return model_store_paths["baseline_model"]
    return None


def run_inference_preview(model, val_loader, device):
    print("\n" + "=" * 60)
    print("Running inference preview...")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        x_sample, _ = next(iter(val_loader))
        x_sample = x_sample.to(device)
        x_reconstructed, z_latent = model(x_sample)

    print(f"Input shape: {x_sample.shape}")
    print(f"Latent shape: {z_latent.shape}")
    print(f"Reconstruction shape: {x_reconstructed.shape}")
    print(f"Input range: [{x_sample.min():.4f}, {x_sample.max():.4f}]")
    print(f"Latent range: [{z_latent.min():.4f}, {z_latent.max():.4f}]")
    print(f"Reconstruction range: [{x_reconstructed.min():.4f}, {x_reconstructed.max():.4f}]")


def main():
    args = parse_args()
    model_module = load_model_module(args.model_variant)

    checkpoint_dir = args.checkpoint_dir or os.path.join(args.project_root, "Unmixing", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    model_store_paths = get_model_store_paths(checkpoint_dir, args.model_variant)
    resolved_resume_path = resolve_resume_path(args, model_store_paths)

    original_resume_from = args.resume_from
    args.resume_from = resolved_resume_path
    model_config, resume_metadata = resolve_model_config(args)
    args.resume_from = original_resume_from

    raw_path, unmixed_path, data_folder = resolve_dataset_paths(
        args.project_root,
        data_folder=args.data_folder,
        raw_path=args.raw_path,
        unmixed_path=args.unmixed_path,
    )

    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    print("\n" + "=" * 60)
    print("Loading dataset...")
    print("=" * 60)
    print(f"Dataset folder: {data_folder}")
    print(f"Raw input: {raw_path}")
    print(f"Weak supervision: {unmixed_path}")

    foreground_guided_sampling = args.foreground_guided_sampling
    if foreground_guided_sampling is None:
        foreground_guided_sampling = args.model_variant == "draft"

    weak_supervision_sparsify = args.weak_supervision_sparsify
    if weak_supervision_sparsify is None:
        weak_supervision_sparsify = args.model_variant == "draft"

    data_module = OrganelleDataModule(
        raw_path=raw_path,
        unmixed_path=unmixed_path,
        batch_size=args.batch_size,
        num_workers=0,
        patch_size=args.patch_size,
        num_patches_per_timepoint=args.num_patches_per_timepoint,
        normalize_value=args.normalize_value,
        train_timepoint_end=args.train_timepoint_end,
        foreground_guided_sampling=foreground_guided_sampling,
        foreground_sampling_ratio=args.foreground_sampling_ratio,
        foreground_threshold=args.foreground_threshold,
        random_seed=args.random_seed,
        weak_supervision_sparsify=weak_supervision_sparsify,
        weak_supervision_percentile=args.weak_supervision_percentile,
        weak_supervision_background_clip=args.weak_supervision_background_clip,
        weak_supervision_threshold=args.weak_supervision_threshold,
    )

    train_loader = data_module.get_train_loader(shuffle=True)
    val_loader = data_module.get_val_loader()
    channel_stats = data_module.get_target_channel_statistics(split="train")
    channel_weights = data_module.get_channel_weights(split="train")

    print(f"\nTrain samples: {len(data_module.train_dataset)}")
    print(f"Validation samples: {len(data_module.val_dataset)}")

    print("\n" + "=" * 60)
    print("Initializing model...")
    print("=" * 60)
    print_channel_statistics(channel_stats, channel_weights)
    print("\nResolved model config:")
    for key, value in model_config.items():
        print(f"  {key}: {value}")
    if resume_metadata and resume_metadata.get("model_config"):
        print("Checkpoint model config was detected and applied.")

    model = model_module.OrganelleAutoencoder(**model_config).to(device)
    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.scheduler_factor < 1.0 and args.scheduler_patience > 0:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            min_lr=args.min_lr,
        )

    resume_info = maybe_load_checkpoint(
        model,
        resolved_resume_path,
        device,
        optimizer=optimizer,
        scheduler=scheduler,
        resume_optimizer=args.resume_optimizer,
        model_variant=args.model_variant,
    )
    if resume_info:
        print(f"\nResumed from: {resume_info['path']}")
        if resume_info.get("epoch") is not None:
            print(f"  checkpoint epoch: {resume_info['epoch']}")
        if resume_info["loaded_optimizer"]:
            print("  optimizer state restored")
        if resume_info["loaded_scheduler"]:
            print("  scheduler state restored")

    training_config = vars(args).copy()
    training_config["model_slot"] = args.model_variant
    training_config["foreground_guided_sampling_enabled"] = foreground_guided_sampling
    training_config["weak_supervision_sparsify_enabled"] = weak_supervision_sparsify
    training_config["resolved_foreground_sampling_ratio"] = args.foreground_sampling_ratio
    training_config["resolved_foreground_threshold"] = args.foreground_threshold
    training_config["resolved_weak_supervision_percentile"] = args.weak_supervision_percentile
    training_config["resolved_weak_supervision_background_clip"] = args.weak_supervision_background_clip
    training_config["resolved_weak_supervision_threshold"] = args.weak_supervision_threshold
    training_config["resolved_weak_supervision_channel_rules"] = getattr(
        data_module.full_dataset,
        "weak_supervision_channel_rules",
        [],
    )
    training_config["resolved_resume_path"] = resolved_resume_path
    training_config["resolved_model_config"] = model.get_config()
    training_config["resolved_raw_path"] = raw_path
    training_config["resolved_unmixed_path"] = unmixed_path
    training_config["resolved_data_folder"] = data_folder

    trainer = model_module.OrganelleAutoencoderTrainer(
        model,
        optimizer,
        device=device,
        channel_weights=channel_weights,
        scheduler=scheduler,
        grad_clip_norm=args.grad_clip_norm if args.grad_clip_norm > 0 else None,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        schedule_mode=args.schedule_mode,
        training_config=training_config,
    )

    print("\n" + "=" * 60)
    print(f"Starting training ({args.epochs} epochs)...")
    print("=" * 60)
    print(f"Model variant: {args.model_variant}")
    print(f"Training mode: {'from scratch' if args.from_scratch else 'resume/fine-tune'}")
    print(f"Model store dir: {checkpoint_dir}")
    print(f"Baseline model: {model_store_paths['baseline_model']}")
    print(f"Draft model: {model_store_paths['draft_model']}")
    print(f"Batch size: {args.batch_size}")
    print(f"Patch size: {args.patch_size}x{args.patch_size}")
    print(f"Foreground-guided sampling: {foreground_guided_sampling}")
    if foreground_guided_sampling:
        print(f"Foreground sampling ratio: {args.foreground_sampling_ratio}")
        print(f"Foreground threshold: {args.foreground_threshold}")
    print(f"Weak-supervision sparsify: {weak_supervision_sparsify}")
    if weak_supervision_sparsify:
        print("Weak-supervision channel rules:")
        for rule in getattr(data_module.full_dataset, "weak_supervision_channel_rules", []):
            print(
                "  "
                f"{rule['name']}: "
                f"percentile={rule['percentile']}, "
                f"background_clip={rule['background_clip']}, "
                f"threshold={rule['threshold']}"
            )
    print(f"Learning rate: {args.lr}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Gradient clip norm: {args.grad_clip_norm}")
    print(f"Schedule mode: {args.schedule_mode}")
    if scheduler is not None:
        print(
            f"Scheduler: ReduceLROnPlateau(factor={args.scheduler_factor}, "
            f"patience={args.scheduler_patience}, min_lr={args.min_lr})"
        )
    else:
        print("Scheduler: disabled")
    print(
        f"Early stopping: patience={args.early_stopping_patience}, "
        f"min_delta={args.early_stopping_min_delta}"
    )
    print(f"Device: {device}")
    if resume_info:
        print(f"Resume checkpoint: {resume_info['path']}")
    elif resolved_resume_path:
        print(f"Resume checkpoint: {resolved_resume_path}")
    else:
        print("Resume checkpoint: none (train from scratch)")
    print("=" * 60 + "\n")

    try:
        history = trainer.train(train_loader, val_loader, args.epochs, checkpoint_dir)
    except Exception as exc:
        print(f"Training failed: {exc}")
        import traceback

        traceback.print_exc()
        return

    print("\n" + "=" * 60)
    print("Saving model artifacts...")
    print("=" * 60)

    best_model_path = history.get("best_model_path") if isinstance(history, dict) else None
    if best_model_path and os.path.exists(best_model_path):
        _, best_state_dict, _ = load_checkpoint_artifacts(
            best_model_path,
            map_location=device,
            model_variant=args.model_variant,
        )
        model.load_state_dict(best_state_dict)
        print(f"Switched back to {args.model_variant} model weights: {best_model_path}")
        if "best_selection_loss" in history:
            print(f"  best selection loss: {history['best_selection_loss']:.6f}")
        if "best_val_loss" in history:
            print(f"  best val loss: {history['best_val_loss']:.6f}")
        if "best_epoch" in history:
            print(f"  best epoch: {history['best_epoch']}")
    else:
        best_model_path = model_store_paths["active_model"]
        checkpoint_payload = build_training_checkpoint(
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=history.get("epochs_ran") if isinstance(history, dict) else None,
            history=history if isinstance(history, dict) else None,
            training_config=training_config,
            model_variant=args.model_variant,
        )
        torch.save(checkpoint_payload, best_model_path)
        print(f"No improved {args.model_variant} checkpoint was found; saved current weights to: {best_model_path}")

    if history.get("early_stopped"):
        print(f"Early stopping activated after {history.get('epochs_ran')} epochs.")

    history_path = model_store_paths["active_loss_history"]
    save_loss_history(history, history_path)
    print(f"Saved loss history: {history_path}")

    print("\n" + "=" * 60)
    print("Plotting loss curve...")
    print("=" * 60)

    plot_path = model_store_paths["active_loss_curve"]
    save_loss_curve(history, plot_path)
    print(f"Saved loss curve: {plot_path}")

    run_inference_preview(model, val_loader, device)


if __name__ == "__main__":
    main()
