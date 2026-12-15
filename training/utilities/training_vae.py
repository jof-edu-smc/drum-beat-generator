import os
import time
from pathlib import Path
from typing import Any

import torch # type: ignore
import torch.nn.functional as F # type: ignore
import wandb


class VAEOpt:
    """Configuration options for standalone drumbeat VAE training."""
    metadata_path: Path
    checkpoint_dir: Path
    genre: str = "all"
    epochs: int = 50
    batch_size: int = 32
    diff: float = 1.0  # FiLM modulation scale factor
    learning_rate: float = 2e-4
    latent_dim: int = 100
    beta: float = 0.05  # Target KL weight after warmup
    kl_warmup_epochs: int = 12  # Epochs to ramp beta from 0 -> opt.beta
    pos_weight_boost: float = 2.0  # Extra weight on active drum hits (>0) to prevent blank bars
    cond_dropout: float = 0.2  # Probability of zeroing previous-bar conditioning
    min_pitch: int = 22
    max_pitch: int = 59
    w: int = 16
    pin_memory: bool = False
    num_workers: int = 4
    fine_tuned: bool = False
    bucket_name_model_weights: str = "your-default-model-weights-bucket"
    bucket_name_training_data: str = "your-default-training-data-bucket"
    dev: bool = True
    local_checkpoint_dir: str = "/tmp"
    wandb_mode: str = "offline"
    dataset: str = "insert-dataset-name-here"

def vae_loss(
    recon_bar: torch.Tensor,
    real_bar: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    pos_weight_boost: float = 2.0,
    outputs_logits: bool = False,
):
    """
    Computes batch-mean reconstruction loss + KL divergence.
    Expects recon_bar and real_bar of shape [B, 1, P, W].
    """
    bsz = real_bar.size(0)

    if outputs_logits:
        per_elem = F.binary_cross_entropy_with_logits(recon_bar, real_bar, reduction="none")
    else:
        recon_clamped = recon_bar.clamp(1e-6, 1.0 - 1e-6)
        per_elem = F.binary_cross_entropy(recon_clamped, real_bar, reduction="none")

    if pos_weight_boost > 1.0:
        active_mask = (real_bar > 0.0).to(dtype=per_elem.dtype)
        weights = 1.0 + (pos_weight_boost - 1.0) * active_mask
        per_elem = per_elem * weights

    # Mean over pitch & time steps per sample, then mean over batch
    recon_loss = per_elem.view(bsz, -1).mean(dim=1).mean()

    # KL divergence per sample, averaged over batch
    kl_per_sample = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    kl_loss = kl_per_sample.mean()

    # Normalized per latent dimension for scale-invariant monitoring
    kl_per_dim = kl_loss / max(1, mu.size(1))
    total_loss = recon_loss + (beta * kl_per_dim)

    return total_loss, recon_loss, kl_loss, kl_per_dim


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    if deterministic:
        return mu
    logvar_clamped = logvar.clamp(-10.0, 10.0)
    std = torch.exp(0.5 * logvar_clamped)
    eps = torch.randn_like(std)
    return mu + eps * std


def to_conditioner_input(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim == 4:
        if x.shape[1] == 1:
            return x
        if x.shape[1] == 16 and x.shape[-2:] == (128, 16):
            return x[:, -1, :, :].unsqueeze(1)
    raise ValueError(f"Unexpected conditioner input shape: {x.shape}")


def _build_conditioning(
    bar_batch: torch.Tensor,
    genres: Any,
    previous_bars: dict[Any, torch.Tensor],
    pitch_slice: slice,
    device: torch.device,
    dropout_prob: float = 0.0,
):
    real_bar = bar_batch.to(device=device, dtype=torch.float32)
    condition_bar = torch.zeros_like(real_bar)

    for index, genre in enumerate(genres):
        if genre in previous_bars:
            condition_bar[index] = previous_bars[genre]

    for index, genre in enumerate(genres):
        previous_bars[genre] = real_bar[index].detach()

    if dropout_prob > 0.0 and torch.rand(1).item() < dropout_prob:
        condition_bar = torch.zeros_like(condition_bar)

    conditioned_bar = to_conditioner_input(condition_bar)
    bsz = real_bar.size(0)
    chord_condition = torch.zeros(bsz, 13, device=device, dtype=torch.float32)

    real_bar = real_bar[:, :, pitch_slice, :]
    conditioned_bar = conditioned_bar[:, :, pitch_slice, :]
    return real_bar, conditioned_bar, chord_condition


def train_vae(
    model,
    train_dataloader,
    val_dataloader,
    optimizer,
    opt,
    device,
):
    if len(train_dataloader) == 0:
        raise ValueError("Training dataloader is empty; no training batches were produced.")
    if len(val_dataloader) == 0:
        raise ValueError("Validation dataloader is empty; no validation batches were produced.")

    checkpoint_dir = getattr(opt, "checkpoint_dir", Path(getattr(opt, "local_checkpoint_dir", "/tmp")) / "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoints: list[str] = []
    best_val_loss = float("inf")
    train_start_time = time.time()
    pitch_slice = slice(opt.min_pitch, opt.max_pitch + 1)

    wandb_init = getattr(wandb, "init", None)
    if not callable(wandb_init):
        raise RuntimeError("The installed wandb package does not provide wandb.init().")

    run: Any = wandb_init(
        entity="jof3",
        project="drumbeat-generator",
        mode=getattr(opt, "wandb_mode", "offline"),
        config={
            "model_family": "Standalone VAE",
            "learning_rate": opt.learning_rate,
            "diff": getattr(opt, "diff", 1.0),
            "beta": getattr(opt, "beta", 0.05),
            "kl_warmup_epochs": getattr(opt, "kl_warmup_epochs", 12),
            "pos_weight_boost": getattr(opt, "pos_weight_boost", 2.0),
            "cond_dropout": getattr(opt, "cond_dropout", 0.2),
            "latent_dim": opt.latent_dim,
            "epochs": opt.epochs,
            "batch_size": opt.batch_size,
            "min_pitch": opt.min_pitch,
            "max_pitch": opt.max_pitch,
            "w": opt.w,
            "dataset": getattr(opt, "dataset", "Apple"),
            "genre": opt.genre,
            "num_workers": getattr(opt, "num_workers", 4),
            "pin_memory": getattr(opt, "pin_memory", False),
        },
    )

    print(
        f"Starting standalone VAE training on {device} for genre '{opt.genre}' "
        f"with {opt.epochs} epochs, batch size {opt.batch_size}, lr={opt.learning_rate}, latent_dim={opt.latent_dim}."
    )

    for epoch_num in range(opt.epochs):
        model.train()

        warmup_epochs = max(1, getattr(opt, "kl_warmup_epochs", 12))
        target_beta = getattr(opt, "beta", 0.05)
        current_beta = target_beta * min(1.0, (epoch_num + 1) / warmup_epochs)

        previous_bars: dict[Any, torch.Tensor] = {}
        tr_total = 0.0
        tr_recon = 0.0
        tr_kl = 0.0
        tr_kl_dim = 0.0
        tr_latent_std = 0.0
        tr_steps = 0

        for item in train_dataloader:
            real_bar, conditioned_bar, chord_condition = _build_conditioning(
                item["bar"],
                item["genre"],
                previous_bars,
                pitch_slice,
                device=device,
                dropout_prob=getattr(opt, "cond_dropout", 0.2),
            )

            optimizer.zero_grad()

            output = model(
                real_bar,
                conditioned_bar=conditioned_bar,
                chords=chord_condition,
            )

            total_loss, recon_loss, kl_loss, kl_per_dim = vae_loss(
                recon_bar=output.logits,
                real_bar=real_bar,
                mu=output.mu,
                logvar=output.logvar,
                beta=current_beta,
                pos_weight_boost=getattr(opt, "pos_weight_boost", 2.0),
                outputs_logits=True,
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            with torch.no_grad():
                latent_std = torch.exp(0.5 * output.logvar.clamp(-10.0, 10.0)).mean().item()

            tr_total += total_loss.item()
            tr_recon += recon_loss.item()
            tr_kl += kl_loss.item()
            tr_kl_dim += kl_per_dim.item()
            tr_latent_std += latent_std
            tr_steps += 1

        denom = max(1, tr_steps)
        tr_total /= denom
        tr_recon /= denom
        tr_kl /= denom
        tr_kl_dim /= denom
        tr_latent_std /= denom

        # --- Validation ---
        model.eval()

        val_previous_bars: dict[Any, torch.Tensor] = {}
        val_total = 0.0
        val_recon = 0.0
        val_kl = 0.0
        val_steps = 0

        with torch.no_grad():
            for val_item in val_dataloader:
                val_real_bar, val_conditioned_bar, val_chord = _build_conditioning(
                    val_item["bar"],
                    val_item["genre"],
                    val_previous_bars,
                    pitch_slice,
                    device=device,
                    dropout_prob=0.0,
                )

                val_output = model(
                    val_real_bar,
                    conditioned_bar=val_conditioned_bar,
                    chords=val_chord,
                    deterministic=True,
                )

                v_loss, v_rec_loss, v_kl_loss, _ = vae_loss(
                    recon_bar=val_output.logits,
                    real_bar=val_real_bar,
                    mu=val_output.mu,
                    logvar=val_output.logvar,
                    beta=current_beta,
                    pos_weight_boost=getattr(opt, "pos_weight_boost", 2.0),
                    outputs_logits=True,
                )

                val_total += v_loss.item()
                val_recon += v_rec_loss.item()
                val_kl += v_kl_loss.item()
                val_steps += 1

        val_denom = max(1, val_steps)
        val_total /= val_denom
        val_recon /= val_denom
        val_kl /= val_denom

        print(
            f"Epoch {epoch_num + 1}/{opt.epochs} (beta={current_beta:.4f}) | "
            f"Train Total: {tr_total:.4f}, Recon: {tr_recon:.4f}, KL: {tr_kl:.4f}, z_std: {tr_latent_std:.3f} | "
            f"Val Total: {val_total:.4f}, Recon: {val_recon:.4f}, KL: {val_kl:.4f}"
        )

        # --- Checkpointing ---
        is_best = val_total < best_val_loss
        is_periodic = (epoch_num + 1) % 5 == 0
        if is_best or is_periodic:
            if is_best:
                best_val_loss = val_total
            datestamp = time.strftime("%Y%m%d-%H%M%S")
            tag = "best" if is_best else "ckpt"
            ckpt_name = f"{opt.genre}_vae_e{epoch_num + 1}_{tag}_{val_recon:.4f}_{datestamp}.pth"
            ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
            torch.save(
                {
                    "epoch": epoch_num + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_total": val_total,
                    "val_recon": val_recon,
                    "val_kl": val_kl,
                    "beta": current_beta,
                },
                ckpt_path,
            )
            checkpoints.append(ckpt_path)

        run.log(
            {
                "epoch": epoch_num + 1,
                "vae/beta": current_beta,
                "loss/total": tr_total,
                "loss/recon": tr_recon,
                "loss/kl": tr_kl,
                "loss/kl_per_dim": tr_kl_dim,
                "metrics/latent_std": tr_latent_std,
                "val/total": val_total,
                "val/recon": val_recon,
                "val/kl": val_kl,
            }
        )

    elapsed = time.time() - train_start_time
    run.finish()
    print(f"Standalone VAE training finished in {elapsed:.2f}s ({elapsed / 60:.2f}m).")
    return checkpoints