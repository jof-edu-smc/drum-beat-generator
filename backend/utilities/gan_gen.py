import random
import tempfile
from pathlib import Path

import numpy as np # type: ignore
import torch # type: ignore

from utilities.files import download_weight_from_gcs


def _to_conditioner_input(bar):
    if bar.ndim == 3:
        return bar.unsqueeze(1)
    if bar.ndim == 4 and bar.shape[1] == 1:
        return bar
    if bar.ndim == 4 and bar.shape[1] == 16 and bar.shape[-2:] == (128, 16):
        return bar[:, -1, :, :].unsqueeze(1)
    raise ValueError(f"Unexpected conditioner input shape: {bar.shape}")


def generate(
    generator,
    conditioner,
    *,
    genre,
    device,
    min_pitch,
    max_pitch,
    w,
    latent_dim,
    num_bars=4,
    creativity=1.0,
    custom_conditions=None,
    is_dev=False,
    bucket_name=None,
):
    torch.seed()
    random.seed()
    np.random.seed()

    if not is_dev and bucket_name is None:
        raise ValueError("bucket_name is required to download production model weights.")

    if is_dev:
        checkpoint_path = (
            Path(__file__).resolve().parents[2]
            / "backend"
            / "weights"
            / "gan"
            / genre
            / "model_weights_latest.pth"
        )
    else:
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            checkpoint_path = Path(temp_file.name)
        source_blob_name = f"gan/{genre}/model_weights_latest.pth"
        if not download_weight_from_gcs(bucket_name, source_blob_name, checkpoint_path):
            checkpoint_path.unlink(missing_ok=True)
            raise FileNotFoundError(
                f"Checkpoint not found in GCS at {source_blob_name}. Cannot proceed with generation."
            )

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    finally:
        if not is_dev:
            checkpoint_path.unlink(missing_ok=True)

    generator.load_state_dict(checkpoint["generator_state_dict"])
    conditioner.load_state_dict(checkpoint["conditioner_state_dict"])
    generator.eval()
    conditioner.eval()

    pitch_slice = slice(min_pitch, max_pitch + 1)
    pitch_height = max_pitch - min_pitch + 1
    chord_condition = torch.zeros((1, 13), device=device, dtype=torch.float32)
    generated_bars = []
    best_bar = None
    best_active = -1
    attempts = 0
    max_attempts = max(10, num_bars * 20)

    with torch.no_grad():
        while len(generated_bars) < num_bars and attempts < max_attempts:
            if custom_conditions is not None and not generated_bars:
                condition_bar = custom_conditions[-1].to(device=device, dtype=torch.float32)
                if condition_bar.shape[-2] == 128:
                    condition_bar = condition_bar[:, pitch_slice, :]
            elif generated_bars:
                condition_bar = generated_bars[-1][pitch_slice, :].unsqueeze(0).to(
                    device=device, dtype=torch.float32
                )
            else:
                condition_bar = torch.zeros(
                    (1, pitch_height, w), device=device, dtype=torch.float32
                )

            condition_bar = _to_conditioner_input(condition_bar)
            batch_size = condition_bar.size(0)
            latent = torch.randn((batch_size, latent_dim), device=device) * creativity
            c4, c3, c2, c1 = conditioner(condition_bar)
            fake_bar = generator(
                latent,
                c1=c1,
                c2=c2,
                c3=c3,
                c4=c4,
                chords=chord_condition,
            )
            full_bar = torch.zeros(
                (batch_size, 128, w), device=device, dtype=fake_bar.dtype
            )
            full_bar[:, pitch_slice, :] = fake_bar
            active = (full_bar[:, pitch_slice, :] > 0.35).sum().item()

            if active > best_active:
                best_active = active
                best_bar = full_bar.squeeze(0).detach().cpu()

            attempts += 1
            if active < 3:
                if attempts >= max_attempts - 1 and best_bar is not None:
                    generated_bars.append(best_bar)
                continue
            generated_bars.append(full_bar.squeeze(0).detach().cpu())

    if custom_conditions is not None:
        generated_bars = custom_conditions + generated_bars
    return generated_bars