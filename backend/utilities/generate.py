import tempfile
from pathlib import Path

import torch # type: ignore
import random 
import numpy as np # type: ignore
from google.cloud import storage # type: ignore

def download_weight_from_gcs(bucket_name, source_blob_name, local_path):
    """Downloads an existing model checkpoint from GCS for version resumption."""
    client = storage.Client()
    print(f"Attempting to download checkpoint from gs://{bucket_name}/{source_blob_name} to {local_path}")
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    if blob.exists():
        blob.download_to_filename(local_path)
        print(f"Successfully downloaded gs://{bucket_name}/{source_blob_name} to {local_path}")
        return True
    print(f"No existing checkpoint found at gs://{bucket_name}/{source_blob_name}. Starting fresh.")
    return False

def to_conditioner_input(x):
    # target: [B, 1, 128, 16]
    if x.ndim == 3:  # [B, 128, 16]
        return x.unsqueeze(1)
    if x.ndim == 4:
        if x.shape[1] == 1:  # already [B,1,128,16]
            return x
        if x.shape[1] == 16 and x.shape[-2:] == (128, 16):
            # x is [B, context_len, H, W] -> use last context bar
            return x[:, -1, :, :].unsqueeze(1)
    raise ValueError(f"Unexpected conditioner input shape: {x.shape}")

def generate_music(generator, conditioner,
                   opt, device, NUM_BARS_TO_GENERATE=4,
                   CHORD_PROGRESSION=None, is_dev=False,
                   creativity=1.0, custom_conditions=None, bucket_name=None):
    torch.seed()
    random.seed()
    np.random.seed()

    print(f"Generating {NUM_BARS_TO_GENERATE} bars of music with creativity={creativity} on device {device}")
    if CHORD_PROGRESSION is not None and NUM_BARS_TO_GENERATE != len(CHORD_PROGRESSION):
        raise ValueError("Length of NUM_BARS_TO_GENERATE must match length of CHORD_PROGRESSION")
    
    model_type = opt.model.lower()
    if model_type not in {"gan", "vae"}:
        print(f"Unsupported model type '{model_type}'. Expected 'gan' or 'vae'.")
        raise ValueError(f"Unsupported model '{model_type}'. Expected 'gan' or 'vae'.")
    if not is_dev and bucket_name is None:
        print("bucket_name is required to download production model weights.")
        raise ValueError("bucket_name is required to download production model weights.")

    if is_dev: 
        checkpoint_path = (
            Path(__file__).resolve().parents[2]
            / "backend"
            / "weights"
            / model_type
            / opt.genre
            / "model_weights_latest.pth"
        )
        print(f"Using local checkpoint path: {checkpoint_path}")
    else:
        # Download the checkpoint from GCS to a temporary file
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            checkpoint_path = Path(temp_file.name)
        source_blob_name = f"{model_type}/{opt.genre}/model_weights_latest.pth"
        if not download_weight_from_gcs(bucket_name, source_blob_name, checkpoint_path):
            print(f"Checkpoint not found in GCS at {source_blob_name}. Cannot proceed with generation.")
            raise FileNotFoundError(f"Checkpoint not found in GCS at {source_blob_name}. Cannot proceed with generation.")
    temporary_checkpoint_path = checkpoint_path
        
    print(f"Loading checkpoint {temporary_checkpoint_path} for model type '{model_type}'...")
    
    try:
        checkpoint = torch.load(temporary_checkpoint_path, map_location=device)
    finally:
        if not is_dev and temporary_checkpoint_path.exists():
            temporary_checkpoint_path.unlink() 

    if model_type == "vae":
        generator.load_state_dict(checkpoint["model_state_dict"])
    else:
        if conditioner is None:
            raise ValueError("A conditioner is required when opt.model is 'gan'.")
        generator.load_state_dict(checkpoint["generator_state_dict"])
        conditioner.load_state_dict(checkpoint["conditioner_state_dict"])

    max_attempts = max(10, NUM_BARS_TO_GENERATE * 20)
    attempts = 0
    best_bar = None
    best_active = -1

    generator.eval()
    if conditioner is not None:
        conditioner.eval()

    generated_bars = []
    print(f"Generating {NUM_BARS_TO_GENERATE} bars...")
    with torch.inference_mode():
        while len(generated_bars) < NUM_BARS_TO_GENERATE and attempts < max_attempts:
            pitch_slice = slice(opt.min_pitch, opt.max_pitch + 1)
            pitch_h = opt.max_pitch - opt.min_pitch + 1

            if custom_conditions is not None and len(generated_bars) == 0:
                # Use only the final source bar as the first iteration's condition.
                condition_bar = custom_conditions[-1].to(device=device, dtype=torch.float32)
                if condition_bar.shape[-2] == 128:
                    condition_bar = condition_bar[:, pitch_slice, :]
            elif custom_conditions is not None:
                condition_bar = generated_bars[-1][pitch_slice, :].unsqueeze(0).to(device=device, dtype=torch.float32)
            else:
                if len(generated_bars) == 0:
                    condition_bar = torch.zeros((1, pitch_h, opt.w), device=device, dtype=torch.float32)
                else:
                    condition_bar = generated_bars[-1][pitch_slice, :].unsqueeze(0).to(device=device, dtype=torch.float32)

            condition_bar = to_conditioner_input(condition_bar)
            bsz = condition_bar.size(0)
            z_noise = torch.randn((bsz, opt.latent_dim), device=device) * creativity
            chord_condition = torch.zeros((bsz, 13), device=device, dtype=torch.float32)

            if model_type == "vae":
                logits = generator.decode(
                    z_noise,
                    conditioned_bar=condition_bar,
                    chords=chord_condition,
                )
                fake_bar = torch.sigmoid(logits).squeeze(1)
            else:
                if conditioner is None:
                    raise ValueError("A conditioner is required when opt.model is 'gan'.")
                c4, c3, c2, c1 = conditioner(condition_bar)
                fake_bar = generator(
                    z_noise,
                    c1=c1,
                    c2=c2,
                    c3=c3,
                    c4=c4,
                    chords=chord_condition,
                )

            full_bar = torch.zeros((bsz, 128, opt.w), device=device, dtype=fake_bar.dtype)
            full_bar[:, pitch_slice, :] = fake_bar
            active = (full_bar[:, pitch_slice, :] > 0.35).sum().item()

            if active > best_active:
                best_active = active
                best_bar = full_bar.squeeze(0).detach().cpu()

            if active < 3:
                attempts += 1
                if attempts >= max_attempts - 1 and best_bar is not None:
                    generated_bars.append(best_bar)
                continue

            attempts += 1
            generated_bars.append(full_bar.squeeze(0).detach().cpu())
        
    print(f"Generated {len(generated_bars)} bars after {attempts} attempts.")
    #prepend custom_conditions to the generated bars if they exist
    if custom_conditions is not None:
        generated_bars = custom_conditions + generated_bars
        print(f"Prepended {len(custom_conditions)} custom condition bars. Total bars: {len(generated_bars)}")
    print(f"Final generated bars: {len(generated_bars)}")
    return generated_bars