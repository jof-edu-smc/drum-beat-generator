import os
import torch # type: ignore
import wandb # type: ignore
import time
from typing import Any
from pathlib import Path
from .losses import standard_gan_loss, feature_matching_loss, mode_seeking_loss

class Opt(object):
    """
    A simple class to hold hyperparameters and configuration options for training and generation.
    Modify the attributes as needed for your training and generation tasks.
    Beware that changing certain parameters may affect the stability and performance of the model, so adjust with caution.
    """
    model: str = "gan"
    metadata_path: Path
    checkpoint_dir: Path
    genre: str = "all" # DO NOT MODIFY The musical genre to train or generate for.
    epochs: int = 25 # Number of training epochs.
    batch_size: int = 32 # Size of the mini-batch for training.
    diff: float = 1.0 # Scaling factor for the FiLM layers in the generator and conditioner. Adjusting this can affect how strongly the conditioning influences the generated output. float = 1.0 # Scaling factor for the FiLM layers in the generator and conditioner. Adjusting this can affect how strongly the conditioning influences the generated output.
    learning_rate:float = 2e-4 #0.0001 # Learning rate for the optimizers.
    d_lr_scale: float = 0.5 # Scale factor for the discriminator learning rate relative to the generator learning rate. Set to 1.0 for equal learning rates, or adjust to balance training dynamics.
    latent_dim: int = 100 # Dimension of the latent space vector for the generator.
    label_smoothing: float = 0.1 # Amount of label smoothing to apply to real labels in the discriminator loss. Set to 0 for no smoothing, or a value between 0 and 1 for smoothing.
    min_pitch: int = 22 # DO NOT MODIFY Minimum MIDI pitch to consider in the dataset.
    max_pitch: int = 59 # DO NOT MODIFY Maximum MIDI pitch to consider in the dataset.
    w: int = 16 # DO NOT MODIFY Width of a single musical bar in time steps.
    lambda_1: float = 0.01 # DO NOT MODIFY Weight for the raw data feature matching loss.
    lambda_2: float = 0.1 # DO NOT MODIFY Weight for the discriminator feature matching loss.
    lambda_div: float = 0.15 # DO NOT MODIFY Weight for the mode-seeking loss to encourage diversity in generated outputs.
    pin_memory: bool = False # Whether to pin memory for DataLoader. When using CUDA, set this to True for faster data transfer to GPU.
    num_workers: int = 4 # Number of worker processes for data loading.
    fine_tuned: bool = False # Whether to fine-tune from existing weights. If True, the model will attempt to load pre-trained weights from the specified GCS bucket for the given genre. If False, training will start from scratch.
    bucket_name_model_weights: str = "your-default-model-weights-bucket" # The GCS bucket name where pre-trained model weights are stored. Modify this to point to your actual bucket if you have pre-trained weights available.
    bucket_name_training_data: str = "your-default-training-data-bucket" # The GCS bucket name where training data is stored. Modify this to point to your actual bucket if you have training data available.
    dev: bool = False # Whether to run in development mode. In development mode, the application may use different configurations or logging settings. Set this to True for local testing and debugging, and False for production deployment.
    local_checkpoint_dir: str = "/tmp" # Local directory to store checkpoints during training. Modify this if you want to change the default temporary storage location.
    wandb_mode: str = "offline" # Mode for Weights & Biases logging. Set to "online" to log to the W&B cloud, or "offline" to log locally without internet access.
    dataset: str = "" # The dataset to be used for training. Modify this to specify a particular dataset if needed. If left empty, the default dataset will be used.
    
def train(
    generator, conditioner, discriminator,
    train_dataloader, val_dataloader,
    generator_optimizer, discriminator_optimizer,
    opt, device
):
    # opt = {
    #     "epochs": epochs,
    #     "lambda_1": lambda_1,
    #     "lambda_2": lambda_2,
    #     "genre": genre,
    #     "min_pitch": min_pitch,
    #     "max_pitch": max_pitch,
    #     "w": w,
    #     "latent_dim": latent_dim,
    # }
    checkpoints = []
    os.makedirs("/tmp/checkpoints", exist_ok=True)
    best_val_g_fm = float('inf')
    train_start_time = time.time()

    if len(train_dataloader) == 0:
        raise ValueError("Training dataloader is empty; no training batches were produced.")
    if len(val_dataloader) == 0:
        raise ValueError("Validation dataloader is empty; no validation batches were produced.")

    wandb_init = getattr(wandb, "init", None)
    if not callable(wandb_init):
        raise RuntimeError("The installed wandb package does not provide wandb.init().")
    
    run: Any = wandb_init(
        entity="jof3",
        project="drumbeat-generator",
        mode=opt.wandb_mode if hasattr(opt, "wandb_mode") else "offline",
        config={
            "learning_rate": opt.learning_rate,
            "d_lr_scale": getattr(opt, "d_lr_scale", 0.5),
            "architecture": "GAN with Conditioner + FiLM",
            "dataset": opt.dataset if hasattr(opt, "dataset") else "unknown",
            "epochs": opt.epochs,
            "batch_size": opt.batch_size,
            "label_smoothing": getattr(opt, "label_smoothing", 0.1),
            "latent_dim": opt.latent_dim,
            "min_pitch": opt.min_pitch,
            "max_pitch": opt.max_pitch,
            "w": opt.w,
            "lambda_1": opt.lambda_1,
            "lambda_2": opt.lambda_2,
            "lambda_div": getattr(opt, "lambda_div", 0.15),
            "name": f"{opt.genre}_GAN_training" if hasattr(opt, "genre") else "GAN_training",
            "num_workers": opt.num_workers if hasattr(opt, "num_workers") else 4,
            "pin_memory": opt.pin_memory if hasattr(opt, "pin_memory") else False,
        },
    )
    
    print(f"Starting training on {device} for genre '{opt.genre}' with {opt.epochs} epochs, batch size {opt.batch_size}, learning rate {opt.learning_rate}, latent dimension {opt.latent_dim}, pitch range [{opt.min_pitch}, {opt.max_pitch}], and w={opt.w}.")
    
    for epoch_num in range(opt.epochs):
        print(f"Training Epoch {epoch_num + 1}/{opt.epochs}")
        
        # Making Pylance happy by explicitly typing the run object 
        D_loss_standard = torch.zeros((), device=device)
        G_loss_bce = torch.zeros((), device=device)
        G_loss_fm = torch.zeros((), device=device)
        D_loss_real = torch.zeros((), device=device)
        D_loss_fake = torch.zeros((), device=device)
        fake_data = torch.zeros((), device=device)
        fake_data_2 = torch.zeros((), device=device)
        G_loss_div = torch.zeros((), device=device)
        batch_diversity = 0.0
        previous_bars = {} 
         
        for item in train_dataloader:
            
            real_bar = item["bar"].to(device=device, dtype=torch.float32)
            genres = item["genre"]

            condition_bar = torch.zeros_like(real_bar)

            for index, genre in enumerate(genres):
                if genre in previous_bars:
                    condition_bar[index] = previous_bars[genre]
                else:
                    condition_bar[index] = 0

            for index, genre in enumerate(genres):
                previous_bars[genre] = real_bar[index].detach()
            batch_size = real_bar.size(0)

            if torch.rand(1).item() < 0.2:
                condition_bar = torch.zeros_like(condition_bar)
                
            conditioned_bar = to_conditioner_input(condition_bar)
            chord_condition = torch.zeros(batch_size, 13, device=device, dtype=torch.float32)

            pitch_slice = slice(opt.min_pitch, opt.max_pitch + 1)
            real_bar = real_bar[:, :, pitch_slice, :]
            conditioned_bar = conditioned_bar[:, :, pitch_slice, :]
            
            # --- Update Discriminator ---
            discriminator_optimizer.zero_grad()
            with torch.no_grad():
                # --- Generate fake data ---
                z_noise = torch.randn(batch_size, opt.latent_dim, device=device)
                c4, c3, c2, c1 = conditioner(conditioned_bar)
                fake_bar = generator(z_noise, c1=c1, c2=c2, c3=c3, c4=c4, chords=chord_condition)  # Pass chord conditioning if desired

            # --- Discriminator forward pass ---
            D_out_real, _ = discriminator(real_bar, chord_condition=chord_condition, return_features=True)
            D_out_fake, _ = discriminator(fake_bar.detach(), chord_condition=chord_condition, return_features=True)  # Detach to avoid backprop through Generator

            # --- Calculate losses ---
            D_loss_standard, G_loss_bce, D_loss_real, D_loss_fake = standard_gan_loss(
                D_out_real, 
                D_out_fake, 
                opt.label_smoothing if hasattr(opt, "label_smoothing") else 0.1
            )
            
            D_loss_standard.backward()  # Backprop BCE loss for Discriminator
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=5.0)  # Optional: Gradient clipping for stability
            discriminator_optimizer.step()
            
            with torch.no_grad():
                _, f_real_target = discriminator(
                    real_bar, chord_condition=chord_condition, return_features=True
                )

            # -- Update Generator and Conditioner twice---
            for i in range(2):
                generator_optimizer.zero_grad()

                z1 = torch.randn(batch_size, opt.latent_dim, device=device)
                z2 = torch.randn(batch_size, opt.latent_dim, device=device)
                c4, c3, c2, c1 = conditioner(conditioned_bar)

                fake_data = generator(z1, c1=c1, c2=c2, c3=c3, c4=c4, chords=chord_condition)
                fake_data_2 = generator(z2, c1=c1, c2=c2, c3=c3, c4=c4, chords=chord_condition)
                
                # print(f"Mean abs diff between z1 and z2: {(fake_data - fake_data_2).abs().mean().item():.4f}")
                # print(f"Max difference between z1 and z2: {(fake_data - fake_data_2).abs().max().item():.4f}")

                D_out_fake, f_fake = discriminator(
                    fake_data, chord_condition=chord_condition, return_features=True
                )

                D_loss_standard, G_loss_bce, D_loss_real, D_loss_fake = standard_gan_loss(
                    D_out_real,
                    D_out_fake,
                    opt.label_smoothing if hasattr(opt, "label_smoothing") else 0.1,
                )
                G_loss_fm = feature_matching_loss(
                    real_bar.view(batch_size, -1),
                    fake_data.view(batch_size, -1),
                    f_real_target.view(batch_size, -1),
                    f_fake.view(batch_size, -1),
                    lambda_1=opt.lambda_1,
                    lambda_2=opt.lambda_2,
                )
                G_loss_div = mode_seeking_loss(z1, z2, fake_data, fake_data_2)

                G_total_loss = G_loss_bce + G_loss_fm + (opt.lambda_div * G_loss_div) 
                G_total_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(
                    list(generator.parameters()) + list(conditioner.parameters()), max_norm=5.0
                )
                generator_optimizer.step()
        print("Training step completed. Losses:")
        print(f"    --> Discriminator: D_Loss_standard: {D_loss_standard.item():.4f} | D_loss_real: {D_loss_real.item():.4f} | D_loss_fake: {D_loss_fake.item():.4f}")
        print(f"    --> Generator: G BCE: {G_loss_bce.item():.4f} | G FM: {G_loss_fm.item():.4f} | G Div: {G_loss_div.item():.4f}")
        
        # D_loss_standard = torch.zeros((), device=device)
        # G_loss_bce = torch.zeros((), device=device)
        # G_loss_fm = torch.zeros((), device=device)
        # D_loss_real = torch.zeros((), device=device)
        # D_loss_fake = torch.zeros((), device=device)
        # fake_data = torch.zeros((), device=device)
        # fake_data_2 = torch.zeros((), device=device)
        # G_loss_div = torch.zeros((), device=device)
        # batch_diversity = 0.0
            
        generator.eval()
        discriminator.eval()
        conditioner.eval()

        val_d_loss = 0.0
        val_g_bce = 0.0
        val_g_fm = 0.0
        val_steps = 0
        
        print(f"Validation  {epoch_num + 1}/{opt.epochs}")

        with torch.no_grad():
            # val_pbar = tqdm(val_dataloader, desc=f"Validation Epoch {epoch_num + 1}/{opt.epochs}", unit="batch", leave=False)
            pitch_slice = slice(opt.min_pitch, opt.max_pitch + 1)
            validation_previous_bars = {}
            for val_item in val_dataloader:
                val_real_bar = val_item["bar"].to(device=device, dtype=torch.float32)
                val_genres = val_item["genre"]
                val_condition_bar = torch.zeros_like(val_real_bar)

                for index, genre in enumerate(val_genres):
                    if genre in validation_previous_bars:
                        val_condition_bar[index] = validation_previous_bars[genre]

                for index, genre in enumerate(val_genres):
                    validation_previous_bars[genre] = val_real_bar[index].detach()

                val_conditioned_bar = to_conditioner_input(val_condition_bar)
                val_bsz = val_real_bar.size(0)

                # Match training preprocessing
                val_real_bar = val_real_bar[:, :, pitch_slice, :]
                val_conditioned_bar = val_conditioned_bar[:, :, pitch_slice, :]

                # Build zero chord per actual batch size, not opt.batch_size
                chord_condition = torch.zeros(val_bsz, 13, device=device, dtype=torch.float32)

                z_val = torch.randn(val_bsz, opt.latent_dim, device=device)
                vc4, vc3, vc2, vc1 = conditioner(val_conditioned_bar)
                val_fake_bar = generator(z_val, c1=vc1, c2=vc2, c3=vc3, c4=vc4, chords=chord_condition)

                val_D_out_real, val_f_real = discriminator(val_real_bar, chord_condition=chord_condition, return_features=True)
                val_D_out_fake, val_f_fake = discriminator(val_fake_bar, chord_condition=chord_condition, return_features=True)

                d_loss, g_bce, d_loss_real, d_loss_fake = standard_gan_loss(
                    val_D_out_real, 
                    val_D_out_fake, 
                    opt.label_smoothing if hasattr(opt, "label_smoothing") else 0.1
                )
                
                g_fm = feature_matching_loss(
                    val_real_bar.view(val_bsz, -1),
                    val_fake_bar.view(val_bsz, -1),
                    val_f_real.view(val_bsz, -1),
                    val_f_fake.view(val_bsz, -1),
                    lambda_1=opt.lambda_1,
                    lambda_2=opt.lambda_2 
                )

                val_d_loss += d_loss.item()
                val_g_bce += g_bce.item()
                val_g_fm += g_fm.item()
                val_steps += 1

            val_d_loss /= max(1, val_steps)
            val_g_bce /= max(1, val_steps)
            val_g_fm /= max(1, val_steps)

        generator.train()
        discriminator.train()
        conditioner.train()

        checkpoint = {
                "epoch": epoch_num,
                "generator_state_dict": generator.state_dict(),
                "conditioner_state_dict": conditioner.state_dict(),
                "discriminator_state_dict": discriminator.state_dict(),
                "generator_optimizer_state_dict": generator_optimizer.state_dict(),
                "discriminator_optimizer_state_dict": discriminator_optimizer.state_dict(),
                "train_D_loss": float(D_loss_standard.item()),
                "train_G_bce": float(G_loss_bce.item()),
                "train_G_fm": float(G_loss_fm.item()),
                "val_D_loss": float(val_d_loss),
                "val_G_bce": float(val_g_bce),
                "val_G_fm": float(val_g_fm),
                "config": {
                    "latent_dim": opt.latent_dim,
                    "batch_size": opt.batch_size,
                    "lr": opt.learning_rate,
                    "min_pitch": opt.min_pitch,
                    "max_pitch": opt.max_pitch,
                    "w": opt.w,
                },
            }
        fm_tag = f"{int(round(val_g_fm * 1_000_000)):06d}"
        # should_save = (epoch_num > 0 and epoch_num % 5 == 0) or (epoch_num > 0 and val_g_fm < best_val_g_fm)
        should_save = epoch_num > 0 and val_g_fm < best_val_g_fm

        if should_save:
            datestamp = time.strftime("%Y%m%d-%H%M%S")
            print(f"New best model found at epoch {epoch_num + 1} with val G_fm: {val_g_fm:.4f}. Saving checkpoint at {datestamp}.")
            best_val_g_fm = val_g_fm
            checkpoint_path = os.path.join(opt.checkpoint_dir, f"{opt.genre}_gan_e{epoch_num + 1}_{fm_tag}_{datestamp}.pth")
            torch.save(checkpoint, checkpoint_path)
            checkpoints.append(checkpoint_path)
            
        if epoch_num % 5 == 0:
            datestamp = time.strftime("%Y%m%d-%H%M%S")
            print(f"Saving periodic checkpoint at epoch {epoch_num + 1} at {datestamp}.")
            checkpoint_path = os.path.join(opt.checkpoint_dir, f"{opt.genre}_e{epoch_num + 1}_{fm_tag}_{datestamp}.pth")
            torch.save(checkpoint, checkpoint_path)
            checkpoints.append(checkpoint_path)
            
        # --- Logging ---
        # val_d_loss = 0.0
        # val_g_bce = 0.0
        # val_g_fm = 0.0
        # val_steps = 0
        print(f"    --> Validation losses - D: {val_d_loss:.4f}, G BCE: {val_g_bce:.4f}, G FM: {val_g_fm:.4f}, Val Steps: {val_steps}")
        
        with torch.no_grad():
            if "fake_data" in locals() and "fake_data_2" in locals():
                batch_diversity = torch.mean(
                    torch.abs(fake_data.detach() - fake_data_2.detach())
                ).item()
        
        run.log({
            "epoch": epoch_num + 1,
            # Panel 1: Discriminator Loss
            "loss/discriminator_total": float(D_loss_standard.item()),
            "loss/discriminator_real": float(D_loss_real.item()),
            "loss/discriminator_fake": float(D_loss_fake.item()),
            "val/discriminator": float(val_d_loss),
            # Panel 2: Generator Adversarial Loss
            "loss/generator_bce": float(G_loss_bce.item()),
            "val/generator_bce": float(val_g_bce),
            # Panel 3: Feature Matching Loss
            "loss/feature_matching": float(G_loss_fm.item()),
            "val/feature_matching": float(val_g_fm),
            # Panel 4: Mode-Seeking / Diversity
            "loss/diversity_loss": float(G_loss_div.item()),
            "metrics/z_pair_abs_diff": float(batch_diversity),
        })

    train_end_time = time.time()
    total_train_time = train_end_time - train_start_time
    run.finish()
    print(f"Total training time: {total_train_time:.2f} seconds ({total_train_time / 60:.2f} minutes)")
    return checkpoints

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
