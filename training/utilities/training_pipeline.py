import os 
import json
import random
import logging
import itertools
import shutil
from xmlrpc import client
import numpy as np # type: ignore
import torch # type: ignore
from torch.utils.data import DataLoader # type: ignore
from pathlib import Path
from google.cloud import storage # type: ignore

from datasets.dataset import DrumDataset
from models.gan import Conditioner, Discriminator, Generator, weights_init_normal
from models.vae import DrumVAE, DrumVAEConfig
from utilities.training_gan import train, Opt
from utilities.training_vae import train_vae
from utilities.testing import get_safe_num_workers


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

def upload_weight_to_gcs(local_path, destination_blob_name, bucket_name):
    """Uploads a trained model checkpoint to the model weights GCS bucket."""
    print(f"Uploading {local_path} to gs://{bucket_name}/{destination_blob_name}")
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(local_path)
    LOGGER.info("Successfully uploaded %s to gs://%s/%s", local_path, bucket_name, destination_blob_name)


def download_weight_from_gcs(source_blob_name, local_path, bucket_name):
    """Downloads an existing model checkpoint from the model weights GCS bucket for fine-tuning."""
    print(f"Attempting to download weights from gs://{bucket_name}/{source_blob_name} to {local_path}")
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    if blob.exists():
        blob.download_to_filename(local_path)
        LOGGER.info("Successfully downloaded gs://%s/%s to %s", bucket_name, source_blob_name, local_path)
        return True
    LOGGER.info("No existing checkpoint found at gs://%s/%s. Starting fresh.", bucket_name, source_blob_name)
    return False

def run_training(opt: Opt) -> None:
    """Train the configured model inside the container worker and write checkpoints."""
    
    keys_for_training = {
        "epochs": os.getenv("EPOCHS", ""), 
        "batch_size": os.getenv("BATCH_SIZE", ""),
        "learning_rate": os.getenv("LEARNING_RATE", ""), 
        "diff": os.getenv("DIFF", ""),
        "latent_dim": os.getenv("LATENT_DIM", ""), 
        "label_smoothing": os.getenv("LABEL_SMOOTHING", ""),
        "min_pitch": os.getenv("MIN_PITCH", ""), 
        "max_pitch": os.getenv("MAX_PITCH", ""), 
        "w": os.getenv("W", ""), 
        "num_workers": os.getenv("NUM_WORKERS", ""), 
        "lambda_1": os.getenv("LAMBDA_1", ""), 
        "lambda_2": os.getenv("LAMBDA_2", ""), 
        "pin_memory": os.getenv("PIN_MEMORY", ""), 
        "fine_tune": os.getenv("FINE_TUNE", ""), 
        "dataset": os.getenv("DATASET", ""),
        "model": os.getenv("MODEL", "gan")
    }
    
    if keys_for_training["model"].lower() == "vae":
        required_keys = [
            "epochs", "batch_size", "learning_rate", 
            "latent_dim", "min_pitch", "max_pitch", "w", 
            "pin_memory", "fine_tune", "num_workers", "dataset"
        ]
    elif keys_for_training["model"].lower() == "gan":
        required_keys = [
            "epochs", "batch_size", "learning_rate", 
            "latent_dim", "min_pitch", "max_pitch", "w", "diff", "model",
            "pin_memory", "fine_tune", "num_workers", "dataset"
        ]
    else: 
        raise ValueError(f"Unsupported model '{keys_for_training['model']}'. Expected 'gan' or 'vae'.")
    
    missing_keys = [key for key in required_keys if key not in keys_for_training or not keys_for_training[key]]
    if missing_keys:
        raise ValueError(f"Missing required keys in payload: {', '.join(missing_keys)}")
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model_type = keys_for_training["model"].lower()
    if model_type not in {"gan", "vae"}:
        raise ValueError(f"Unsupported model '{model_type}'. Expected 'gan' or 'vae'.")

    if opt.dev:
        print("Running in development mode. Using local dataset and weights.")
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        print("Running in production mode. Using remote dataset and weights.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Initializing dataset and dataloaders...")
    dataset = DrumDataset(metadata_path=opt.metadata_path, genre_filter=opt.genre, device=device)
    if len(dataset) == 0:
        raise ValueError(f"No data found for genre '{opt.genre}'.")

    train_size = int(0.8 * len(dataset))
    eval_size = len(dataset) - train_size
    if train_size == 0 or eval_size == 0:
        raise ValueError("The dataset must contain enough bars for train and validation splits.")
    
    train_dataset, eval_dataset = torch.utils.data.random_split(
        dataset, [train_size, eval_size], generator=torch.Generator().manual_seed(42)
    )
    print(f"Training dataset size: {len(train_dataset)}, Evaluation dataset size: {len(eval_dataset)}")
    
    safe_num_workers = get_safe_num_workers(opt.num_workers)
    train_dataloader = DataLoader(
        dataset=train_dataset, batch_size=opt.batch_size, shuffle=True, pin_memory=opt.pin_memory, num_workers=safe_num_workers
    )
    eval_dataloader = DataLoader(
        dataset=eval_dataset, batch_size=opt.batch_size, shuffle=False, pin_memory=opt.pin_memory, num_workers=safe_num_workers
    )
    
    print(f"Training dataloader batches: {len(train_dataloader)}, Evaluation dataloader batches: {len(eval_dataloader)}")

    Path(opt.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    # VAE Training
    if model_type == "vae":
        model = DrumVAE(
            DrumVAEConfig(
                input_shape=(1, opt.max_pitch - opt.min_pitch + 1, opt.w),
                latent_dim=opt.latent_dim,
            )
        ).to(device)
        
        if opt.fine_tuned:
            print(f"Attempting to load pre-trained VAE weights for genre '{opt.genre}' from gs://{opt.bucket_name_model_weights}/{opt.model}/{opt.genre}/model_weights_latest.pth")
            checkpoint_path = f"{opt.local_checkpoint_dir}/{opt.model}/{opt.genre}/model_weights_latest.pth"
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            
            if download_weight_from_gcs(
                f"{opt.model}/{opt.genre}/model_weights_latest.pth", 
                checkpoint_path,
                opt.bucket_name_model_weights
            ): 
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint["model_state_dict"])
            else: 
                raise FileNotFoundError(f"No pre-trained VAE weights found for genre '{opt.genre}' at gs://{opt.bucket_name_model_weights}/{opt.model}/{opt.genre}/model_weights_latest.pth")
        
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.learning_rate)
        
        checkpoints = train_vae(
            model,
            train_dataloader,
            eval_dataloader,
            optimizer,
            opt,
            device,
        )
        print(f"VAE training completed for genre '{opt.genre}'. Checkpoints saved locally at {opt.checkpoint_dir}.")

        best_checkpoint = next(
            (path for path in reversed(checkpoints) if "_best_" in Path(path).name),
            None,
        )
        if best_checkpoint is None:
            raise RuntimeError("VAE training completed without producing a best checkpoint.")

        latest_checkpoint = Path(opt.checkpoint_dir) / "model_weights_latest.pth"
        shutil.copy2(best_checkpoint, latest_checkpoint)
        if not opt.dev:
            for checkpoint in checkpoints:
                upload_weight_to_gcs(
                    checkpoint,
                    f"{opt.model}/{opt.genre}/{Path(checkpoint).name}",
                    opt.bucket_name_model_weights,
                )
            upload_weight_to_gcs(
                str(latest_checkpoint),
                f"{opt.model}/{opt.genre}/model_weights_latest.pth",
                opt.bucket_name_model_weights,
            )
            
        return None 
    ## GAN training
    if model_type == "gan":
        generator = Generator(
            min_pitch=opt.min_pitch, 
            max_pitch=opt.max_pitch,
            w=opt.w, 
            latent_dim=opt.latent_dim, 
            chord_dim=0,
            diff=opt.diff
        ).to(device)
        
        conditioner = Conditioner(min_pitch=opt.min_pitch, max_pitch=opt.max_pitch, w=opt.w).to(device)
        discriminator = Discriminator(
            min_pitch=opt.min_pitch, 
            max_pitch=opt.max_pitch, 
            w=opt.w, 
            chord_dim=0
        ).to(device)
        
        if opt.fine_tuned:
            print(f"Attempting to load pre-trained weights for genre '{opt.genre}' from gs://{opt.bucket_name_model_weights}/{opt.model}/{opt.genre}/model_weights_latest.pth")
            checkpoint_path = f"{opt.local_checkpoint_dir}/{opt.model}/{opt.genre}/model_weights_latest.pth"
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            
            if download_weight_from_gcs(
                f"{opt.model}/{opt.genre}/model_weights_latest.pth", 
                checkpoint_path,
                opt.bucket_name_model_weights
            ): 
                checkpoint = torch.load(checkpoint_path, map_location=device)
                generator.load_state_dict(checkpoint["generator_state_dict"])
                conditioner.load_state_dict(checkpoint["conditioner_state_dict"])
                discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
            else: 
                raise FileNotFoundError(f"No pre-trained weights found for genre '{opt.genre}' at gs://{opt.bucket_name_model_weights}/{opt.genre}/model_weights_latest.pth")
        
        else:
            generator.apply(weights_init_normal)
            conditioner.apply(weights_init_normal)
            discriminator.apply(weights_init_normal)
            
        generator_optimizer = torch.optim.RMSprop(
            itertools.chain(generator.parameters(), conditioner.parameters()), 
            lr=opt.learning_rate
        )
        discriminator_optimizer = torch.optim.RMSprop(
            discriminator.parameters(), 
            lr=opt.learning_rate * getattr(opt, 'd_lr_scale', 0.5) 
        )
        
        checkpoints = train(
            generator,
            conditioner,
            discriminator,
            train_dataloader,
            eval_dataloader,
            generator_optimizer,
            discriminator_optimizer,
            opt,
            device
        )
        print(f"Training completed for genre '{opt.genre}'. Checkpoints saved locally at {opt.checkpoint_dir}.")
        
        if not opt.dev:
            try:
                # all_e21_101585_20261118-142115.pth 
                for checkpoint in checkpoints:
                    print(f"Uploading checkpoint {checkpoint} to GCS bucket {opt.bucket_name_model_weights}")
                    ckpt_info = checkpoint.split("_") 
                    # ckpt_genre = ckpt_info[0]
                    ckpt_epoch = ckpt_info[1]
                    ckpt_fm_tag = ckpt_info[2]
                    ckpt_timestamp = ckpt_info[3].split(".")[0]
                    
                    upload_weight_to_gcs(
                        checkpoint,
                        f"{opt.model}/{opt.genre}/model_weights_{ckpt_epoch}_{ckpt_fm_tag}_{ckpt_timestamp}.pth",
                        opt.bucket_name_model_weights
                    )
            except Exception as e:
                LOGGER.error("Error uploading checkpoints to GCS: %s", e)
                raise 
        return None
    else:
        raise ValueError(f"Unsupported model type '{model_type}'. Expected 'gan' or 'vae'.")
    
def stage_dataset(stage_dir: Path, dataset_prefix: str, bucket_name: str) -> Path:
    """Download metadata.json and referenced MIDI files from the training data bucket using metadata.json as a guide, and stage them in a temporary directory for training."""
    
    client = storage.Client()
    training_bucket = client.bucket(bucket_name)
    metadata_blob = training_bucket.blob(f"{dataset_prefix}/metadata.json")
    if not metadata_blob.exists():
        raise FileNotFoundError(f"metadata.json not found in gs://{bucket_name}/{dataset_prefix}/metadata.json")
    
    dataset_path = stage_dir / dataset_prefix
    dataset_path.mkdir(parents=True, exist_ok=True)
    
    metadata_path = dataset_path / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_blob.download_to_filename(metadata_path)
        
    with metadata_path.open() as metadata_file:
        metadata = json.load(metadata_file)
        print(f"Downloaded metadata.json with {len(metadata.get('files', []))} entries from gs://{bucket_name}/{dataset_prefix}/metadata.json to {metadata_path}")
    
    for item in metadata.get("files", []):
        midi_path = item["midi_path"]
        
        destination = stage_dir / dataset_prefix / midi_path
        
        blob_name = f"{dataset_prefix}/{midi_path}" if dataset_prefix not in midi_path else midi_path
        
        midi_blob = training_bucket.blob(blob_name)
        
        if midi_blob.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            midi_blob.download_to_filename(destination)
        else:
            LOGGER.warning("MIDI file not found at gs://%s/%s", bucket_name, blob_name)
            
    print(f"Staged {len(metadata.get('files', []))} MIDI files to {stage_dir / dataset_prefix}")
    with metadata_path.open("w") as metadata_file:
        json.dump(metadata, metadata_file)
        
    return metadata_path