"""Flask API service for the drumbeat GAN training pipeline using minimal environment configuration and API key auth."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import torch.multiprocessing as mp # type: ignore
from dotenv import load_dotenv # type: ignore

from utilities.training_gan import Opt
from utilities.training_pipeline import run_training, stage_dataset

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)
load_dotenv()


# Only the 4 requested environment variables are read here
TRAINING_DATA_BUCKET = os.getenv("TRAINING_DATA_BUCKET", "your-default-training-data-bucket")
MODEL_WEIGHTS_BUCKET = os.getenv("MODEL_WEIGHTS_BUCKET", "your-default-model-weights-bucket")
WANDB_MODE = os.getenv("WANDB_MODE", "offline")
DEV = (os.getenv("DEV", "False").lower() == "true")  
print(DEV)

LOCAL_CHECKPOINT_DIR = f"/tmp/{TRAINING_DATA_BUCKET}"
os.makedirs(LOCAL_CHECKPOINT_DIR, exist_ok=True)

def trigger_training():
    opt = Opt()
    print("Starting training with the following configuration:")
    print(f"Genre: {os.getenv('GENRE', 'all')}")
    print(f"Dataset: {os.getenv('DATASET', 'Apple')}")
    print(f"Dev mode: {DEV}")
    print(type(DEV))
    try:    
        opt.genre = os.getenv("GENRE", "all").lower()
        opt.dataset = os.getenv("DATASET", "Apple")
        opt.epochs = int(os.getenv("EPOCHS", "25"))
        opt.dev = DEV
    except ValueError as e:
        raise ValueError(f"Invalid value in payload: {e}")
    except KeyError as e:
        raise KeyError(f"Missing key in payload: {e}")
    
    if not opt.dev:
        raise NotImplementedError("Production mode is not implemented yet. Please set DEV=True for development mode.")
        try:
            with tempfile.TemporaryDirectory() as temporary_directory:
                stage_dir = Path(temporary_directory) / "dataset"
                opt.metadata_path = stage_dataset(stage_dir, dataset_prefix=opt.dataset, bucket_name=TRAINING_DATA_BUCKET)
                opt.checkpoint_dir = Path(temporary_directory) 
                run_training(opt=opt)
                LOGGER.info("Successfully completed training for genre '%s' and uploaded checkpoints to bucket %s", opt.genre, MODEL_WEIGHTS_BUCKET)
                
            LOGGER.info("Training job completed successfully for genre '%s'. Checkpoints saved locally at %s.", opt.genre, opt.checkpoint_dir)

        except Exception as e:
            LOGGER.exception("Training job failed with error: %s", str(e))
            raise RuntimeError(f"Training job failed with error: {str(e)}")
    elif opt.dev:
        raise NotImplementedError("Development mode is not implemented yet. Please set DEV=False for production mode.")
        try:
            # In development mode, use a local dataset path
            local_dataset_path = Path(__file__).resolve().parent / "datasets" / opt.dataset
            if not local_dataset_path.exists():
                raise FileNotFoundError(f"Local dataset path does not exist: {local_dataset_path}")
            if opt.dataset == "Apple":
                opt.metadata_path = local_dataset_path / "metadata.json"
            elif opt.dataset == "groove":
                opt.metadata_path = local_dataset_path / "info.csv"
            else:
                raise ValueError(f"Unsupported dataset '{opt.dataset}' for development mode. Supported: 'Apple', 'groove'")
            opt.checkpoint_dir = Path(__file__).resolve().parent.parent / "training" / "weights" / opt.model / opt.genre
            opt.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            run_training(opt=opt)
            LOGGER.info("Successfully completed training for genre '%s' in development mode. Checkpoints saved locally at %s.", opt.genre, opt.checkpoint_dir)
        except Exception as e:
            LOGGER.exception("Development training job failed with error: %s", str(e))
            raise RuntimeError(f"Development training job failed with error: {str(e)}")

if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass 
    trigger_training()
    exit(0)