"""Reproducible multi-task training loop with Dynamic Masked Loss and CUDA Automatic Mixed Precision."""

from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

# Resolve repository paths relative to this file so training runs cleanly from any working directory
ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet


def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch/cuDNN for reproducible runs.

    Args:
        seed: Integer random seed (default: 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_multitask(epochs: int = 10, batch_size: int = 8, lr: float = 1e-4, seed: int = 42) -> None:
    """Train `MultiHeadDisasterUNet` jointly across xBD, SpaceNet 8 flood, and NASA HLS wildfire datasets.

    Uses per-sample Dynamic Masked Loss:
      - Active hazard head receives class-weighted CrossEntropy (`building`) or pos-weighted BCE (`flood`/`fire`).
      - Inactive hazard heads receive low-weight negative supervision (`0.02`-`0.05`) against zero targets
        to suppress cross-domain false activations without overwhelming minority-task gradients.

    Args:
        epochs: Number of full training passes over the concatenated dataset.
        batch_size: Mini-batch size across interleaved hazard samples.
        lr: AdamW learning rate.
        seed: Deterministic seed passed to `set_seed` and `DataLoader` shuffle generator.
    """
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')

    data_dir = PROJECT_ROOT / "data"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    weights_path = artifacts_dir / "multi_task_weights.pth"

    ds_building = MultiDisasterDataset(data_dir / "xbd", "building")
    ds_flood = MultiDisasterDataset(data_dir / "flood", "flood")
    ds_fire = MultiDisasterDataset(data_dir / "fire", "fire")

    combined_dataset = ConcatDataset([ds_building, ds_flood, ds_fire])
    shuffle_gen = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True, generator=shuffle_gen)

    model = MultiHeadDisasterUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Inverse-frequency class weights for ordinal xBD structural damage (0: background/intact -> 3: destroyed)
    damage_weights = torch.tensor([1.0, 15.0, 20.0, 25.0], device=device)
    criterion_ce = nn.CrossEntropyLoss(weight=damage_weights)

    # Positive-pixel weights compensate for sparse inundated water and burn-scar foreground ratios
    criterion_bce_flood = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0], device=device))
    criterion_bce_fire = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    criterion_bce_neg = nn.BCEWithLogitsLoss()

    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0
        for images, masks, tasks in dataloader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()

            with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                outputs = model(images)
                loss = torch.tensor(0.0, device=device)

                # Route each sample in the mixed batch to its ground-truth task head + gentle negative heads
                for b_idx in range(len(tasks)):
                    task_type = tasks[b_idx]
                    single_mask = masks[b_idx:b_idx + 1]

                    if task_type == 'building':
                        loss += criterion_ce(outputs['building'][b_idx:b_idx + 1], single_mask.long())
                        zero_target = torch.zeros_like(outputs['flood'][b_idx:b_idx + 1].squeeze(1))
                        loss += 0.02 * criterion_bce_neg(outputs['flood'][b_idx:b_idx + 1].squeeze(1), zero_target)
                        loss += 0.02 * criterion_bce_neg(outputs['fire'][b_idx:b_idx + 1].squeeze(1), zero_target)

                    elif task_type == 'flood':
                        loss += 3.0 * criterion_bce_flood(outputs['flood'][b_idx:b_idx + 1].squeeze(1), single_mask.float())
                        zero_target_fi = torch.zeros_like(outputs['fire'][b_idx:b_idx + 1].squeeze(1))
                        loss += 0.05 * criterion_bce_neg(outputs['fire'][b_idx:b_idx + 1].squeeze(1), zero_target_fi)
                        zero_target_b = torch.zeros(single_mask.shape[1:], dtype=torch.long, device=device).unsqueeze(0)
                        loss += 0.05 * criterion_ce(outputs['building'][b_idx:b_idx + 1], zero_target_b)

                    elif task_type == 'fire':
                        loss += 3.0 * criterion_bce_fire(outputs['fire'][b_idx:b_idx + 1].squeeze(1), single_mask.float())
                        zero_target_fl = torch.zeros_like(outputs['flood'][b_idx:b_idx + 1].squeeze(1))
                        loss += 0.05 * criterion_bce_neg(outputs['flood'][b_idx:b_idx + 1].squeeze(1), zero_target_fl)
                        zero_target_b = torch.zeros(single_mask.shape[1:], dtype=torch.long, device=device).unsqueeze(0)
                        loss += 0.05 * criterion_ce(outputs['building'][b_idx:b_idx + 1], zero_target_b)

                loss = loss / len(tasks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch + 1}/{epochs} Complete | Average Loss: {avg_loss:.4f}")

        artifacts_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights_path)


if __name__ == "__main__":
    train_multitask()
