"""Deterministic checkpoint evaluation across flood, wildfire, and building damage datasets."""

from pathlib import Path
import random
import sys

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet

RELEASE_WEIGHTS_URL = "https://github.com/MohsinJilani/Disaster-Management-System/releases"


def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch/cuDNN for reproducible evaluation.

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


def evaluate_model(samples_per_task: int = 3, seed: int = 42) -> None:
    """Evaluate `MultiHeadDisasterUNet` head activations across available local hazard datasets.

    Args:
        samples_per_task: Number of tiles to inspect per hazard dataset.
        seed: Random seed for deterministic evaluation behavior.
    """
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights_path = PROJECT_ROOT / "artifacts" / "multi_task_weights.pth"

    model = MultiHeadDisasterUNet().to(device)
    if weights_path.is_file():
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        print(f"[INFO] Loaded checkpoint: {weights_path} (device={device})")
    else:
        print(
            f"[WARNING] Checkpoint not found at '{weights_path}'. "
            f"Download 'multi_task_weights.pth' from GitHub Releases ({RELEASE_WEIGHTS_URL}) "
            f"and place it in 'artifacts/multi_task_weights.pth'. Evaluating initialized weights."
        )
    model.eval()

    task_datasets = [
        ("flood", PROJECT_ROOT / "data" / "flood"),
        ("fire", PROJECT_ROOT / "data" / "fire"),
        ("building", PROJECT_ROOT / "data" / "xbd"),
    ]

    for t_name, ds_path in task_datasets:
        if not ds_path.exists():
            print(f"[SKIP] Dataset directory not found for '{t_name}': {ds_path}")
            continue
        ds = MultiDisasterDataset(ds_path, t_name)
        num_to_run = min(samples_per_task, len(ds))
        print(f"\n--- Testing {num_to_run} Samples from {t_name.upper()} ---")
        for i in range(num_to_run):
            x, target, task = ds[i]
            with torch.no_grad():
                out = model(x.unsqueeze(0).to(device))
                fl_max = torch.sigmoid(out["flood"]).max().item()
                fi_max = torch.sigmoid(out["fire"]).max().item()
                fi_mean = torch.sigmoid(out["fire"]).mean().item()
                b_max = torch.argmax(out["building"], dim=1).max().item()
            print(
                f"[{t_name}] Sample {i} -> Flood max: {fl_max:.4f} | "
                f"Fire max: {fi_max:.4f} (mean: {fi_mean:.4f}) | Build max: {b_max}"
            )


if __name__ == "__main__":
    evaluate_model()
