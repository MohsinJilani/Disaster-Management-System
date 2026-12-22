import os
import sys
import torch

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet


def evaluate_model(samples_per_task: int = 3):
    """Run multi-head evaluation across flood, wildfire, and building damage datasets."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights_path = os.path.join(PROJECT_ROOT, "artifacts", "multi_task_weights.pth")

    model = MultiHeadDisasterUNet().to(device)
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        print(f"[INFO] Loaded checkpoint: {weights_path} (device={device})")
    else:
        print(f"[WARN] Checkpoint not found at {weights_path}; evaluating initialized weights.")
    model.eval()

    task_datasets = [
        ("flood", os.path.join(PROJECT_ROOT, "data", "flood")),
        ("fire", os.path.join(PROJECT_ROOT, "data", "fire")),
        ("building", os.path.join(PROJECT_ROOT, "data", "xbd")),
    ]

    for t_name, ds_path in task_datasets:
        if not os.path.exists(ds_path):
            print(f"[SKIP] Dataset directory not found for '{t_name}': {ds_path}")
            continue
        ds = MultiDisasterDataset(ds_path, t_name)
        print(f"\n--- Testing {min(samples_per_task, len(ds))} Samples from {t_name.upper()} ---")
        for i in range(min(samples_per_task, len(ds))):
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
