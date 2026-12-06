import torch
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet

device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = MultiHeadDisasterUNet().to(device)
m.load_state_dict(torch.load('../artifacts/multi_task_weights.pth', map_location=device, weights_only=True))
m.eval()

for t_name, ds_path in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(ds_path, t_name)
    print(f"\n--- Testing 3 Samples from {t_name.upper()} ---")
    for i in range(min(3, len(ds))):
        x, target, task = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            fl_max = torch.sigmoid(out['flood']).max().item()
            fi_max = torch.sigmoid(out['fire']).max().item()
            fi_mean = torch.sigmoid(out['fire']).mean().item()
            b_max = torch.argmax(out['building'], dim=1).max().item()
        print(f"[{t_name}] Sample {i} -> Flood max: {fl_max:.4f} | Fire max: {fi_max:.4f} (mean: {fi_mean:.4f}) | Build max: {b_max}")
