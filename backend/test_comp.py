import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet

device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = MultiHeadDisasterUNet().to(device)
m.load_state_dict(torch.load('../artifacts/multi_task_weights.pth', map_location=device, weights_only=True))
m.eval()

ds_fl = MultiDisasterDataset('../data/flood', 'flood')
print("\n--- TRUE FLOODED SAMPLES ONLY ---")
count = 0
for i in range(len(ds_fl)):
    x, target, _ = ds_fl[i]
    if target.sum() > 0:
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            fl_arr = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            target_arr = target.cpu().numpy()
        flooded_pixels_prob = fl_arr[target_arr > 0]
        dry_pixels_prob = fl_arr[target_arr == 0]
        print(f"Sample {i} (target={target.sum():.0f}) -> Flooded area mean prob: {flooded_pixels_prob.mean():.4f}, max: {flooded_pixels_prob.max():.4f} | Dry area max: {dry_pixels_prob.max():.4f}")
        count += 1
        if count >= 10:
            break
