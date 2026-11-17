import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from PIL import Image

for t_name, path in [('flood', '../data/flood'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    print(f"\n================ INSPECTING {t_name.upper()} DATA ================ ")
    for i in range(min(5, len(ds))):
        x, _, _ = ds[i]
        # Unnormalize to inspect true RGB arrays of pre and post
        pre_arr = (x[0:3].cpu().numpy() * np.array([0.229, 0.224, 0.225]).reshape(3,1,1) + np.array([0.485, 0.456, 0.406]).reshape(3,1,1)) * 255.0
        post_arr = (x[3:6].cpu().numpy() * np.array([0.229, 0.224, 0.225]).reshape(3,1,1) + np.array([0.485, 0.456, 0.406]).reshape(3,1,1)) * 255.0
        
        # Calculate water index, color tone, and texture variance
        r, g, b = post_arr[0], post_arr[1], post_arr[2]
        std_rgb = post_arr.std(axis=0).mean() # Surface roughness/texture
        green_blue_ratio = (g / (b + 1e-5)).mean()
        diff = np.abs(pre_arr - post_arr).mean() # Temporal structural change
        
        print(f"Sample {i} | Roughness (std): {std_rgb:5.1f} | Temporal Diff: {diff:5.1f} | R mean: {r.mean():4.1f}, G mean: {g.mean():4.1f}, B mean: {b.mean():4.1f}")
