import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet

device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = MultiHeadDisasterUNet().to(device)
m.load_state_dict(torch.load('../artifacts/multi_task_weights.pth', map_location=device, weights_only=True))
m.eval()

def tensor_to_rgb(tensor):
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    arr = tensor.cpu().numpy() * std + mean
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return np.transpose(arr, (1, 2, 0))

def harvest_stats(t_name, path, n_samples=30):
    ds = MultiDisasterDataset(path, t_name)
    stats = []
    for i in range(min(n_samples, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            b_logits = out['building'].squeeze().cpu().numpy()
            b_max_logit = b_logits.max()
            
        pre_arr = tensor_to_rgb(x[0:3]).astype(float)
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        pre_r, pre_g, pre_b = pre_arr[:, :, 0], pre_arr[:, :, 1], pre_arr[:, :, 2]
        
        # Calculate radiometric features:
        # NGRDI (Normalized Green Red Difference Index - measures vegetation health vs burn)
        ngrdi_post = (g - r) / (g + r + 1e-5)
        ngrdi_pre = (pre_g - pre_r) / (pre_g + pre_r + 1e-5)
        
        # Thermal hotspot count:
        thermal_hotspots = np.sum((r > 180) & (r > g + 30) & (g > b - 15))
        
        # Charred ash area (very dark, neutral color):
        charred_area = np.sum((r < 45) & (g < 50) & (b < 55) & (np.abs(r-g) < 10))
        
        # Muddy water / river area:
        water_area = np.sum((r >= 80) & (r <= 215) & (g >= 70) & (b >= 40) & (post_arr.mean(axis=2) > 60))
        
        stats.append({
            "fi_prob_max": prob_fi.max(),
            "fi_prob_mean": prob_fi.mean(),
            "fl_prob_max": prob_fl.max(),
            "fl_prob_mean": prob_fl.mean(),
            "thermal_hotspots": thermal_hotspots,
            "charred_area": charred_area,
            "ngrdi_post_mean": ngrdi_post.mean(),
            "ngrdi_diff_mean": (ngrdi_pre - ngrdi_post).mean(),
            "r_mean": r.mean(),
            "g_mean": g.mean(),
            "b_mean": b.mean()
        })
    return stats

fire_stats = harvest_stats('fire', '../data/fire')
flood_stats = harvest_stats('flood', '../data/flood')
b_stats = harvest_stats('building', '../data/xbd')

def print_summary(name, s_list):
    print(f"\n--- SUMMARY FOR {name.upper()} (N={len(s_list)}) ---")
    for k in ["fi_prob_mean", "fl_prob_max", "thermal_hotspots", "charred_area", "ngrdi_post_mean", "ngrdi_diff_mean", "r_mean"]:
        vals = [d[k] for d in s_list]
        print(f"  {k:18s} -> min: {min(vals):8.3f}, max: {max(vals):8.3f}, mean: {np.mean(vals):8.3f}")

print_summary("fire", fire_stats)
print_summary("flood", flood_stats)
print_summary("building", b_stats)
