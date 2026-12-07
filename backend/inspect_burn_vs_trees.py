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

print("=== INSPECTING PIXEL RADIOMETRY: BURN SCAR vs TREES vs WATER ===")

ds_fire = MultiDisasterDataset('../data/fire', 'fire')
ds_flood = MultiDisasterDataset('../data/flood', 'flood')

print("\n--- WHAT MAKES REAL BURN SCARS DIFFERENT FROM NORMAL FOREST & WATER? ---")
fire_r_vals = []
fire_g_vals = []
fire_b_vals = []
for i in range(50):
    x, target, _ = ds_fire[i]
    post_arr = tensor_to_rgb(x[3:6]).astype(float)
    gt = (target > 0).cpu().numpy()
    if gt.sum() > 0:
        fire_r_vals.extend(post_arr[:, :, 0][gt].tolist())
        fire_g_vals.extend(post_arr[:, :, 1][gt].tolist())
        fire_b_vals.extend(post_arr[:, :, 2][gt].tolist())

fire_r = np.array(fire_r_vals)
fire_g = np.array(fire_g_vals)
fire_b = np.array(fire_b_vals)

print(f"[TRUE BURN SCARS] N={len(fire_r):,} pixels")
print(f"  Red   -> 95th percentile: {np.percentile(fire_r, 95):.1f}, max: {fire_r.max():.1f}, mean: {fire_r.mean():.1f}")
print(f"  Green -> 95th percentile: {np.percentile(fire_g, 95):.1f}, max: {fire_g.max():.1f}, mean: {fire_g.mean():.1f}")
print(f"  Blue  -> 95th percentile: {np.percentile(fire_b, 95):.1f}, max: {fire_b.max():.1f}, mean: {fire_b.mean():.1f}")
print(f"  (G - R) -> 95th percentile: {np.percentile(fire_g - fire_r, 95):.1f}, mean: {(fire_g - fire_r).mean():.1f}")

flood_r_vals, flood_g_vals, flood_b_vals = [], [], []
for i in range(50):
    x, _, _ = ds_flood[i]
    post_arr = tensor_to_rgb(x[3:6]).astype(float)
    flood_r_vals.extend(post_arr[:, :, 0].flatten().tolist())
    flood_g_vals.extend(post_arr[:, :, 1].flatten().tolist())
    flood_b_vals.extend(post_arr[:, :, 2].flatten().tolist())

fl_r = np.array(flood_r_vals)
fl_g = np.array(flood_g_vals)
fl_b = np.array(flood_b_vals)

print(f"\n[FLOOD & RIVER LANDSCAPES] N={len(fl_r):,} pixels")
print(f"  Red   -> 5th percentile: {np.percentile(fl_r, 5):.1f}, mean: {fl_r.mean():.1f}")
print(f"  Green -> 5th percentile: {np.percentile(fl_g, 5):.1f}, mean: {fl_g.mean():.1f}")
print(f"  (G - R) -> 5th percentile: {np.percentile(fl_g - fl_r, 5):.1f}, mean: {(fl_g - fl_r).mean():.1f}")

# Let's test a simple physical filter on both:
# True burn scars have low overall reflectance (R < 35, G < 40) or intense heat (R > 185, R > G + 30).
# A river valley or green forest is much brighter (> 35) or has Green > Red.
is_burn_or_flame_fire = ((fire_r < 32) & (fire_g < 35) & (fire_b < 40)) | ((fire_r > 180) & (fire_r > fire_g + 25))
is_burn_or_flame_flood = ((fl_r < 32) & (fl_g < 35) & (fl_b < 40)) | ((fl_r > 180) & (fl_r > fl_g + 25))

print(f"\n[TEST RULE: (R < 32 & G < 35 & B < 40) or (R > 180 & R > G + 25)]")
print(f"  True Fire Pixels Retained: {is_burn_or_flame_fire.sum():,} / {len(fire_r):,} ({is_burn_or_flame_fire.mean():.2%})")
print(f"  Flood/River False Alarms:  {is_burn_or_flame_flood.sum():,} / {len(fl_r):,} ({is_burn_or_flame_flood.mean():.2%})")
