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
    return np.transpose(arr, (1, 2, 0)) # (H, W, 3)

for t_name, path in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    print(f"\n================ TESTING ENHANCED FLOOD INUNDATION ON {t_name.upper()} ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze().cpu().numpy()
        
        pre_arr = tensor_to_rgb(x[0:3]).astype(float)
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r_post, g_post, b_post = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        
        brightness_pre = pre_arr.mean(axis=2)
        brightness_post = post_arr.mean(axis=2)
        diff_brightness = brightness_pre - brightness_post
        
        # Fire Guardrails:
        is_true_burn = (r_post < 85) & (g_post < 85) & (b_post < 85)
        is_thermal_flame = (r_post > 175) & (r_post > g_post + 35) & (g_post > b_post - 10)
        pred_fi = (prob_fi > 0.65) & (is_true_burn | is_thermal_flame)
        
        # Flood Guardrail & Change Integration:
        # Require actual water physical characteristics in post image (darker texture, R < 175, not active fire)
        is_water_profile = (r_post < 175) & (brightness_post < 145) & ~pred_fi & ~(is_true_burn & (prob_fi > 0.85))
        # Activate where U-Net senses flood structure (>0.045) OR significant surface darkening occurs (>15 units)
        enhanced_flood_mask = ((prob_fl > 0.048) | (diff_brightness > 20)) & is_water_profile & ~pred_fi
        
        print(f"Sample {i} | Fire px: {pred_fi.sum():5d} | Enhanced Flood px: {enhanced_flood_mask.sum():5d} | Build max: {pred_b.max()}")
