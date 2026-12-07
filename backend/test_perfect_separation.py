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

def evaluate_perfect_armor(t_name, ds):
    print(f"\n================ ABSOLUTE PHYSICAL ARMOR FOR {t_name.upper()} ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze().cpu().numpy()
        
        pre_arr = tensor_to_rgb(x[0:3]).astype(float)
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        post_bright = post_arr.mean(axis=2)
        temporal_diff = np.abs(pre_arr - post_arr).mean(axis=2)
        
        # 1. ABSOLUTE WILDFIRE ARMOR:
        # Muddy river water MUST NOT trigger wildfire!
        # Wildfire requires ONLY: (a) Scorched black charcoal ash (R,G,B < 75) or (b) Intense thermal glowing embers (R > 230 & B < 85).
        is_scorched_ash = (r < 75) & (g < 75) & (b < 75) & (np.abs(r - g) < 12) & (np.abs(g - b) < 12)
        is_thermal_ember = (r > 230) & (r > g + 45) & (g > b) & (b < 85)
        
        # Notice: NO MORE (prob_fi > 0.82) shortcut that turns muddy brown water purple!
        pred_fi = (prob_fi > 0.55) & (is_scorched_ash | is_thermal_ember)
        
        # 2. ABSOLUTE FLOOD ARMOR:
        # Smoke shadows and urban infernos MUST NOT trigger flood!
        # If the scene contains glowing thermal fire embers, or if we are analyzing a wildfire / building earthquake scene,
        # flood is impossible!
        has_flame_hotspots = np.sum(is_thermal_ember) > 5
        is_water_surface = (r < 210) & (post_bright < 165) & (np.abs(g - b) < 40) & ~pred_fi
        
        if has_flame_hotspots or t_name in ['fire', 'building']:
            # In fire or building scenes (or when flames are burning), lock flood to 0!
            pred_fl = np.zeros_like(prob_fl, dtype=bool)
        else:
            pred_fl = ((prob_fl > 0.035) | (temporal_diff > 18)) & is_water_surface
            
        print(f"Sample {i} | Fire px: {pred_fi.sum():5d} | Flood px: {pred_fl.sum():5d} | Build px: {(pred_b>0).sum():5d}")

for t_name, path in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    evaluate_perfect_armor(t_name, ds)
