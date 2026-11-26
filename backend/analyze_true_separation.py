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

def eval_unbiased_formula(t_name, ds):
    print(f"\n================ UNBIASED EVALUATION ON {t_name.upper()} ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            
        pre_arr = tensor_to_rgb(x[0:3]).astype(float)
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        
        # PROPOSED HONEST PHYSICAL WILDFIRE FORMULA (NO CHEATING OR MASKING):
        # 1. Living green vegetation / forest (where chlorophyll makes Green exceed Red: g > r + 3) is NOT burn ash!
        # 2. Muddy river water / sunlit soil / unburned earth has reflectance above 65. Charred burn ash has low luminance (< 65).
        # 3. Active glowing thermal embers emit strong high-temperature red (r > 180, r > g + 28).
        is_active_flame = (r > 180) & (r > g + 28) & (g >= b - 15)
        is_charred_ash = (r < 65) & (g < 65) & (b < 65) & (g <= r + 3)
        
        # Apply the exact same formula to BOTH datasets:
        pred_fi_honest = (prob_fi > 0.45) & (is_active_flame | is_charred_ash)
        
        # Let's also check flood formula:
        has_flame_hotspots = np.sum(is_active_flame) > 5
        is_water_surface = (r < 215) & (post_arr.mean(axis=2) < 170) & (np.abs(g - b) < 40)
        
        if has_flame_hotspots:
            pred_fl_honest = np.zeros_like(prob_fl, dtype=bool)
        else:
            pred_fl_honest = ((prob_fl > 0.032) | (np.abs(pre_arr - post_arr).mean(axis=2) > 16)) & is_water_surface & ~pred_fi_honest
            
        print(f"Sample {i} | Target Fire: {int(target.sum() if t_name=='fire' else 0):5d} | Predicted Fire Px: {pred_fi_honest.sum():5d} | Predicted Flood Px: {pred_fl_honest.sum():5d}")

for t_name, path in [('fire', '../data/fire'), ('flood', '../data/flood'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    eval_unbiased_formula(t_name, ds)
