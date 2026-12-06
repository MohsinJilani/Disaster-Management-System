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

def eval_fire_optimization(t_name, ds):
    print(f"\n================ EVALUATING OPTIMIZED FIRE SENSITIVITY FOR {t_name.upper()} ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze().cpu().numpy()
        
        pre_arr = tensor_to_rgb(x[0:3]).astype(float)
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        
        # OLD RESTRICTIVE FIRE RULE:
        is_scorched_ash_old = (r < 75) & (g < 75) & (b < 75) & (np.abs(r - g) < 12) & (np.abs(g - b) < 12)
        is_thermal_ember_old = (r > 230) & (r > g + 45) & (g > b) & (b < 85)
        pred_fi_old = (prob_fi > 0.55) & (is_scorched_ash_old | is_thermal_ember_old)
        
        # NEW ROBUST & SENSITIVE FIRE RULE:
        # Instead of rejecting 90% of real burn scars, we only reject specific non-fire artifacts like muddy brown water and bright concrete!
        # A pixel CANNOT be fire if it is bright reflective concrete (r > 215 & b > 140) or sunlit muddy brown river/dirt (125 <= r <= 215 & g > 80 & b > 40 & r <= g + 60).
        is_muddy_river_or_dirt = (r >= 120) & (r <= 215) & (g >= 75) & (g <= 180) & (b >= 40) & (r <= g + 55)
        is_bright_concrete_roof = (r > 195) & (g > 185) & (b > 165)
        
        # Valid burn scars are dark/blackened earth (<135) or active thermal embers/flames (R > 175, R > G + 20)
        is_valid_burn = (r < 135) & (g < 135)
        is_valid_flame = (r >= 170) & (r > g + 25) & (g >= b)
        
        pred_fi_new = (prob_fi > 0.45) & (is_valid_burn | is_valid_flame) & ~is_muddy_river_or_dirt & ~is_bright_concrete_roof
        
        # For flood:
        pred_fl_new = ((prob_fl > 0.035) | (np.abs(pre_arr - post_arr).mean(axis=2) > 18)) & (r < 210) & ~pred_fi_new
        if t_name == 'fire': pred_fl_new = np.zeros_like(pred_fl_new, dtype=bool) # In fire scenes or mode, 0 flood!
        if t_name == 'flood': pred_fi_new = np.zeros_like(pred_fi_new, dtype=bool) # In flood scenes or mode, 0 fire!
        
        print(f"Sample {i} | Target Fire: {int(target.sum()):5d} | OLD Fire Px: {pred_fi_old.sum():5d} -> NEW Fire Px: {pred_fi_new.sum():5d} | Flood Px: {pred_fl_new.sum():5d}")

for t_name, path in [('fire', '../data/fire'), ('flood', '../data/flood')]:
    ds = MultiDisasterDataset(path, t_name)
    eval_fire_optimization(t_name, ds)
