import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet
from PIL import Image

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

def test_guardrails(t_name, ds):
    print(f"\n================ PHYSICAL GUARDRAIL VERIFICATION FOR {t_name.upper()} ================")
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
        
        pre_bright = pre_arr.mean(axis=2)
        post_bright = post_arr.mean(axis=2)
        temp_diff = np.abs(pre_arr - post_arr).mean(axis=2)
        
        # 1. NEW ABSOLUTE PHYSICAL FIRE GUARDRAIL:
        # A wildfire must NEVER activate on brown muddy river water or normal vegetation, no matter how high prob_fi is!
        # True fire requires: (a) Scorched black ash (R, G, B all < 75) OR (b) Active glowing inferno flames (R > 220, R >> G, B < 120).
        is_scorched_ash = (r < 75) & (g < 75) & (b < 75) & (np.abs(r - g) < 15) & (np.abs(g - b) < 15)
        is_active_flame = (r > 215) & (r > g + 40) & (g > b) & (b < 120)
        
        # If the scene has massive water features or high flood logits without any glowing flame spots, force fire to 0.
        has_thermal_hotspots = np.sum(is_active_flame) > 5
        pred_fi = (prob_fi > 0.60) & (is_scorched_ash | is_active_flame)
        
        # 2. NEW ABSOLUTE PHYSICAL FLOOD GUARDRAIL:
        # A flood must NEVER activate on urban wildfire smoke, flame zones, or dry city roofs!
        # If active thermal flames exist in the scene, or if the surface is bright reflective concrete/earth (R > 200), flood is impossible.
        is_water_surface = (r < 200) & (post_bright < 165) & (np.abs(g - b) < 45) & ~pred_fi
        
        if has_thermal_hotspots:
            # Active fire inferno scene! Mute flood entirely!
            pred_fl = np.zeros_like(prob_fl, dtype=bool)
        else:
            pred_fl = (prob_fl > 0.05) & is_water_surface & ~pred_fi
            
        print(f"Sample {i} | Fire px: {pred_fi.sum():5d} | Flood px: {pred_fl.sum():5d} | Hotspots: {has_thermal_hotspots}")

for t_name, path in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    test_guardrails(t_name, ds)
