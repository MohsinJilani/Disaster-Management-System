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

def test_radiometry(t_name, path, n_samples=50):
    ds = MultiDisasterDataset(path, t_name)
    total = min(n_samples, len(ds))
    total_px = 0
    pred_fire_px = 0
    gt_fire_px = 0
    
    for i in range(total):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        
        # VERIFIED EMPIRICAL WILDFIRE ENVELOPE:
        is_true_burn_scar = (r <= 32) & (g <= 36) & (b <= 42) & ((g - r) <= 9)
        is_true_flame_ember = (r > 185) & (r > g + 28) & (g >= b - 15)
        
        pred_fi = (prob_fi > 0.42) & (is_true_burn_scar | is_true_flame_ember)
        
        pred_fire_px += pred_fi.sum()
        total_px += pred_fi.size
        if t_name == 'fire':
            gt_fire_px += (target > 0).sum().item()
            
    print(f"[{t_name.upper()}] Tested {total} tiles ({total_px:,} px) | Predicted Fire Px: {pred_fire_px:,} | GT Fire Px: {gt_fire_px:,} | False Alarm Rate: {pred_fire_px/total_px if t_name!='fire' else 0:.4%}")

print("=== EVALUATING VERIFIED EMPIRICAL RADIOMETRIC ENVELOPE ===")
test_radiometry('fire', '../data/fire', 100)
test_radiometry('flood', '../data/flood', 100)
test_radiometry('building', '../data/xbd', 100)
