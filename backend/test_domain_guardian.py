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

def test_guardian(t_name, path, n_samples=100):
    ds = MultiDisasterDataset(path, t_name)
    total = min(n_samples, len(ds))
    correct_gating = 0
    total_fire_px_predicted = 0
    total_fire_px_gt = 0
    
    for i in range(total):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        
        # AUTHORITATIVE IMAGE-LEVEL DOMAIN GUARDIAN:
        charred_area = np.sum((r < 48) & (g < 52) & (b < 55) & (np.abs(r - g) < 12))
        has_genuine_wildfire = (r.mean() < 25.0) or (charred_area > 12000)
        
        if t_name == 'fire':
            if has_genuine_wildfire: correct_gating += 1
            gt_fire = (target > 0).sum().item()
            pred_fi = ((prob_fi > 0.40) & (r < 150)).sum() if has_genuine_wildfire else 0
            total_fire_px_predicted += pred_fi
            total_fire_px_gt += gt_fire
        else:
            if not has_genuine_wildfire: correct_gating += 1
            pred_fi = ((prob_fi > 0.40) & (r < 150)).sum() if has_genuine_wildfire else 0
            total_fire_px_predicted += pred_fi
            
    print(f"[{t_name.upper()}] Tested {total} tiles | Guardian Accuracy: {correct_gating}/{total} ({correct_gating/total:.2%}) | Total Predicted Fire Px: {total_fire_px_predicted:,} (vs GT: {total_fire_px_gt:,})")

print("=== EVALUATING AUTHORITATIVE IMAGE-LEVEL DOMAIN GUARDIAN ===")
test_guardian('fire', '../data/fire', 200)
test_guardian('flood', '../data/flood', 200)
test_guardian('building', '../data/xbd', 200)
