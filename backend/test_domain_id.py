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
    print(f"\n================ DOMAIN SIGNATURE FOR {t_name.upper()} ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze().cpu().numpy()
        
        pre_arr = tensor_to_rgb(x[0:3]).astype(float)
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        
        # What distinguishes genuine Flood scenes from xBD Buildings and HLS Wildfire?
        # Let's inspect: prob_fl mean/max, prob_fi mean/max, prob_b max, and RGB statistics
        print(f"Sample {i} | fl_mean: {prob_fl.mean():.4f}, fl_max: {prob_fl.max():.4f} | fi_mean: {prob_fi.mean():.4f}, fi_max: {prob_fi.max():.4f} | b_dmg_px: {(pred_b>0).sum():4d} | POST brightness: {post_arr.mean():.1f}")
