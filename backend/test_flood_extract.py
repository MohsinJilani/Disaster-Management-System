import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet

device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = MultiHeadDisasterUNet().to(device)
m.load_state_dict(torch.load('../artifacts/multi_task_weights.pth', map_location=device, weights_only=True))
m.eval()

for t_name, path in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    print(f"\n================ {t_name.upper()} DATASET ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze().cpu().numpy()
        
        is_wildfire_scene = prob_fi.mean() > 0.35
        if is_wildfire_scene:
            pred_fi = prob_fi > 0.55
            pred_fl = np.zeros_like(pred_fi, dtype=bool)
        else:
            pred_fi = (prob_fi > 0.94) & (prob_fi > prob_fl * 3.0)
            pred_fl = (prob_fl > 0.048) & ~pred_fi
            
        print(f"Sample {i} | is_wildfire: {is_wildfire_scene} | Fire px: {pred_fi.sum()} | Flood px: {pred_fl.sum()} | Build max: {pred_b.max()}")
