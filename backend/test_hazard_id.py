import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet
from PIL import Image

device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = MultiHeadDisasterUNet().to(device)
m.load_state_dict(torch.load('../artifacts/multi_task_weights.pth', map_location=device, weights_only=True))
m.eval()

for name, p in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(p, name)
    print(f"\n================ {name.upper()} ================")
    for i in range(min(3, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze(0).cpu().numpy()
        
        # Check optical image properties from post tensor
        # Reverse normalization to inspect approximate RGB values
        post_tensor = x[3:6].cpu().numpy()
        mean_r = post_tensor[0].mean()
        mean_g = post_tensor[1].mean()
        mean_b = post_tensor[2].mean()
        print(f"Sample {i} | fl_max: {prob_fl.max():.4f}, fl_95: {np.percentile(prob_fl, 95):.4f} | fi_max: {prob_fi.max():.4f}, fi_mean: {prob_fi.mean():.4f} | b_max: {pred_b.max()} | RGB means: R={mean_r:.2f}, G={mean_g:.2f}, B={mean_b:.2f}")
