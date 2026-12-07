import torch, numpy as np
from ml.dataset import MultiDisasterDataset
from ml.model import MultiHeadDisasterUNet
from PIL import Image

device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = MultiHeadDisasterUNet().to(device)
m.load_state_dict(torch.load('../artifacts/multi_task_weights.pth', map_location=device, weights_only=True))
m.eval()

# Un-normalization helper to get approximate RGB uint8 array from post tensor
def tensor_to_rgb(tensor):
    # tensor shape (3, H, W)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    arr = tensor.cpu().numpy() * std + mean
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return np.transpose(arr, (1, 2, 0)) # (H, W, 3)

for t_name, path in [('flood', '../data/flood'), ('fire', '../data/fire'), ('building', '../data/xbd')]:
    ds = MultiDisasterDataset(path, t_name)
    print(f"\n================ TESTING SPECTRAL GUARDRAILS ON {t_name.upper()} ================")
    for i in range(min(5, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            pred_b = torch.argmax(out['building'], dim=1).squeeze().cpu().numpy()
        
        arr = tensor_to_rgb(x[3:6])
        # Spectral Guardrail:
        # A pixel cannot be wildfire burn/flame unless it matches scorched earth (dark ash, brightness < 85)
        # or active glowing fire hotspot (Red > 165 & Red > Green + 30). This stops muddy brown rivers from triggering fire!
        is_burn_or_flame = (arr.mean(axis=2) < 85) | ((arr[:, :, 0] > 165) & (arr[:, :, 0] > arr[:, :, 1] + 30))
        pred_fi = (prob_fi > 0.70) & is_burn_or_flame
        
        # Flood Detection: activate above conservative baseline (>0.065) while enforcing exclusion against true burns
        pred_fl = (prob_fl > 0.065) & ~pred_fi & ~is_burn_or_flame
        
        print(f"Sample {i} | Fire px: {pred_fi.sum():4d} (Raw >0.7: {(prob_fi>0.7).sum():4d}) | Flood px: {pred_fl.sum():4d}")
