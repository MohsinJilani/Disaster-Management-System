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

print("=== INSPECTING REAL FIRE vs REAL FLOOD RADOMETRIC & NEURAL PROFILE ===")

ds_fire = MultiDisasterDataset('../data/fire', 'fire')
ds_flood = MultiDisasterDataset('../data/flood', 'flood')

print("\n--- TOP 5 FIRE SAMPLES ---")
for i in range(min(5, len(ds_fire))):
    x, target, _ = ds_fire[i]
    with torch.no_grad():
        out = m(x.unsqueeze(0).to(device))
        prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
        prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
    post_arr = tensor_to_rgb(x[3:6]).astype(float)
    r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
    print(f"Fire sample {i} | target fire px: {int(target.sum()):5d} | prob_fi max: {prob_fi.max():.3f}, mean: {prob_fi.mean():.3f} | r mean: {r.mean():.1f}")

print("\n--- TOP 5 FLOOD SAMPLES ---")
for i in range(min(5, len(ds_flood))):
    x, target, _ = ds_flood[i]
    with torch.no_grad():
        out = m(x.unsqueeze(0).to(device))
        prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
        prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
    post_arr = tensor_to_rgb(x[3:6]).astype(float)
    r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
    print(f"Flood sample {i} | target flood px: {int(target.sum()):5d} | prob_fi max: {prob_fi.max():.3f}, prob_fl max: {prob_fl.max():.3f} | r mean: {r.mean():.1f}")
