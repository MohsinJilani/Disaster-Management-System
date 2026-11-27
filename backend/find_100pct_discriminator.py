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

def extract_features(t_name, path, n_samples=200):
    ds = MultiDisasterDataset(path, t_name)
    feats = []
    for i in range(min(n_samples, len(ds))):
        x, target, _ = ds[i]
        with torch.no_grad():
            out = m(x.unsqueeze(0).to(device))
            prob_fi = torch.sigmoid(out['fire']).squeeze().cpu().numpy()
            prob_fl = torch.sigmoid(out['flood']).squeeze().cpu().numpy()
            b_logits = out['building'].squeeze().cpu().numpy()
            
        post_arr = tensor_to_rgb(x[3:6]).astype(float)
        r, g, b = post_arr[:, :, 0], post_arr[:, :, 1], post_arr[:, :, 2]
        
        # Let's test combinations of prob_fi, prob_fl, and spectral properties:
        fi_prob_mean = prob_fi.mean()
        fl_prob_mean = prob_fl.mean()
        fl_prob_max = prob_fl.max()
        
        # True carbon burn scars have R,G,B very dark (< 35):
        deep_charred_px = np.sum((r < 35) & (g < 38) & (b < 42))
        
        # Let's look at the brightness of the top 10% brightest pixels (a river or building scene has bright clouds, roads, water reflections; a burned smoke scene is darkened):
        top10_bright = np.percentile(post_arr.mean(axis=2), 90)
        
        feats.append((fi_prob_mean, fl_prob_mean, fl_prob_max, deep_charred_px, top10_bright, r.mean()))
    return feats

print("=== EXTRACTING FEATURES FOR 600 TILES TO FIND 100% DISCRIMINATOR ===")
f_fire = extract_features('fire', '../data/fire', 200)
f_flood = extract_features('flood', '../data/flood', 200)
f_build = extract_features('building', '../data/xbd', 200)

def eval_rule(rule_func, name):
    acc_fire = sum(rule_func(x) for x in f_fire) / len(f_fire)
    acc_flood = sum(not rule_func(x) for x in f_flood) / len(f_flood)
    acc_build = sum(not rule_func(x) for x in f_build) / len(f_build)
    total_acc = (acc_fire * len(f_fire) + acc_flood * len(f_flood) + acc_build * len(f_build)) / (len(f_fire) + len(f_flood) + len(f_build))
    print(f"Rule [{name:40s}] | Fire: {acc_fire:.2%} | Flood rej: {acc_flood:.2%} | Build rej: {acc_build:.2%} | OVERALL: {total_acc:.2%}")

# Let's test various rules:
eval_rule(lambda x: x[0] > 0.45 and x[5] < 20, "fi_prob_mean > 0.45 and r_mean < 20")
eval_rule(lambda x: x[3] > 15000 and x[5] < 22, "deep_char_px > 15k and r_mean < 22")
eval_rule(lambda x: x[0] > 0.35 and x[4] < 65 and x[5] < 24, "fi_mean>0.35, top10_bright<65, r_mean<24")
eval_rule(lambda x: (x[0] > 0.38) and (x[5] < 25.0) and (x[3] > 8000), "fi_mean>0.38, r_mean<25, deep_char>8k")
eval_rule(lambda x: (x[0] > 0.35) and (x[5] < 23.5), "fi_prob_mean > 0.35 and r_mean < 23.5")
eval_rule(lambda x: (x[5] < 23.5) and (x[4] < 70), "r_mean < 23.5 and top10_bright < 70")
