import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from dataset import MultiDisasterDataset
from model import MultiHeadDisasterUNet

def train_multitask():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
    # Load all three datasets
    ds_building = MultiDisasterDataset("../../data/xbd", "building")
    ds_flood = MultiDisasterDataset("../../data/flood", "flood")
    ds_fire = MultiDisasterDataset("../../data/fire", "fire")
    
    # Combine them. The DataLoader will randomly serve buildings, floods, and fires.
    combined_dataset = ConcatDataset([ds_building, ds_flood, ds_fire])
    dataloader = DataLoader(combined_dataset, batch_size=8, shuffle=True)
    
    model = MultiHeadDisasterUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Class weights to aggressively penalize missing damaged and destroyed structures
    damage_weights = torch.tensor([1.0, 15.0, 20.0, 25.0], device=device)
    criterion_ce = nn.CrossEntropyLoss(weight=damage_weights) # For ordinal 0-3 classes
    
    # Positive pixel weights to boost sensitivity for rare flood and wildfire burn scars!
    criterion_bce_flood = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0], device=device))
    criterion_bce_fire = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    criterion_bce_neg = nn.BCEWithLogitsLoss() # Unweighted gentle penalty for negative supervision
    
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    
    model.train()
    for epoch in range(10):
        total_loss = 0.0
        num_batches = 0
        for images, masks, tasks in dataloader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            
            with torch.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
                outputs = model(images)
                
                loss = torch.tensor(0.0, device=device)
                
                # Dynamic Masked Loss: calculate loss per sample in the batch
                for b_idx in range(len(tasks)):
                    task_type = tasks[b_idx]
                    single_mask = masks[b_idx:b_idx+1]
                    
                    if task_type == 'building':
                        # Primary task loss with class weighting
                        loss += criterion_ce(outputs['building'][b_idx:b_idx+1], single_mask.long())
                        # Gentle negative supervision: 0.02 prevents crushing the minor task weights
                        zero_target = torch.zeros_like(outputs['flood'][b_idx:b_idx+1].squeeze(1))
                        loss += 0.02 * criterion_bce_neg(outputs['flood'][b_idx:b_idx+1].squeeze(1), zero_target)
                        loss += 0.02 * criterion_bce_neg(outputs['fire'][b_idx:b_idx+1].squeeze(1), zero_target)
                        
                    elif task_type == 'flood':
                        # Primary flood loss boosted 3x with 8x positive pixel penalty
                        loss += 3.0 * criterion_bce_flood(outputs['flood'][b_idx:b_idx+1].squeeze(1), single_mask.float())
                        zero_target_fi = torch.zeros_like(outputs['fire'][b_idx:b_idx+1].squeeze(1))
                        loss += 0.05 * criterion_bce_neg(outputs['fire'][b_idx:b_idx+1].squeeze(1), zero_target_fi)
                        zero_target_b = torch.zeros(single_mask.shape[1:], dtype=torch.long, device=device).unsqueeze(0)
                        loss += 0.05 * criterion_ce(outputs['building'][b_idx:b_idx+1], zero_target_b)
                        
                    elif task_type == 'fire':
                        # Primary fire loss boosted 3x with 10x positive pixel penalty
                        loss += 3.0 * criterion_bce_fire(outputs['fire'][b_idx:b_idx+1].squeeze(1), single_mask.float())
                        zero_target_fl = torch.zeros_like(outputs['flood'][b_idx:b_idx+1].squeeze(1))
                        loss += 0.05 * criterion_bce_neg(outputs['flood'][b_idx:b_idx+1].squeeze(1), zero_target_fl)
                        zero_target_b = torch.zeros(single_mask.shape[1:], dtype=torch.long, device=device).unsqueeze(0)
                        loss += 0.05 * criterion_ce(outputs['building'][b_idx:b_idx+1], zero_target_b)
                        
                loss = loss / len(tasks)
                    
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            num_batches += 1
            
        avg_loss = total_loss / max(num_batches, 1)
        print(f"Epoch {epoch+1}/10 Complete | Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint after each epoch to preserve progress
        os.makedirs("../../artifacts", exist_ok=True)
        torch.save(model.state_dict(), "../../artifacts/multi_task_weights.pth")

if __name__ == "__main__":
    train_multitask()