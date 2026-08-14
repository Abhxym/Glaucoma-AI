import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import timm
import cv2
import matplotlib.pyplot as plt
import numpy as np

from models.deep_classifier import DeepGlaucomaClassifier
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss
        return focal_loss.mean()

class ClassificationDataset(Dataset):
    """Dataset for image classification (Healthy vs Glaucoma) with pre-cropped optic disc ROIs."""
    def __init__(self, image_paths, labels, detector, transform=None):
        self.images = []
        self.labels = labels
        self.transform = transform
        
        print(f"Pre-cropping optic disc ROIs for {len(image_paths)} images...")
        from data.dataset import crop_roi
        
        for path in tqdm(image_paths, desc="Cropping ROIs"):
            img = cv2.imread(path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            bbox = detector.detect(path)
            if bbox is None:
                # Fallback to center crop
                h, w = img_rgb.shape[:2]
                cx, cy = w // 2, h // 2
                size = min(h, w) // 2
                bbox = [max(0, cx - size), max(0, cy - size), min(w, cx + size), min(h, cy + size)]
                
            roi = crop_roi(img_rgb, bbox)
            roi_resized = cv2.resize(roi, (256, 256))
            self.images.append(roi_resized)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform:
            img = self.transform(image=img)["image"]
        return img, self.labels[idx]

def train_deep_classifier(cfg: dict, train_images, train_labels, val_images, val_labels, device: str = "cuda"):
    """
    Trains the DeepGlaucomaClassifier (EfficientNet + Attention) with Early Stopping and Graphs.
    """
    from data.dataset import LABELED_TRANSFORMS, EVAL_TRANSFORMS
    from models.yolo_detector import DiscDetector
    
    # Load detector
    detector_path = os.path.normpath(cfg.get("yolo", {}).get("weights_path", "yolov8n.pt"))
    detector = DiscDetector(detector_path)
    
    train_ds = ClassificationDataset(train_images, train_labels, detector, transform=LABELED_TRANSFORMS)
    val_ds = ClassificationDataset(val_images, val_labels, detector, transform=EVAL_TRANSFORMS)
    
    # Force perfectly balanced training using WeightedRandomSampler
    from torch.utils.data import WeightedRandomSampler
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_labels), replacement=True)
    
    # Pre-cropped in-memory data has no disk I/O, serial num_workers=0 is fastest and safest
    train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)
    
    model = DeepGlaucomaClassifier(backbone_name="efficientnet_b3", pretrained=True).to(device)
    
    # Regularization: Weight decay is already included here (AdamW)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    criterion = FocalLoss(gamma=2.0)
    
    save_path = os.path.normpath(cfg.get("deep_classifier", {}).get("weights_path", "checkpoints/deep_classifier.pt"))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    best_acc = 0.0
    epochs = 30
    patience = 5
    trigger_times = 0
    
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }
    
    all_probs = []
    all_labels = []
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in tqdm(train_loader, desc=f"Deep Classifier Train {epoch+1}/{epochs}"):
            images, labels = images.to(device), labels.to(device)
            
            probs, _ = model(images)
            loss = criterion(probs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = probs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        train_acc = 100. * correct / total
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        epoch_probs = []
        epoch_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                probs, _ = model(images)
                loss = criterion(probs, labels)
                
                val_loss += loss.item()
                _, predicted = probs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                epoch_probs.extend(probs[:, 1].cpu().numpy()) # Probability of glaucoma
                epoch_labels.extend(labels.cpu().numpy())
                
        val_acc = 100. * correct / total
        
        history["train_loss"].append(train_loss/len(train_loader))
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss/len(val_loader))
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
        # Early Stopping check
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved (Acc={best_acc:.2f}%)")
            trigger_times = 0
            all_probs = epoch_probs # Save the best epoch's probabilities
            all_labels = epoch_labels
        else:
            trigger_times += 1
            print(f"  Early stopping trigger times: {trigger_times}/{patience}")
            if trigger_times >= patience:
                print("Early stopping triggered!")
                break
                
    # Plot Confidence Graphs
    plt.figure(figsize=(12, 5))
    
    # 1. Loss and Accuracy Curves
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Loss History")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.title("Accuracy History")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("checkpoints/training_history.png")
    plt.close()
    
    # 2. Confidence Histogram for Best Model
    if all_probs:
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels)
        
        plt.figure(figsize=(8, 6))
        plt.hist(all_probs[all_labels == 1], bins=20, alpha=0.5, label="Glaucoma", color="red")
        plt.hist(all_probs[all_labels == 0], bins=20, alpha=0.5, label="Normal", color="green")
        plt.title("Confidence Distribution (Glaucoma Probability)")
        plt.xlabel("Confidence Score")
        plt.ylabel("Frequency")
        plt.legend()
        plt.savefig("checkpoints/confidence_distribution.png")
        plt.close()
        
    print(f"Deep Classifier training done. Best val acc: {best_acc:.2f}%")
    print("Graphs saved to 'checkpoints/training_history.png' and 'checkpoints/confidence_distribution.png'")
    
    return model
