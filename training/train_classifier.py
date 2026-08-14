import os
import torch
import torch.nn as nn
import random
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models.classifier import GlaucomaClassifier


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_classifier(features: torch.Tensor, labels: torch.Tensor, cfg: dict, device: str = "cuda"):
    """
    features: (N, input_features) — [vcdr, cup_area, disc_area, area_ratio, confidence]
    labels:   (N,) — 0=normal, 1=glaucoma
    """
    set_seed(42)

    # Normalize features to zero-mean unit-variance (critical: areas are ~1000x larger than vcdr)
    mean = features.mean(dim=0)
    std = features.std(dim=0).clamp(min=1e-6)
    features_norm = (features - mean) / std

    # Save normalization stats alongside model for inference
    save_path = os.path.normpath(cfg["classifier"]["weights_path"])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"mean": mean, "std": std},
               save_path.replace(".pt", "_norm_stats.pt"))

    # Class weights to handle imbalance (glaucoma is typically minority)
    n_pos = labels.sum().item()
    n_neg = len(labels) - n_pos
    if n_pos > 0 and n_neg > 0:
        weight = torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32).to(device)
    else:
        weight = None

    dataset = TensorDataset(features_norm.float(), labels.long())
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = GlaucomaClassifier(cfg["classifier"]["input_features"],
                               cfg["classifier"]["hidden_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["classifier"]["lr"])
    criterion = nn.CrossEntropyLoss(weight=weight)

    best_loss = float("inf")
    for epoch in range(cfg["classifier"]["epochs"]):
        model.train()
        total = 0.0
        for x, y in tqdm(loader, desc=f"Classifier {epoch+1}/{cfg['classifier']['epochs']}"):
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += loss.item()
        avg = total / len(loader)
        print(f"Epoch {epoch+1} loss: {avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), save_path)

    print(f"Classifier saved → {save_path}")
    model.eval()
    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, mean, std
