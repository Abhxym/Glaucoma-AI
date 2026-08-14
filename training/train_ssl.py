import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.ssl_model import SimCLRModel, DINOModel, simclr_loss, dino_loss
from data.dataset import UnlabeledDataset, UNLABELED_TRANSFORMS


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TwoViewDataset(torch.utils.data.Dataset):
    """Returns two independently augmented views of the same image."""
    def __init__(self, base_dataset: UnlabeledDataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        # Re-apply stochastic transform twice → genuinely different views
        import cv2
        import os
        path = self.base.images[idx]
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        v1 = UNLABELED_TRANSFORMS(image=img)["image"]
        v2 = UNLABELED_TRANSFORMS(image=img)["image"]
        return v1, v2


def train_ssl(cfg: dict, device: str = "cuda"):
    set_seed(42)
    method = cfg["ssl"]["method"]
    epochs = cfg["ssl"]["epochs"]
    bs = cfg["ssl"]["batch_size"]
    lr = cfg["ssl"]["lr"]
    out_dim = cfg["ssl"]["out_dim"]
    encoder = cfg["ssl"]["encoder"]
    save_path = cfg["ssl"]["weights_path"]

    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    base_ds = UnlabeledDataset(cfg["data"]["unlabeled_dir"])
    dataset = TwoViewDataset(base_ds)
    loader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=4,
                        drop_last=True, pin_memory=True)

    if method == "simclr":
        model = SimCLRModel(encoder, out_dim).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        for epoch in range(epochs):
            model.train()
            total = 0.0
            for x1, x2 in tqdm(loader, desc=f"SimCLR {epoch+1}/{epochs}"):
                x1, x2 = x1.to(device), x2.to(device)
                loss = simclr_loss(model(x1), model(x2))
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                total += loss.item()
            scheduler.step()
            print(f"Epoch {epoch+1} loss: {total/len(loader):.4f}")

    elif method == "dino":
        model = DINOModel(encoder, out_dim).to(device)
        optimizer = torch.optim.Adam(model.student.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
        for epoch in range(epochs):
            model.train()
            total = 0.0
            for x1, x2 in tqdm(loader, desc=f"DINO {epoch+1}/{epochs}"):
                x1, x2 = x1.to(device), x2.to(device)
                s1, s2, t1, t2 = model(x1, x2)
                loss = dino_loss(s1, s2, t1, t2)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                model.update_teacher()
                total += loss.item()
            scheduler.step()
            print(f"Epoch {epoch+1} loss: {total/len(loader):.4f}")
    else:
        raise ValueError(f"Unknown SSL method: {method}. Use 'simclr' or 'dino'.")

    torch.save(model.state_dict(), save_path)
    print(f"SSL weights saved → {save_path}")
    return model
