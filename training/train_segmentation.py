import os
import torch
import random
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from models.unetpp import UNetPP, segmentation_loss
from data.dataset import LabeledDataset, PseudoLabelDataset, get_train_val_split, EVAL_TRANSFORMS


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def dice_score(pred_mask: np.ndarray, target_mask: np.ndarray, num_classes: int = 2) -> float:
    scores = []
    for c in range(1, num_classes + 1):  # skip background
        p = (pred_mask == c).astype(float)
        t = (target_mask == c).astype(float)
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        scores.append((2 * inter + 1e-6) / (denom + 1e-6))
    return float(np.mean(scores))


def train_unetpp(cfg: dict, pseudo_dataset=None, device: str = "cuda"):
    set_seed(42)

    img_dir = os.path.normpath(os.path.join(cfg["data"]["labeled_dir"], "images"))
    msk_dir = os.path.normpath(os.path.join(cfg["data"]["labeled_dir"], "masks"))
    tr_img, val_img, tr_msk, val_msk = get_train_val_split(img_dir, msk_dir, val_size=0.15)

    train_ds = LabeledDataset(tr_img, tr_msk)
    val_ds = LabeledDataset(val_img, val_msk, transform=EVAL_TRANSFORMS)

    if pseudo_dataset:
        train_ds = ConcatDataset([train_ds, pseudo_dataset])

    train_loader = DataLoader(train_ds, batch_size=cfg["unetpp"]["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["unetpp"]["batch_size"],
                            shuffle=False, num_workers=2)

    model = UNetPP(cfg["unetpp"]["encoder"], cfg["unetpp"]["num_classes"]).to(device)

    ssl_path = os.path.normpath(cfg["ssl"]["weights_path"])
    if os.path.exists(ssl_path):
        ssl_state = torch.load(ssl_path, map_location=device)
        encoder_state = {
            k.replace("encoder.", "").replace("student.", ""): v
            for k, v in ssl_state.items() if "encoder" in k or "student" in k
        }
        model.load_ssl_encoder(encoder_state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["unetpp"]["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["unetpp"]["epochs"])

    save_path = os.path.normpath(cfg["unetpp"]["weights_path"])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_dice = 0.0

    for epoch in range(cfg["unetpp"]["epochs"]):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"UNet++ train {epoch+1}/{cfg['unetpp']['epochs']}"):
            images, masks = images.to(device), masks.to(device)
            loss = segmentation_loss(model(images), masks)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        # ── Validate ──
        model.eval()
        val_dice = 0.0
        with torch.inference_mode():
            for images, masks in val_loader:
                images = images.to(device)
                preds = model(images).argmax(dim=1).cpu().numpy()
                for p, t in zip(preds, masks.numpy()):
                    val_dice += dice_score(p, t, cfg["unetpp"]["num_classes"])
        val_dice /= len(val_ds)

        print(f"Epoch {epoch+1} | train_loss={train_loss/len(train_loader):.4f} | val_dice={val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), save_path)
            print(f"  ✓ Best model saved (dice={best_dice:.4f})")

    print(f"U-Net++ training done. Best val dice: {best_dice:.4f}")
    model.load_state_dict(torch.load(save_path, map_location=device))
    return model
