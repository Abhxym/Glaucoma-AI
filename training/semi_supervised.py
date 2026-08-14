import os
import cv2
import torch
import random
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models.unetpp import UNetPP
from models.yolo_detector import DiscDetector
from data.dataset import UNLABELED_TRANSFORMS, LABELED_TRANSFORMS, crop_roi
from training.train_segmentation import train_unetpp, set_seed

class PseudoCropDataset(Dataset):
    """Dataset for pseudo-labels that uses pre-cropped images and masks."""
    def __init__(self, image_paths, masks, transform=None):
        self.images = image_paths
        self.masks = masks
        self.transform = transform or LABELED_TRANSFORMS

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load image (it's already cropped)
        img = cv2.imread(self.images[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = self.masks[idx]
        
        out = self.transform(image=img, mask=mask)
        return out["image"], out["mask"].long()

def generate_pseudo_labels(model: UNetPP, detector: DiscDetector, cfg: dict, device: str = "cuda"):
    """
    Generates pseudo-labels for unlabeled data.
    Uses YOLO to crop the ROI first, ensuring the model sees what it was trained on.
    """
    threshold = cfg["semi_supervised"]["confidence_threshold"]
    unlabeled_dir = cfg["data"]["unlabeled_dir"]
    
    # Get all images
    from data.dataset import _valid_files
    image_paths = _valid_files(unlabeled_dir)
    
    model.eval()
    accepted_paths, accepted_masks = [], []
    
    # Create temp dir for crops
    crop_dir = os.path.join(cfg["data"]["processed_dir"], "pseudo_crops")
    os.makedirs(crop_dir, exist_ok=True)

    print("Generating pseudo-labels with YOLO ROI cropping...")
    for path in tqdm(image_paths, desc="Pseudo-labeling"):
        img = cv2.imread(path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # 1. YOLO crop
        bbox = detector.detect(path, conf=cfg["yolo"]["conf_threshold"])
        if bbox is None:
            # Fallback: use full image or skip. Let's skip to ensure high quality.
            continue
            
        roi = crop_roi(img_rgb, bbox)
        roi_resized = cv2.resize(roi, (256, 256))
        
        # 2. Predict mask
        tensor = UNLABELED_TRANSFORMS(image=roi_resized)["image"].unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = torch.softmax(model(tensor), dim=1)
            max_probs = probs.max(dim=1).values
            mask = probs.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
        # 3. Check confidence
        pixel_conf = (max_probs >= threshold).float().mean().item()
        if pixel_conf >= 0.75:
            # Save cropped image
            crop_path = os.path.join(crop_dir, os.path.basename(path))
            cv2.imwrite(crop_path, cv2.cvtColor(roi_resized, cv2.COLOR_RGB2BGR))
            
            accepted_paths.append(crop_path)
            accepted_masks.append(mask)

    print(f"Pseudo-labels accepted: {len(accepted_paths)}/{len(image_paths)} "
          f"({100*len(accepted_paths)/max(len(image_paths),1):.1f}%)")

    # Cap pseudo-labels
    max_pseudo = cfg["data"]["num_labeled"] * 20
    if len(accepted_paths) > max_pseudo:
        idx = random.sample(range(len(accepted_paths)), max_pseudo)
        accepted_paths = [accepted_paths[i] for i in idx]
        accepted_masks = [accepted_masks[i] for i in idx]
        print(f"  Capped to {max_pseudo} pseudo-labels.")

    return accepted_paths, accepted_masks

def semi_supervised_loop(cfg: dict, device: str = "cuda"):
    set_seed(42)
    cycles = cfg["semi_supervised"]["cycles"]

    detector = DiscDetector(os.path.normpath(cfg["yolo"]["weights_path"]))
    model = UNetPP(cfg["unetpp"]["encoder"], cfg["unetpp"]["num_classes"]).to(device)
    model.load_state_dict(torch.load(cfg["unetpp"]["weights_path"], map_location=device))

    original_epochs = cfg["unetpp"]["epochs"]

    for cycle in range(cycles):
        print(f"\n── Semi-supervised cycle {cycle+1}/{cycles} ──")
        paths, masks = generate_pseudo_labels(model, detector, cfg, device)

        if len(paths) < 50:
            print(f"Too few confident pseudo-labels ({len(paths)}), stopping early.")
            break

        pseudo_ds = PseudoCropDataset(paths, masks)
        cfg["unetpp"]["epochs"] = cfg["semi_supervised"]["epochs_per_cycle"]
        model = train_unetpp(cfg, pseudo_dataset=pseudo_ds, device=device)

    cfg["unetpp"]["epochs"] = original_epochs
    return model
