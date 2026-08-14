import os
import torch
import numpy as np
from tqdm import tqdm
import argparse
import cv2

from training.train_segmentation import train_unetpp
from training.semi_supervised import semi_supervised_loop
from training.train_deep_classifier import train_deep_classifier
from training.train_meta_classifier import train_meta_classifier
from models.unetpp import UNetPP
from models.deep_classifier import DeepGlaucomaClassifier
from inference.biomarkers import extract_extended_biomarkers
from data.dataset import _valid_files, crop_roi, EVAL_TRANSFORMS

def load_segmentation_model(cfg, device):
    from models.transformer_segmenter import Transformer_Regression
    model = Transformer_Regression(
        image_dim=384, dim_patch=4, num_classes=3, scale=1, feat_dim=128
    ).to(device)
    path = "checkpoints/transformer_segmenter.pth.tar"
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        print(f"Loaded segmentation model from {path}")
    else:
        print("Warning: Segmentation model weights not found.")
    return model

def load_deep_classifier(cfg, device):
    model = DeepGlaucomaClassifier(backbone_name="efficientnet_b3", pretrained=True).to(device)
    path = os.path.normpath(cfg.get("deep_classifier", {}).get("weights_path", "checkpoints/deep_classifier.pt"))
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        print(f"Loaded deep classifier from {path}")
    else:
        print("Warning: Deep classifier weights not found.")
    return model

def run_pipeline(cfg, stage: str, device: str = "cuda"):
    print(f"=== RUNNING PIPELINE STAGE: {stage.upper()} ===")
    
    labeled_dir = cfg["data"]["labeled_dir"]
    image_paths = _valid_files(os.path.join(labeled_dir, "images"))
    
    # Extract labels from paths (Folder names: glaucoma / normal)
    labels = [1 if "glaucoma" in path else 0 for path in image_paths]
    print(f"Found {len(image_paths)} images. Glaucoma: {sum(labels)}, Normal: {len(labels) - sum(labels)}")
    
    # 1. Segmentation & Semi-Supervised Loop
    if stage in ['all', 'segmentation']:
        print("\n--- Part 1: Segmentation & Semi-Supervised Learning ---")
        weights_path = cfg["unetpp"]["weights_path"]
        if not os.path.exists(weights_path):
            print("Segmentation weights not found. Training base model on labeled data first...")
            train_unetpp(cfg, device=device)
            
        semi_supervised_loop(cfg, device)

        
    # 2. Train Deep Classifier
    if stage in ['all', 'deep_classifier']:
        print("\n--- Part 2: Training Deep Classifier ---")
        # Use actual labels from folders!
        from sklearn.model_selection import train_test_split
        tr_img, val_img, tr_lbl, val_lbl = train_test_split(image_paths, labels, test_size=0.2, random_state=42)
        
        train_deep_classifier(cfg, tr_img, tr_lbl, val_img, val_lbl, device)

    # 3. Meta Classifier
    if stage in ['all', 'meta_classifier']:
        print("\n--- Part 3: Feature Extraction & Meta Classifier ---")
        seg_model = load_segmentation_model(cfg, device)
        deep_model = load_deep_classifier(cfg, device)
        
        seg_model.eval()
        deep_model.eval()
        
        features = []
        meta_labels = []
        
        from models.yolo_detector import DiscDetector
        detector = DiscDetector(os.path.normpath(cfg["yolo"]["weights_path"]))
        
        for path, label in tqdm(zip(image_paths, labels), total=len(image_paths), desc="Extracting features"):
            img = cv2.imread(path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            bbox = detector.detect(path)
            if bbox is None:
                continue
                
            roi = crop_roi(img_rgb, bbox)
            roi_resized = cv2.resize(roi, (256, 256))
            
            # Deep Classification (on cropped ROI, 256x256)
            tensor_deep = EVAL_TRANSFORMS(image=roi_resized)["image"].unsqueeze(0).to(device)
            with torch.no_grad():
                probs, _ = deep_model(tensor_deep)
                cnn_prob = probs[0, 1].item()
                
            # Segmentation (transformer-DeepLab, 384x384)
            roi_seg = cv2.resize(roi, (384, 384))
            from torchvision import transforms
            from PIL import Image
            seg_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(0.5, 0.5)])
            tensor_seg = seg_transform(Image.fromarray(roi_seg)).unsqueeze(0).to(device)
            
            with torch.no_grad():
                scores = seg_model(tensor_seg)
                # Average main + auxiliary heads for sharper segmentation (same as inference)
                logits = (scores['seg'] + scores['seg_aux_1']) / 2.0
                
                # Resize logits to 256x256 to fit biomarker extraction
                from torch.nn import functional as F
                logits_256 = F.interpolate(logits, size=(256, 256), mode='bilinear', align_corners=True)
                mask = logits_256.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
                
            biomarkers = extract_extended_biomarkers(mask, roi_image=roi_resized)
                
            diff_is = biomarkers["rim_thickness_inferior"] - biomarkers["rim_thickness_superior"]
            nasal = max(biomarkers["rim_thickness_left"], biomarkers["rim_thickness_right"])
            temporal = min(biomarkers["rim_thickness_left"], biomarkers["rim_thickness_right"])
            diff_sn = biomarkers["rim_thickness_superior"] - nasal
            diff_nt = nasal - temporal
                
            feat_vec = [
                biomarkers["vcdr"],
                biomarkers["hcdr"],
                biomarkers["cup_disc_area_ratio"],
                biomarkers["rim_thickness_inferior"],
                biomarkers["rim_thickness_superior"],
                biomarkers["isnt_compliance"],
                biomarkers["disc_eccentricity"],
                cnn_prob,
                diff_is,
                diff_sn,
                diff_nt
            ]
            
            features.append(feat_vec)
            meta_labels.append(label)
            
        features = np.array(features)
        meta_labels = np.array(meta_labels)
        
        train_meta_classifier(features, meta_labels, cfg)
        
    print(f"\n=== COMPLETED STAGE: {stage.upper()} ===")

if __name__ == "__main__":
    from main import load_cfg, DEVICE
    
    parser = argparse.ArgumentParser(description="Train Glaucoma Pipeline in Parts")
    parser.add_argument("--stage", type=str, default="all", 
                        choices=["segmentation", "deep_classifier", "meta_classifier", "all"],
                        help="Which part of the pipeline to train")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    
    args = parser.parse_args()
    cfg = load_cfg(args.config)
    
    run_pipeline(cfg, args.stage, DEVICE)
