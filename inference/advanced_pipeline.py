import os
import cv2
import torch
import numpy as np
import xgboost as xgb
from PIL import Image

from models.yolo_detector import DiscDetector
from models.unetpp import UNetPP
from models.deep_classifier import DeepGlaucomaClassifier
from inference.biomarkers import extract_extended_biomarkers
from inference.explainability import grad_cam, overlay_mask

class AdvancedGlaucomaPipeline:
    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device

        # Stage 0: Detector (YOLO) for ROI
        self.detector = DiscDetector(os.path.normpath(cfg["yolo"]["weights_path"]))

        # Pipeline 1: Segmentation Model (U-Net++)
        self.segmentor = UNetPP(cfg["unetpp"]["encoder"], cfg["unetpp"]["num_classes"]).to(device)
        self.segmentor.load_state_dict(
            torch.load(os.path.normpath(cfg["unetpp"]["weights_path"]), map_location=device)
        )
        self.segmentor.eval()

        # Pipeline 2: Deep Classifier (EfficientNet + Attention)
        self.deep_classifier = DeepGlaucomaClassifier(backbone_name="efficientnet_b3", pretrained=True).to(device)
        # Assuming weights might be separate or part of end-to-end
        deep_weights_path = cfg.get("deep_classifier", {}).get("weights_path")
        if deep_weights_path and os.path.exists(deep_weights_path):
            self.deep_classifier.load_state_dict(torch.load(os.path.normpath(deep_weights_path), map_location=device))
        self.deep_classifier.eval()

        # Stage 4: Meta Classifier (XGBoost)
        self.meta_classifier = None
        xgb_path = cfg.get("meta_classifier", {}).get("weights_path")
        if xgb_path and os.path.exists(xgb_path):
            self.meta_classifier = xgb.Booster()
            self.meta_classifier.load_model(os.path.normpath(xgb_path))
        else:
            print("Warning: Meta classifier (XGBoost) weights not found. Will use fallback fusion.")

    def preprocess(self, image_path: str):
        """Stage 0: Preprocessing"""
        # 1. Load image
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 4. Noise Reduction (Median Blur)
        img_blur = cv2.medianBlur(img_rgb, 5)
        
        # 3. CLAHE (Contrast Enhancement)
        # Apply to L channel in LAB color space
        lab = cv2.cvtColor(img_blur, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        img_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        
        return img_enhanced

    def predict(self, image_path: str, visualize: bool = True) -> dict:
        # Preprocess
        preprocessed_img = self.preprocess(image_path)
        h, w = preprocessed_img.shape[:2]

        # 5. Optic Disc ROI (using YOLO)
        bbox = self.detector.detect(image_path, self.cfg["yolo"]["conf_threshold"])
        if bbox is None:
            print("Warning: YOLO disc not detected — using full image.")
            bbox = [0, 0, w, h]
            roi = preprocessed_img
        else:
            # Crop ROI
            x1, y1, x2, y2 = bbox
            roi = preprocessed_img[y1:y2, x1:x2]
            
        # 1. Resize for models
        roi_resized = cv2.resize(roi, (224, 224))
        
        # 2. Normalization
        tensor = torch.from_numpy(roi_resized.transpose(2, 0, 1)).float() / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)

        # Pipeline 1: Segmentation & Biomarkers
        with torch.inference_mode():
            logits = self.segmentor(tensor)
            mask = logits.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
        biomarkers = extract_extended_biomarkers(mask)

        # Pipeline 2: Deep Classification
        with torch.inference_mode():
            probs, embeddings = self.deep_classifier(tensor)
            cnn_prob = probs[0, 1].item() # Probability of glaucoma

        # Stage 3: Feature Fusion
        feature_vector = [
            biomarkers["vcdr"],
            biomarkers["hcdr"],
            biomarkers["cup_disc_area_ratio"],
            biomarkers["rim_thickness_inferior"],
            biomarkers["rim_thickness_superior"],
            biomarkers["isnt_compliance"],
            biomarkers["disc_eccentricity"],
            cnn_prob
        ]
        
        # Stage 4: Meta Classifier Decision
        if self.meta_classifier:
            dmat = xgb.DMatrix([feature_vector])
            final_prob = self.meta_classifier.predict(dmat)[0]
        else:
            # Fallback fusion: Weighted average of VCDR and CNN probability
            # VCDR > 0.65 is suspicious. Normalize it roughly.
            vcdr_score = min(1.0, biomarkers["vcdr"] / 0.8)
            final_prob = 0.4 * vcdr_score + 0.6 * cnn_prob

        # Final Decision
        if final_prob > 0.7:
            label = "Glaucoma"
        elif final_prob > 0.4:
            label = "Glaucoma Suspect"
        else:
            label = "Healthy"

        result = {
            "prediction": label,
            "confidence_score": round(final_prob * 100, 2),
            "vcdr": round(biomarkers["vcdr"], 4),
            "hcdr": round(biomarkers["hcdr"], 4),
            "cnn_probability": round(cnn_prob, 4),
            "isnt_compliant": bool(biomarkers["isnt_compliance"])
        }

        # Stage 5: Explainable AI
        if visualize:
            self._visualize(roi_resized, mask, tensor, label, result)

        return result

    def _visualize(self, roi, mask, tensor, label, result):
        import matplotlib.pyplot as plt
        
        # Grad-CAM
        try:
            # Target the last block of EfficientNet
            target_layer = self.deep_classifier.backbone.conv_head
            cam = grad_cam(self.deep_classifier, tensor, target_layer, class_idx=1)
        except Exception as e:
            print(f"Grad-CAM failed: {e}")
            cam = np.zeros((224, 224))

        # Plotting
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 1. Image + Segmentation Overlay
        overlay = overlay_mask(roi, mask)
        axes[0].imshow(overlay)
        axes[0].set_title(f"Segmentation Overlay\nVCDR: {result['vcdr']}")
        axes[0].axis('off')
        
        # 2. Grad-CAM
        axes[1].imshow(roi)
        axes[1].imshow(cam, cmap='jet', alpha=0.5)
        axes[1].set_title(f"Grad-CAM (Suspicious Regions)\nCNN Prob: {result['cnn_probability']}")
        axes[1].axis('off')
        
        # 3. Summary
        axes[2].text(0.1, 0.5, f"Prediction: {label}\nConfidence: {result['confidence_score']}%\n\nBiomarkers:\nVCDR: {result['vcdr']}\nHCDR: {result['hcdr']}\nISNT Compliant: {result['isnt_compliant']}", 
                  fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
        axes[2].set_title("Clinical Summary")
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
