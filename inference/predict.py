import os
import cv2
import torch
import numpy as np
import xgboost as xgb
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms
import warnings

# Suppress warnings for cleaner API output
warnings.filterwarnings('ignore', category=FutureWarning)

from models.yolo_detector import DiscDetector
from inference.biomarkers import extract_extended_biomarkers
import yaml

class GlaucomaPredictor:
    def __init__(self, config_path="configs/config.yaml", device=None):
        """
        Initializes the full 3-stage pipeline (YOLO -> UNet++ & EfficientNet -> XGBoost).
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        print("Initializing Glaucoma Pipeline...")
        
        # 1. Load YOLO Detector
        self.detector = DiscDetector(os.path.normpath(self.cfg["yolo"]["weights_path"]))
        
        # 2. Load Deep Classifier (EfficientNet)
        from models.deep_classifier import DeepGlaucomaClassifier
        backbone_name = self.cfg.get("deep_classifier", {}).get("backbone", "efficientnet_b3")
        self.deep_model = DeepGlaucomaClassifier(
            backbone_name=backbone_name,
            pretrained=False
        ).to(self.device)
        self.deep_model.load_state_dict(torch.load(os.path.normpath(self.cfg["deep_classifier"]["weights_path"]), map_location=self.device))
        self.deep_model.eval()
        
        # 3. Load Segmentation Model (Transformer Segmenter)
        from models.transformer_segmenter import Transformer_Regression
        self.seg_model = Transformer_Regression(
            image_dim=384, dim_patch=4, num_classes=3, scale=1, feat_dim=128
        ).to(self.device)
        self.seg_model.load_state_dict(torch.load("checkpoints/transformer_segmenter.pth.tar", map_location=self.device), strict=False)
        self.seg_model.eval()
        
        self.seg_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5)
        ])


        # 4. Load Meta Classifier (XGBoost)
        self.meta_model = xgb.Booster()
        self.meta_model.load_model(os.path.normpath(self.cfg["meta_classifier"]["weights_path"]))
        
        # Load metadata if exists, otherwise fallback to 0.100
        metadata_path = os.path.normpath(self.cfg["meta_classifier"]["weights_path"]).replace(".json", "_metadata.json")
        if os.path.exists(metadata_path):
            import json
            with open(metadata_path, "r") as f:
                meta_data = json.load(f)
            self.optimal_threshold = meta_data.get("optimal_threshold", 0.100)
            print(f"Loaded dynamic optimal threshold: {self.optimal_threshold:.3f}")
        else:
            self.optimal_threshold = 0.100
            print(f"Warning: Metadata file not found at {metadata_path}. Using fallback threshold: {self.optimal_threshold:.3f}")
            
        # Evaluation Transforms
        self.transform = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        
        print("Pipeline Ready.")

    def crop_roi(self, img: np.ndarray, bbox: tuple) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        return img[y1:y2, x1:x2]

    def get_tta_crops(self, img: np.ndarray, bbox: tuple, shift_ratio: float = 0.05, margin: float = 0.20) -> list:
        """
        Generates 5 cropped ROIs (Center, Top-Left, Top-Right, Bottom-Left, Bottom-Right).
        Adds a 'margin' padding to the YOLO bbox to ensure the entire optic disc is captured even if YOLO marks boundaries weakly.
        """
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        
        # Apply margin to compensate for weak YOLO boundaries
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = int(bw * margin), int(bh * margin)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        
        # Recalculate bw/bh for TTA shifts
        bw, bh = x2 - x1, y2 - y1
        
        dx = int(bw * shift_ratio)
        dy = int(bh * shift_ratio)
        
        shifts = [
            (0, 0),    # Center
            (-dx, -dy), # Top-Left
            (dx, -dy),  # Top-Right
            (-dx, dy),  # Bottom-Left
            (dx, dy)    # Bottom-Right
        ]
        
        crops = []
        for sx, sy in shifts:
            nx1 = max(0, x1 + sx)
            ny1 = max(0, y1 + sy)
            nx2 = min(w, x2 + sx)
            ny2 = min(h, y2 + sy)
            crop_img = img[ny1:ny2, nx1:nx2]
            # Normal crop
            crops.append((crop_img, False))
            # Horizontally flipped crop
            crops.append((cv2.flip(crop_img, 1), True))
            
        return crops

    def save_clinical_visualization(self, roi: np.ndarray, mask: np.ndarray, output_path: str, diagnosis: str, probability: float, vcdr: float):
        """
        Draws Green outline for Optic Disc and Blue outline for Optic Cup on the cropped image,
        adding a clean, readable clinical report header on top of the image.
        """
        # Convert RGB to BGR for OpenCV drawing
        vis_img = cv2.cvtColor(roi, cv2.COLOR_RGB2BGR)
        
        od_mask = (mask >= 1).astype(np.uint8)
        oc_mask = (mask == 2).astype(np.uint8)
        
        # Get contours
        od_contours, _ = cv2.findContours(od_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        oc_contours, _ = cv2.findContours(oc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Fit and draw perfect ellipses (Green for Disc, Blue for Cup - matching user UI)
        if od_contours:
            od_cnt = max(od_contours, key=cv2.contourArea)
            if len(od_cnt) >= 5:
                od_ellipse = cv2.fitEllipse(od_cnt)
                cv2.ellipse(vis_img, od_ellipse, (0, 255, 0), 2)  # BGR Green (Outer/Disc)
            else:
                cv2.drawContours(vis_img, [od_cnt], -1, (0, 255, 0), 2)
            
        if oc_contours:
            oc_cnt = max(oc_contours, key=cv2.contourArea)
            if len(oc_cnt) >= 5:
                oc_ellipse = cv2.fitEllipse(oc_cnt)
                cv2.ellipse(vis_img, oc_ellipse, (255, 0, 0), 2)  # BGR Blue (Inner/Cup)
            else:
                cv2.drawContours(vis_img, [oc_cnt], -1, (255, 0, 0), 2)
        
        # Add translucent black overlay at the bottom for report text
        h, w = vis_img.shape[:2]
        overlay = vis_img.copy()
        cv2.rectangle(overlay, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, vis_img, 0.4, 0, vis_img)
        
        # Write medical report text
        diag_color = (0, 0, 255) if diagnosis == "Glaucoma" else (0, 255, 0)
        cv2.putText(vis_img, f"Diag: {diagnosis}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, diag_color, 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"Prob: {probability*100:.1f}%", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis_img, f"VCDR: {vcdr:.2f}", (140, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Draw legend
        cv2.putText(vis_img, "[Disc Outline (Green) | Cup Outline (Blue)]", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, vis_img)

    def predict(self, image_path: str, save_dir: str = "predictions") -> dict:
        """
        Runs the full inference pipeline on a single image.
        Returns a dictionary with the final diagnosis, probabilities, and extracted biomarkers.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")

        # Load Image
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 1. YOLO Optic Disc Detection
        bbox = self.detector.detect(image_path)
        if bbox is None:
            # Fallback to center crop if YOLO fails to find the eye
            h, w, _ = img_rgb.shape
            cx, cy = w // 2, h // 2
            size = min(h, w) // 2
            bbox = (max(0, cx - size), max(0, cy - size), min(w, cx + size), min(h, cy + size))
            
        crops = self.get_tta_crops(img_rgb, bbox)
        
        cnn_probs = []
        seg_logits_list = []
        
        with torch.no_grad():
            for crop, is_flipped in crops:
                # Deep Classifier requires 256x256, ImageNet normalization
                crop_resized_deep = cv2.resize(crop, (256, 256))
                tensor_deep = self.transform(image=crop_resized_deep)["image"].unsqueeze(0).to(self.device)
                
                # Deep Classifier
                probs, _ = self.deep_model(tensor_deep)
                cnn_probs.append(probs[0, 1].item())
                
                # 3. SEGMENTATION (Transformer Segmenter)
                crop_resized = cv2.resize(crop, (384, 384))
                input_tensor = self.seg_transform(crop_resized).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    tensor_seg = self.seg_model(input_tensor)
                        
                if isinstance(tensor_seg, dict):
                    # Average main + aux output for robust prediction
                    out_main = tensor_seg['seg']
                    out_aux = tensor_seg['seg_aux_1']
                    logits = (out_main + out_aux) / 2.0
                else:
                    logits = tensor_seg
                
                # Resize logits back to 256x256 to fit rest of the pipeline
                from torch.nn import functional as F
                logits_256 = F.interpolate(logits, size=(256, 256), mode='bilinear', align_corners=True)
                
                softmax_probs = torch.softmax(logits_256, dim=1)
                
                # Un-flip the segmentation mask if the input was flipped
                if is_flipped:
                    softmax_probs = torch.flip(softmax_probs, [3])
                    
                seg_logits_list.append(softmax_probs)
                
        # Average CNN probabilities
        cnn_prob = float(np.mean(cnn_probs))
        
        # Average segmentation probabilities and take argmax
        avg_seg_probs = torch.mean(torch.stack(seg_logits_list), dim=0)
        mask = avg_seg_probs.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
        
        # Extract Biomarkers (using center normal crop for fallback estimate)
        center_crop_resized = cv2.resize(crops[0][0], (256, 256))
        biomarkers = extract_extended_biomarkers(mask, roi_image=center_crop_resized)
            
        # 3. Meta-Fusion (XGBoost)
        diff_is = biomarkers["rim_thickness_inferior"] - biomarkers["rim_thickness_superior"]
        nasal = max(biomarkers["rim_thickness_left"], biomarkers["rim_thickness_right"])
        temporal = min(biomarkers["rim_thickness_left"], biomarkers["rim_thickness_right"])
        diff_sn = biomarkers["rim_thickness_superior"] - nasal
        diff_nt = nasal - temporal
        
        # Construct feature vector exactly as it was during training
        feat_vec = np.array([[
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
        ]])
        
        dmatrix = xgb.DMatrix(feat_vec)
        meta_prob = self.meta_model.predict(dmatrix)[0]
        
        # Apply the mathematically optimized threshold
        is_glaucoma = bool(meta_prob >= self.optimal_threshold)
        
        diagnosis = "Glaucoma" if is_glaucoma else "Normal"
        
        # Save clinical visualization overlay
        img_name = os.path.basename(image_path)
        base_name, ext = os.path.splitext(img_name)
        output_name = f"{base_name}_analysis.png"
        output_path = os.path.join(save_dir, output_name)
        self.save_clinical_visualization(center_crop_resized, mask, output_path, diagnosis, float(meta_prob), biomarkers["vcdr"])
        
        # Uncertainty / Borderline flag
        is_borderline = bool(0.020 <= meta_prob <= 0.050)
        warning_msg = ""
        if is_borderline:
            warning_msg = "⚠️ BORDERLINE CASE: High clinical ambiguity. Manual structural review of cup/disc ratio is strongly advised."
            
        return {
            "diagnosis": diagnosis,
            "glaucoma_probability": float(meta_prob),
            "cnn_raw_probability": float(cnn_prob),
            "biomarkers": biomarkers,
            "bbox_used": bbox,
            "visual_path": os.path.normpath(output_path),
            "is_borderline": is_borderline,
            "warning_message": warning_msg
        }

# Example Usage
if __name__ == "__main__":
    predictor = GlaucomaPredictor()
    
    # Test on a random image from your dataset
    test_img = "final_dataset/train/images/glaucoma/g1020_0_image_2810.jpg"
    if os.path.exists(test_img):
        result = predictor.predict(test_img)
        print(f"\nDiagnosis: {result['diagnosis']} (Prob: {result['glaucoma_probability']*100:.1f}%)")
        print(f"Biomarkers: {result['biomarkers']}")
