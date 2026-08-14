import os
import cv2
import torch
import numpy as np

from models.yolo_detector import DiscDetector
from models.unetpp import UNetPP
from models.classifier import GlaucomaClassifier
from data.dataset import EVAL_TRANSFORMS, crop_roi
from inference.vcdr import extract_features, classify_vcdr
from inference.explainability import grad_cam, visualize_result


class GlaucomaPipeline:
    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device

        self.detector = DiscDetector(os.path.normpath(cfg["yolo"]["weights_path"]))

        self.segmentor = UNetPP(cfg["unetpp"]["encoder"], cfg["unetpp"]["num_classes"]).to(device)
        self.segmentor.load_state_dict(
            torch.load(os.path.normpath(cfg["unetpp"]["weights_path"]), map_location=device)
        )
        self.segmentor.eval()

        self.classifier = GlaucomaClassifier(cfg["classifier"]["input_features"]).to(device)
        self.classifier.load_state_dict(
            torch.load(os.path.normpath(cfg["classifier"]["weights_path"]), map_location=device)
        )
        self.classifier.eval()

        # Load normalization stats saved during classifier training
        norm_path = os.path.normpath(cfg["classifier"]["weights_path"].replace(".pt", "_norm_stats.pt"))
        if os.path.exists(norm_path):
            stats = torch.load(norm_path, map_location=device)
            self.feat_mean = stats["mean"].to(device)
            self.feat_std = stats["std"].to(device)
        else:
            self.feat_mean = None
            self.feat_std = None

    def predict(self, image_path: str, visualize: bool = True) -> dict:
        if not os.path.exists(image_path):
            return {"error": f"Image not found: {image_path}", "refer": True}

        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        # Step 1: YOLO disc detection
        bbox = self.detector.detect(image_path, self.cfg["yolo"]["conf_threshold"])

        # Fallback: use full image if YOLO fails (better than hard failure)
        if bbox is None:
            print("Warning: YOLO disc not detected — using full image as ROI.")
            bbox = [0, 0, w, h]
            yolo_detected = False
        else:
            # Guard: reject bbox that covers >80% of image (likely false positive)
            box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if box_area > 0.8 * h * w:
                print("Warning: YOLO bbox suspiciously large — using full image.")
                bbox = [0, 0, w, h]
            yolo_detected = True

        # Step 2: ROI crop
        roi = crop_roi(image, bbox)

        # Step 3: Segmentation
        tensor = EVAL_TRANSFORMS(image=roi)["image"].unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.segmentor(tensor)
            probs = torch.softmax(logits, dim=1)
            # Pixel-level confidence: fraction of pixels with max_prob > 0.7
            max_probs = probs.max(dim=1).values
            confidence = (max_probs >= 0.7).float().mean().item()
            mask = logits.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)

        # Step 4: VCDR + features
        feats = extract_features(mask)
        vcdr_label = classify_vcdr(feats["vcdr"], self.cfg["vcdr"]["glaucoma_threshold"])

        # Step 5: Classifier with normalized features
        feat_vec = torch.tensor([[
            feats["vcdr"], feats["cup_area"], feats["disc_area"],
            feats["area_ratio"], confidence
        ]], dtype=torch.float32).to(self.device)

        if self.feat_mean is not None:
            feat_vec = (feat_vec - self.feat_mean) / self.feat_std.clamp(min=1e-6)

        with torch.inference_mode():
            risk_score = torch.softmax(self.classifier(feat_vec), dim=1)[0, 1].item()

        # Step 6: Safety rule — refer if low confidence OR undetermined mask OR high risk
        refer = (
            confidence < 0.7
            or vcdr_label == "undetermined"
            or (not yolo_detected)
            or risk_score > 0.85
        )

        result = {
            "vcdr": round(feats["vcdr"], 4),
            "vcdr_label": vcdr_label,
            "risk_score": round(risk_score, 4),
            "segmentation_confidence": round(confidence, 4),
            "yolo_detected": yolo_detected,
            "refer_to_ophthalmologist": refer,
        }

        # Step 7: Explainability
        if visualize:
            try:
                target_layer = self.segmentor.model.encoder.layer4[-1]
                cam = grad_cam(self.segmentor, tensor, target_layer)
                roi_resized = cv2.resize(roi, (256, 256))
                label_str = f"Risk: {risk_score:.2f} | {vcdr_label}"
                visualize_result(roi_resized, mask, cam, feats["vcdr"], label_str)
            except Exception as e:
                print(f"Visualization failed (non-fatal): {e}")

        return result
