import os
import yaml
import random
import torch
import numpy as np
import argparse


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_cfg(path: str) -> dict:
    path = os.path.normpath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def run_train(cfg):
    print(f"Device: {DEVICE}")
    set_global_seed(42)

    print("\nStep 1: Train YOLO via:")
    print("  yolo detect train data=configs/yolo_data.yaml model=yolov8n.pt epochs=50\n")

    print("Step 2: SSL pretraining...")
    from training.train_ssl import train_ssl
    train_ssl(cfg, DEVICE)

    print("\nStep 3: Supervised U-Net++ training...")
    from training.train_segmentation import train_unetpp
    train_unetpp(cfg, device=DEVICE)

    print("\nStep 4: Semi-supervised loop...")
    from training.semi_supervised import semi_supervised_loop
    semi_supervised_loop(cfg, DEVICE)

    print("\nAll training complete.")


def run_inference(config_path: str, image_path: str):
    image_path = os.path.normpath(image_path)
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    from inference.predict import GlaucomaPredictor
    predictor = GlaucomaPredictor(config_path, DEVICE)
    result = predictor.predict(image_path)

    print("\n── Result ──")
    print(f"  Diagnosis: {result['diagnosis']}")
    print(f"  Glaucoma Probability: {result['glaucoma_probability'] * 100:.2f}%")
    print(f"  CNN Raw Probability: {result['cnn_raw_probability'] * 100:.2f}%")
    print(f"  Clinical Audit Overlay Saved: {result['visual_path']}")
    
    if result.get("is_borderline"):
        print(f"\n  {result['warning_message']}")
        
    print("\n  Biomarkers:")
    for k, v in result['biomarkers'].items():
        print(f"    {k}: {v}")
    
    if result["diagnosis"] == "Glaucoma":
        print("\n  ⚠ REFER TO OPHTHALMOLOGIST")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "infer"], required=True)
    parser.add_argument("--image", type=str, help="Image path for inference")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_cfg(args.config)

    if args.mode == "train":
        run_train(cfg)
    elif args.mode == "infer":
        if not args.image:
            parser.error("--image is required for inference mode")
        run_inference(args.config, args.image)
