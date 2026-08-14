# Glaucoma AI: Multi-Stage Clinical Decision Support System

Welcome to the **Glaucoma AI** repository! This project implements a state-of-the-art, high-accuracy, multi-modal machine learning pipeline for the automated screening of Glaucoma from retinal fundus images. It also features a production-ready Next.js clinical dashboard designed for doctors and hospital administrators.

---

## 🧠 Core Architecture & Pipeline

The system bridges the gap between deep learning accuracy ("black-box" predictions) and human-readable clinical rules. It utilizes a 4-stage hybrid approach:

### 1. Optic Disc Localization (YOLOv8)
Fundus images are massive and contain vast areas of healthy retina. Passing the entire image into downstream models dilutes their focus and causes out-of-memory errors. 
- **Role:** High-speed bounding box detection.
- **Action:** Rapidly identifies and crops the Region of Interest (ROI) surrounding the optic disc, removing irrelevant background pixels and focusing downstream parameters entirely on critical anatomical structures.

### 2. Geometric Biomarker Extraction (Transformer Segmenter / U-Net++)
Transformers excel at capturing global context (the overall circular shape of the disc), while U-Net architectures excel at localized pixel boundaries.
- **Role:** Performs pixel-perfect multi-class semantic segmentation.
- **Action:** Assigns every pixel in the cropped ROI to one of three classes: Background, Optic Disc, or Optic Cup.
- **Metrics Calculated:** VCDR (Vertical Cup-to-Disc Ratio), Cup Area, Disc Area, and ISNT rule compliance.
- **Loss Function Reasoning:** *Dice Loss + Cross-Entropy (BCE)*. Medical segmentation is highly imbalanced (the cup is a tiny fraction of the image). Dice Loss directly optimizes Intersection-Over-Union, forcing the model to care about the precise boundaries of small structures, while BCE calibrates the pixel probabilities.

### 3. Deep Texture Classification (EfficientNet-B3)
While Stage 2 focuses purely on human-defined geometry (VCDR), this CNN detects subtle textural damage, nerve fiber layer thinning, and hemorrhages that geometric rules miss.
- **Role:** Direct probability prediction from raw pixels.
- **Action:** Analyzes the raw visual texture of the cropped ROI to output a raw Glaucoma Probability.
- **Loss Function Reasoning:** *Focal Loss ($\gamma=2.0$)*. Distinguishing a healthy but naturally large cup from early glaucoma is very difficult. Traditional loss functions would let the model get away with focusing on "easy" cases. Focal Loss explicitly down-weights the easy cases and forces the optimizer to heavily penalize mistakes on the hard, subtle, edge-case samples.

### 4. Ensemble Meta-Fusion (XGBoost)
Why not just average the results? Because the relationship between VCDR and Glaucoma is non-linear. XGBoost uses decision trees that can learn complex rules (e.g., "If VCDR > 0.8, trust the geometry; but if VCDR is borderline 0.6 and CNN Probability is high, then flag as Glaucoma").
- **Role:** Final Meta-Classifier.
- **Action:** Fuses the 11 geometric metrics (Stage 2) with the deep textural probabilities (Stage 3) to make the final clinical decision.
- **Threshold Optimization:** During training, GridSearch is used to optimize the *F2-Score* (prioritizing recall over precision). The pipeline dynamically sets a threshold that strictly guarantees a **$\ge 95\%$ Recall**. 
- **Medical Safety:** In medical screening, missing a sick patient (False Negative) leads to irreversible blindness, whereas a False Positive just leads to a second opinion checkup. The high-recall constraint guarantees maximum medical safety.

---

## 💻 Tech Stack

- **AI/ML:** PyTorch, XGBoost, Ultralytics (YOLOv8), OpenCV, Albumentations, Scikit-learn
- **Backend:** Python, FastAPI, Uvicorn
- **Frontend:** Next.js (React), TailwindCSS, Lucide-React
- **Database / Auth:** Firebase (Authentication & Firestore for Patient Records)

---

## 🚀 Installation & Setup

Ensure you have **Python 3.9+** and **Node.js (v18+)** installed on your machine.

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

### 2. Setup the AI Backend
The backend serves the FastAPI application and loads all PyTorch/XGBoost models into memory.

```bash
# It is highly recommended to use a virtual environment
python -m venv venv
# Windows
.\venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

# Install requirements
pip install -r requirements.txt

# Start the server (runs on port 8000)
python -m uvicorn api:app --port 8000
```

### 3. Setup the Frontend Dashboard
Open a **second terminal window** to start the Next.js frontend.

```bash
cd frontend
npm install
npm run dev
```
Navigate to **`http://localhost:3000`** in your browser to access the beautiful Clinical Dashboard!

*(Note: To create an Admin account on the login screen, use the access code: `ADMIN-SECRET-2026`)*

---

## 🛠️ Usage (Python SDK)

If you don't want to use the Web UI, you can run inference purely via Python on a single fundus image using our `GlaucomaPredictor` class:

```python
from inference.predict import GlaucomaPredictor

# Initialize the pipeline (auto-loads YOLO, Seg, CNN, and XGBoost)
predictor = GlaucomaPredictor(config_path="configs/config.yaml")

# Run prediction
result = predictor.predict("path/to/your/fundus_image.jpg")

print(f"Diagnosis: {result['diagnosis']}")
print(f"Glaucoma Probability: {result['glaucoma_probability'] * 100:.2f}%")
print(f"VCDR: {result['biomarkers']['vcdr']:.2f}")
print(f"ISNT Rule Intact: {result['biomarkers']['isnt_valid']}")

# The pipeline automatically generates a clinical visualization
print(f"Visualization saved to: {result['visual_path']}")
```

---

## 📂 Repository Structure

- `/frontend/` - Complete Next.js source code for the Clinical Dashboard.
- `/configs/` - `.yaml` files containing hyperparameter and path configurations.
- `/inference/` - Core execution scripts linking the AI models together (`predict.py`, `biomarkers.py`).
- `/models/` - PyTorch neural network architecture definitions (`deep_classifier.py`, `transformer_segmenter.py`, `unetpp.py`).
- `/training/` - Standalone training loops for each stage (Segmentation, Classification, Meta-Fusion).
- `/checkpoints/` - *(Excluded via gitignore)* Where the heavy `.pt` model weights are stored locally.
- `/data/` - Dataset loading, ROI cropping, and augmentation utilities.
- `api.py` - The FastAPI server endpoint definition.

---

## 📊 Re-Training the Models

If you have a local dataset and wish to re-train the models to generate new accuracy metrics and ROC/PR curves, you can use the unified training script:

```bash
# Train the entire pipeline from scratch
python train_full_pipeline.py --stage all

# Or, just re-train the XGBoost fusion classifier to adjust the recall threshold
python train_full_pipeline.py --stage meta_classifier
```

*(Accuracy metrics and charts will automatically be saved to the `checkpoints/` directory).*
