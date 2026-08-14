"""
GlaucomaAI Deployment — Usage Example
=======================================
Demonstrates how to use GlaucomaPredictor and GlaucomaRAGAssistant
in any external project.

Setup:
    1. Copy the .env file (or set PINECONE_API_KEY + GEMINI_API_KEY as env vars)
    2. pip install -r requirements_deploy.txt
    3. Ensure model checkpoints are in: checkpoints/ folder
    4. Run: python usage_example.py
"""

import os
from inference.predict import GlaucomaPredictor
from inference.rag_assistant import GlaucomaRAGAssistant

# ─── Step 1: Initialize the AI Pipeline ──────────────────────────────────────
# This loads YOLO, Transformer Segmenter, EfficientNet-B3, and XGBoost into memory.
predictor = GlaucomaPredictor(config_path="configs/config.yaml")

# ─── Step 2: Run Prediction on a Fundus Image ────────────────────────────────
IMAGE_PATH = "path/to/your/fundus_image.jpg"   # ← change this

result = predictor.predict(IMAGE_PATH, save_dir="predictions")

print("=" * 50)
print(f"Diagnosis       : {result['diagnosis']}")
print(f"Probability     : {result['glaucoma_probability'] * 100:.1f}%")
print(f"VCDR            : {result['biomarkers']['vcdr']:.4f}")
print(f"HCDR            : {result['biomarkers']['hcdr']:.4f}")
print(f"ISNT Compliance : {result['biomarkers']['isnt_compliance']}")
print(f"Visualization   : {result['visual_path']}")
if result["warning_message"]:
    print(f"⚠️  {result['warning_message']}")
print("=" * 50)

# ─── Step 3: Initialize the RAG Clinical Assistant ───────────────────────────
# API keys are auto-loaded from .env file in the project root.
# You can also pass them explicitly:
#   rag = GlaucomaRAGAssistant(pinecone_api_key="...", gemini_api_key="...")
rag = GlaucomaRAGAssistant()

# ─── Step 4: Build / Sync the Pinecone Knowledge Base ────────────────────────
# Only needs to run ONCE (or whenever you add new .txt files to data/knowledge_base/)
rag.build_knowledge_base(kb_dir="data/knowledge_base")

# ─── Step 5: Ask a Clinical Question ─────────────────────────────────────────
question = "Why is this patient classified as Glaucoma and what does the VCDR mean?"

answer = rag.generate_explanation(
    prediction_dict=result,
    user_question=question
)

print(f"\nUser Question: {question}")
print(f"\nClinical AI Response:\n{answer}")
