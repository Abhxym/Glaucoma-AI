import os
from dotenv import load_dotenv
load_dotenv()

import io
import base64
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import traceback

# Import our AI classes
from inference.predict import GlaucomaPredictor
from inference.rag_assistant import GlaucomaRAGAssistant

app = FastAPI(title="Glaucoma CDSS API")

# Allow requests from Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize AI singletons on startup
predictor = None
rag_assistant = None

@app.on_event("startup")
async def load_models():
    global predictor, rag_assistant
    print("Loading AI Models...")
    try:
        predictor = GlaucomaPredictor(config_path="configs/config.yaml")
        rag_assistant = GlaucomaRAGAssistant()
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    """Receives a fundus image, runs pipeline, returns prediction + base64 viz image"""
    if not predictor:
        return {"error": "Models not loaded yet."}
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Save temp for predictor
        os.makedirs("predictions", exist_ok=True)
        tmp_path = "predictions/_api_tmp.jpg"
        cv2.imwrite(tmp_path, img)
        
        # Run prediction
        result = predictor.predict(tmp_path, save_dir="predictions")
        
        # Load visualization image and convert to base64
        vis_img = cv2.imread(result["visual_path"])
        _, buffer = cv2.imencode('.jpg', vis_img)
        vis_base64 = base64.b64encode(buffer).decode('utf-8')
        
        result["visual_base64"] = f"data:image/jpeg;base64,{vis_base64}"
        return result
        
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

class RAGRequest(BaseModel):
    question: str
    prediction_dict: dict

@app.post("/rag")
async def rag_query(req: RAGRequest):
    """Answers a clinical question based on the prediction dictionary context"""
    if not rag_assistant:
        return {"error": "RAG not loaded yet."}
    try:
        answer = rag_assistant.generate_explanation(
            prediction_dict=req.prediction_dict, 
            user_question=req.question
        )
        return {"answer": answer}
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
