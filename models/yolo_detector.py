import torch
from ultralytics import YOLO


class DiscDetector:
    def __init__(self, weights_path=None, model_name="yolov8n.pt"):
        import os
        self.model = YOLO(weights_path if weights_path and os.path.exists(weights_path) else model_name)


    def train(self, data_yaml: str, epochs: int = 50, imgsz: int = 640):
        self.model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, task="detect")

    def detect(self, image_path: str, conf: float = 0.5):
        """Returns [x1, y1, x2, y2] of highest-confidence disc box, or None."""
        results = self.model(image_path, conf=conf, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None
        best = boxes.xyxy[boxes.conf.argmax()].cpu().numpy().astype(int)
        return best.tolist()

    def save(self, path: str):
        self.model.save(path)
