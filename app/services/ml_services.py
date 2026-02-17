# app/services/ml_service.py

import numpy as np
import tensorflow as tf
from PIL import Image
import io
import logging
from app.core.config import settings
from app.core.exceptions import ModelLoadError, PredictionError

logger = logging.getLogger(__name__)

class MLService:
    def __init__(self):
        self.model = None
        self.labels = ['Cataract', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']
        
        # UPDATE THIS LINE: The Kaggle Model_2 expects 128x128
        self.image_size = (128, 128) 
        
        self.load_model()

    def load_model(self):
        try:
            # Using absolute path logic for Windows/Linux compatibility
            import os
            base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
            full_path = os.path.join(base_path, settings.MODEL_PATH)
            
            logger.info(f"Loading model from {full_path}...")
            self.model = tf.keras.models.load_model(full_path)
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            self.model = None

    def preprocess_image(self, image_bytes: bytes):
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            # Resize to 128x128
            img = img.resize(self.image_size)
            
            # Convert to array and normalize
            img_array = np.array(img) / 255.0
            
            # Add batch dimension: result shape will be (1, 128, 128, 3)
            img_array = np.expand_dims(img_array, axis=0)
            return img_array.astype(np.float32)
        except Exception as e:
            raise PredictionError(detail=f"Preprocessing failed: {str(e)}")

    async def predict(self, image_bytes: bytes):
        if self.model is None:
            raise ModelLoadError(detail="Model is not loaded.")

        img_array = self.preprocess_image(image_bytes)
        
        try:
            # Inference
            predictions = self.model.predict(img_array)[0]
            
            results = []
            for i, confidence in enumerate(predictions):
                results.append({
                    "label": self.labels[i],
                    "confidence": float(confidence)
                })
            
            return sorted(results, key=lambda x: x['confidence'], reverse=True)
        except Exception as e:
            # This captures the Sequential.call() error you saw
            logger.error(f"Prediction Error: {str(e)}")
            raise PredictionError(detail=f"Model Inference Error: {str(e)}")

ml_service = MLService()