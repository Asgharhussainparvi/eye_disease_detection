from pydantic import BaseModel
from typing import List

class PredictionResult(BaseModel):
    label: str
    confidence: float

class PredictionResponse(BaseModel):
    filename: str
    top_prediction: str  # Added this
    predictions: List[PredictionResult]