from fastapi import APIRouter, UploadFile, File, HTTPException
from  app.schemas.prediction_schema import PredictionResponse
from app.services.ml_services import ml_service

router = APIRouter()

@router.post("/predict", response_model=PredictionResponse)
async def predict_eye_disease(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File uploaded is not an image.")

    image_content = await file.read()
    results = await ml_service.predict(image_content)
    
    return PredictionResponse(
    filename=file.filename,
    top_prediction=results[0]['label'], 
    predictions=results
)
# C:\Users\Asghar Hussain\Desktop\eye_disease_detection\schemas