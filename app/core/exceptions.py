from fastapi import HTTPException, status

class ModelLoadError(HTTPException):
    def __init__(self, detail: str = "Could not load ML model"):
        super().__init__(status_code=status.HTTP_500_INTERNAL_SERVER_SERVER_ERROR, detail=detail)

class PredictionError(HTTPException):
    def __init__(self, detail: str = "Error during model prediction"):
        super().__init__(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail)