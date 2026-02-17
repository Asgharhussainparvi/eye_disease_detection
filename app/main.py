from fastapi import FastAPI
from app.api.v1.routes import prediction
from app.core.config import settings
from app.core.logging import setup_logging

setup_logging()

app = FastAPI(
    title=settings.APP_NAME,
    description="API for detecting eye diseases (Cataract, Glaucoma, Retinopathy) using Deep Learning"
)

app.include_router(prediction.router, prefix="/api/v1", tags=["Eye Disease Detection"])

@app.get("/")
async def root():
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "docs": "/docs",
        "status": "active"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)