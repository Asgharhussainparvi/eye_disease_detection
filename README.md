# Eye Disease Detection API

A basic FastAPI backend that uses a pre-trained Keras model (`.h5`) to detect eye diseases from images. It specifically supports detecting **Cataracts, Diabetic Retinopathy, Glaucoma, and Normal eyes**.

## Project Structure
```text
DiseasePredictionAPI/
├── app/
│   ├── main.py             # Entry point
│   ├── core/
│   │   ├── config.py       # Settings & Env loader
│   │   ├── exceptions.py   # Custom error handling
│   │   └── logging.py      # Logger setup
│   ├── api/
│   │   └── v1/
│   │       └── routes/
│   │           └── prediction.py
│   ├── services/
│   │   └── ml_service.py   # Model loading & Preprocessing
│   ├── models/
│   │   └── Model_2_Training.h5
│   └── schemas/
│       └── prediction_schema.py
├── .env
└── requirements.txt
```

## Setup Instructions

### 1. Clone & Install
Open your terminal in the project root and run:
```bash
pip install -r requirements.txt
```

### 2. Model Placement
Download the `Model_2_Training.h5` file from the Kaggle link provided and place it inside:
`app/models/Model_2_Training.h5`

### 3. Environment Variables
Create a `.env` file in the root directory (already included in the structure):
```env
APP_NAME="Eye Disease Detection API"
MODEL_PATH="app/models/Model_2_Training.h5"
LOG_LEVEL="INFO"
```

## How to Run

Run the server using Uvicorn:
```bash
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

## Using the API

### Interactive Docs
Go to `http://127.0.0.1:8000/docs` to test the API directly from your browser.

### Endpoint: `POST /api/v1/predict`
Upload an image file (JPG/PNG).

**Example Response:**
```json
{
  "filename": "eye_sample.jpg",
  "predictions": [
    {
      "label": "Diabetic Retinopathy",
      "confidence": 0.9994
    },
    {
      "label": "Glaucoma",
      "confidence": 0.0005
    }
    ...
  ]
}
```

## Important Note on Image Sizes
This specific model (`Model_2_Training.h5`) expects an input size of **128x128**. 
If you switch to a different model version (like Model 1), you might need to update the `self.image_size` in `app/services/ml_service.py` to **224x224** to avoid shape mismatch errors.

## Tech Stack
* **FastAPI**: Web framework.
* **TensorFlow/Keras**: Loading and running the `.h5` model.
* **Pillow**: Image resizing and processing.
* **Pydantic**: Data validation and Settings management.