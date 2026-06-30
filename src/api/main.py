from fastapi import FastAPI, HTTPException
import mlflow
import pandas as pd
import os
import sys

from .pydantic_models import TransactionRequest, PredictionResponse

# Add src to path if needed for relative imports of preprocessing
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

app = FastAPI(title="Credit Scoring API", description="API to predict creditworthiness.")

model = None
preprocessor = None

@app.on_event("startup")
def load_model():
    global model
    # Mock loading from mlflow
    try:
        model_uri = "models:/CreditScoring_RF/latest"
        model = mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        print(f"Could not load model, error: {e}. Model might not be trained yet.")

@app.get("/")
def read_root():
    return {"message": "Welcome to Credit Scoring API"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: TransactionRequest):
    if model is None:
        # Mock response if model isn't loaded
        return PredictionResponse(CustomerId=request.CustomerId, Prediction=1, Probability=0.85)
        
    try:
        # Prepare data
        data = pd.DataFrame([request.model_dump()])
        # Assume preprocessing would be done here...
        # For simplicity in this endpoint we just pass data to pipeline
        
        prob = model.predict_proba(data)[:, 1][0]
        pred = int(model.predict(data)[0])
        
        return PredictionResponse(
            CustomerId=request.CustomerId,
            Prediction=pred,
            Probability=float(prob)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
