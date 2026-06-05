import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from contextlib import asynccontextmanager

# Global variables for models and data
models_db = {}

class TrafficItem(BaseModel):
    geohash: str = Field(..., example="qp02z1")
    day: int = Field(..., example=49)
    timestamp: str = Field(..., example="2:15")
    RoadType: Optional[str] = Field(None, example="Residential")
    NumberofLanes: int = Field(..., example=2)
    LargeVehicles: str = Field(..., example="Not Allowed")
    Landmarks: str = Field(..., example="Yes")
    Temperature: Optional[float] = Field(None, example=24.5)
    Weather: Optional[str] = Field(None, example="Sunny")

class PredictionResponse(BaseModel):
    Index: int
    demand: float

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load feature pipeline, models, and training dataset for aggregations on startup
    print("Loading models and metadata...")
    try:
        # Load pipeline
        models_db['pipeline'] = joblib.load("models/feature_pipeline.pkl")
        
        # Load weights
        models_db['weights'] = joblib.load("models/ensemble_weights.pkl")
        

        
        # Load all 15 models (5 folds * 3 architectures)
        lgb_models = []
        xgb_models = []
        cat_models = []
        for fold in range(5):
            lgb_models.append(joblib.load(f"models/lgb_fold_{fold}.pkl"))
            xgb_models.append(joblib.load(f"models/xgb_fold_{fold}.pkl"))
            cat_models.append(joblib.load(f"models/cat_fold_{fold}.pkl"))
            
        models_db['lgb_models'] = lgb_models
        models_db['xgb_models'] = xgb_models
        models_db['cat_models'] = cat_models
        
        print("All models loaded successfully!")
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        raise e
    yield
    # Clean up models on shutdown
    models_db.clear()
    print("App resources cleaned up.")

app = FastAPI(
    title="Urban Traffic Demand Prediction API",
    description="FastAPI service for forecasting urban passenger travel demand based on spatial, temporal, infrastructural, and environmental features.",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/health")
def health_check():
    """Verify that the API is healthy and models are successfully loaded in memory."""
    if not models_db:
        return {"status": "unhealthy", "message": "Models not loaded."}
    return {"status": "healthy", "message": "Ready to predict demand."}

@app.post("/predict", response_model=List[PredictionResponse])
def predict_demand(items: List[TrafficItem]):
    """
    Accepts a batch of traffic context items and returns predicted traffic demand [0, 1] for each.
    """
    if not models_db:
        raise HTTPException(status_code=503, detail="Model service is currently unavailable.")
        
    try:
        # Convert requests to pandas DataFrame
        data = [item.dict() for item in items]
        df = pd.DataFrame(data)
        
        # Add index if not present
        if 'Index' not in df.columns:
            df['Index'] = range(len(df))
            
        # Get elements from cache
        pipeline = models_db['pipeline']
        weights = models_db['weights']
        lgb_models = models_db['lgb_models']
        xgb_models = models_db['xgb_models']
        cat_models = models_db['cat_models']
        
        # Pre-process using feature pipeline (is_train=False)
        df_proc = pipeline.transform(df, is_train=False)
        
        # Feature columns list matching training columns
        feature_cols = [
            'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
            'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather',
            'geohash', 'geohash_3', 'geohash_4', 'geohash_5',
            'geohash_morning_demand', 'global_morning_demand',
            'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day',
            'ghts_mean_demand_prev_day'
        ]
        
        X_test = df_proc[feature_cols]
        
        # Cast category columns to string for CatBoost compatibility
        cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
        X_test_cat = X_test.copy()
        for col in cat_cols:
            if col in X_test_cat.columns:
                X_test_cat[col] = X_test_cat[col].astype(str)
                
        # Aggregate predictions
        lgb_preds = np.zeros(len(df))
        xgb_preds = np.zeros(len(df))
        cat_preds = np.zeros(len(df))
        
        for fold in range(5):
            lgb_preds += lgb_models[fold].predict(X_test) / 5.0
            xgb_preds += xgb_models[fold].predict(X_test) / 5.0
            cat_preds += cat_models[fold].predict(X_test_cat) / 5.0
            
        # Blend predictions using optimized weights
        gbdt_preds = weights[0] * lgb_preds + weights[1] * xgb_preds + weights[2] * cat_preds
        gbdt_preds = np.clip(gbdt_preds, 0, 1)
        
        final_preds = gbdt_preds
        
        # Build responses
        response = []
        for idx, pred in zip(df['Index'], final_preds):
            response.append(PredictionResponse(Index=idx, demand=float(pred)))
            
        return response
        
    except KeyError as ke:
        raise HTTPException(status_code=400, detail=f"Missing required feature columns: {str(ke)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
