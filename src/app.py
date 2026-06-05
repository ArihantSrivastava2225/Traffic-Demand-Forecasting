import os
import joblib
import pandas as pd
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from contextlib import asynccontextmanager

from src.models import TabularDataset, TabularMLP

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
    # Load feature pipeline, models, and metadata on startup
    print("Loading models and metadata...")
    try:
        # Load pipeline
        models_db['pipeline'] = joblib.load("models/feature_pipeline.pkl")
        
        # Load weights
        models_db['weights'] = joblib.load("models/ensemble_weights.pkl")
        
        # Load scaler metadata
        models_db['scaler_metadata'] = joblib.load("models/scaler_metadata.pkl")
        
        # Load all 5 folds of LightGBM, XGBoost, CatBoost, and PyTorch MLP models
        xgb_models = []
        cat_models = []
        mlp_models = []
        
        mlp_cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
        pipeline = models_db['pipeline']
        
        # Reconstruct embedding sizes config for MLP
        embedding_sizes = []
        for col in mlp_cat_cols:
            num_classes = len(pipeline.cat_mappings[col]) + 2
            emb_dim = min(32, (num_classes + 1) // 2)
            embedding_sizes.append((num_classes, emb_dim))
            
        for fold in range(5):
            xgb_models.append(joblib.load(f"models/xgb_fold_{fold}.pkl"))
            cat_models.append(joblib.load(f"models/cat_fold_{fold}.pkl"))
            
            mlp_model = TabularMLP(embedding_sizes, 14, dropout=0.3)  # 14 numeric features
            mlp_model.load_state_dict(torch.load(f"models/pytorch_fold_{fold}.pt"))
            mlp_model.eval()
            mlp_models.append(mlp_model)
            
        models_db['xgb_models'] = xgb_models
        models_db['cat_models'] = cat_models
        models_db['mlp_models'] = mlp_models
        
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
    description="FastAPI service for forecasting travel demand based on spatial, temporal, and environmental features.",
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
        
        if 'Index' not in df.columns:
            df['Index'] = range(len(df))
            
        pipeline = models_db['pipeline']
        weights = models_db['weights']
        scaler_metadata = models_db['scaler_metadata']
        xgb_models = models_db['xgb_models']
        cat_models = models_db['cat_models']
        mlp_models = models_db['mlp_models']
        
        # Pre-process using feature pipeline
        df_proc = pipeline.transform(df, is_train=False)
        
        cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
        num_cols = [
            'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
            'NumberofLanes', 'Temperature',
            'geohash_morning_demand', 'global_morning_demand',
            'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day',
            'ghts_mean_demand_prev_day'
        ]
        feature_cols = num_cols + cat_cols
        X_test = df_proc[feature_cols]
        
        # 1. Scale numeric features for PyTorch MLP
        means_dict = scaler_metadata['means']
        stds_dict = scaler_metadata['stds']
        X_test_num = np.zeros((len(df), len(num_cols)), dtype=np.float32)
        for i, col in enumerate(num_cols):
            m = means_dict[col]
            s = stds_dict[col]
            X_test_num[:, i] = (X_test[col].values - m) / s
            
        # 2. Map categoricals for PyTorch MLP (+1)
        mlp_cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
        X_test_cat_list = []
        for col in mlp_cat_cols:
            codes = X_test[col].cat.codes.values + 1
            X_test_cat_list.append(codes)
        X_test_cat = np.stack(X_test_cat_list, axis=1).astype(np.int64)
        
        # 3. Preprocess inputs for CatBoost
        X_test_cb = X_test.copy()
        for col in cat_cols:
            X_test_cb[col] = X_test_cb[col].astype(str)
            
        # Run inference across all 5 folds
        mlp_preds = np.zeros(len(df))
        xgb_preds = np.zeros(len(df))
        cat_preds = np.zeros(len(df))
        
        with torch.no_grad():
            t_num = torch.tensor(X_test_num)
            t_cat = torch.tensor(X_test_cat)
            for fold in range(5):
                mlp_preds += mlp_models[fold](t_num, t_cat).numpy() / 5.0
                xgb_preds += xgb_models[fold].predict(X_test) / 5.0
                cat_preds += cat_models[fold].predict(X_test_cb) / 5.0
                
        # Blend predictions using optimized weights
        final_preds = weights[0] * mlp_preds + weights[1] * xgb_preds + weights[2] * cat_preds
        final_preds = np.clip(final_preds, 0, 1)
        
        # Build responses
        response = []
        for idx, pred in zip(df['Index'], final_preds):
            response.append(PredictionResponse(Index=idx, demand=float(pred)))
            
        return response
        
    except KeyError as ke:
        raise HTTPException(status_code=400, detail=f"Missing required feature columns: {str(ke)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
