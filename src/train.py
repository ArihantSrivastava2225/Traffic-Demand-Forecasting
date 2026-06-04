import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from src.features import FeaturePipeline

def train_pipeline():
    train_path = r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic\dataset\train.csv"
    print(f"Loading train data from {train_path}...")
    train = pd.read_csv(train_path)
    
    # Initialize and fit FeaturePipeline
    print("Fitting FeaturePipeline...")
    pipeline = FeaturePipeline()
    pipeline.fit(train)
    
    # Save the pipeline
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/feature_pipeline.pkl")
    print("Saved feature pipeline to models/feature_pipeline.pkl")
    
    # Transform train data
    print("Pre-processing train data (coordinates, time, daily morning aggregates)...")
    train_proc = pipeline.transform(train)
    
    # Columns to use for training
    feature_cols = [
        'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
        'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather',
        'geohash', 'geohash_3', 'geohash_4', 'geohash_5',
        'geohash_morning_demand', 'global_morning_demand',
        'geohash_mean_demand', 'geohash_std_demand', 
        'timestamp_mean_demand', 'timestamp_std_demand',
        'ghts_mean_demand'
    ]
    
    # Initialize variables to store OOF (out-of-fold) predictions
    lgb_oof = np.zeros(len(train))
    xgb_oof = np.zeros(len(train))
    cat_oof = np.zeros(len(train))
    
    # K-Fold split setup
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    lgb_models = []
    xgb_models = []
    cat_models = []
    
    print("\nStarting 5-Fold Cross-Validation with robust parameters (learning_rate=0.05)...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_proc)):
        print(f"\n--- Fold {fold + 1} ---")
        
        # Get raw fold slices
        train_fold_raw = train.iloc[train_idx]
        val_fold_raw = train.iloc[val_idx]
        
        # Get pre-processed fold slices
        train_fold_proc = train_proc.iloc[train_idx].copy()
        val_fold_proc = train_proc.iloc[val_idx].copy()
        
        # Compute target aggregates out-of-fold to prevent leakage
        train_fold_feats = pipeline.compute_target_aggregates(train_fold_raw, train_fold_proc, m=15)
        val_fold_feats = pipeline.compute_target_aggregates(train_fold_raw, val_fold_proc, m=15)
        
        X_train, y_train = train_fold_feats[feature_cols], train_fold_feats['demand']
        X_val, y_val = val_fold_feats[feature_cols], val_fold_feats['demand']
        
        # 1. Train LightGBM
        print("Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(
            n_estimators=1200,
            learning_rate=0.05,
            num_leaves=63,
            random_state=42,
            verbose=-1,
            n_jobs=-1
        )
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        lgb_oof[val_idx] = lgb_model.predict(X_val)
        lgb_models.append(lgb_model)
        joblib.dump(lgb_model, f"models/lgb_fold_{fold}.pkl")
        
        # 2. Train XGBoost
        print("Training XGBoost...")
        xgb_model = xgb.XGBRegressor(
            n_estimators=1200,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=50
        )
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        xgb_oof[val_idx] = xgb_model.predict(X_val)
        xgb_models.append(xgb_model)
        joblib.dump(xgb_model, f"models/xgb_fold_{fold}.pkl")
        
        # 3. Train CatBoost
        print("Training CatBoost...")
        cat_model = CatBoostRegressor(
            iterations=1200,
            learning_rate=0.05,
            depth=6,
            random_state=42,
            verbose=False,
            thread_count=-1,
            early_stopping_rounds=50
        )
        cat_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val)
        )
        cat_oof[val_idx] = cat_model.predict(X_val)
        cat_models.append(cat_model)
        joblib.dump(cat_model, f"models/cat_fold_{fold}.pkl")
        
    print("\n=== Validation Results ===")
    
    # Clip predictions to target range [0, 1]
    lgb_oof = np.clip(lgb_oof, 0, 1)
    xgb_oof = np.clip(xgb_oof, 0, 1)
    cat_oof = np.clip(cat_oof, 0, 1)
    
    y_true = train['demand']
    for name, oof in [("LightGBM", lgb_oof), ("XGBoost", xgb_oof), ("CatBoost", cat_oof)]:
        rmse = np.sqrt(mean_squared_error(y_true, oof))
        mae = mean_absolute_error(y_true, oof)
        r2 = r2_score(y_true, oof)
        print(f"{name:10s} -> OOF RMSE: {rmse:.5f} | OOF MAE: {mae:.5f} | OOF R2 Accuracy (Variance Explained): {r2 * 100:.2f}%")
        
    # Use a robust, diverse blend weights to ensure high generalization
    opt_weights = [0.25, 0.35, 0.40]
    print(f"\nUsing Diverse Blend Weights -> LightGBM: {opt_weights[0]:.2f} | XGBoost: {opt_weights[1]:.2f} | CatBoost: {opt_weights[2]:.2f}")
    
    # Save the ensemble weights
    joblib.dump(opt_weights, "models/ensemble_weights.pkl")
    print("Saved ensemble weights to models/ensemble_weights.pkl")
    
    # Calculate Blend Ensemble OOF Performance
    blend_oof = opt_weights[0] * lgb_oof + opt_weights[1] * xgb_oof + opt_weights[2] * cat_oof
    blend_oof = np.clip(blend_oof, 0, 1)
    
    blend_rmse = np.sqrt(mean_squared_error(y_true, blend_oof))
    blend_mae = mean_absolute_error(y_true, blend_oof)
    blend_r2 = r2_score(y_true, blend_oof)
    print(f"\n{'Ensemble Blend':18s} -> OOF RMSE: {blend_rmse:.5f} | OOF MAE: {blend_mae:.5f} | OOF R2 Accuracy (Variance Explained): {blend_r2 * 100:.2f}%")
    
    # Feature Importance (LightGBM fold 0 as reference)
    imp_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': lgb_models[0].feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    print("\nFeature Importances (LightGBM Fold 1):")
    print(imp_df.head(10))

if __name__ == "__main__":
    train_pipeline()
