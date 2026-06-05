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
    
    # 1. Fit the final production pipeline on the entire train dataset
    print("Fitting production FeaturePipeline on full training data...")
    prod_pipeline = FeaturePipeline()
    prod_pipeline.fit(train)
    
    # Save the production pipeline
    os.makedirs("models", exist_ok=True)
    joblib.dump(prod_pipeline, "models/feature_pipeline.pkl")
    print("Saved feature pipeline to models/feature_pipeline.pkl")
    
    # Columns to use for training
    feature_cols = [
        'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
        'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather',
        'geohash', 'geohash_3', 'geohash_4', 'geohash_5',
        'geohash_morning_demand', 'global_morning_demand',
        'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day',
        'ghts_mean_demand_prev_day'
    ]
    
    # Load tuned parameters if available
    best_params = {}
    if os.path.exists("models/best_params.pkl"):
        best_params = joblib.load("models/best_params.pkl")
        print("\nLoaded Optuna-tuned hyperparameters successfully!")
    else:
        print("\nNo custom parameters found. Using robust defaults.")
        
    # Separate Day 48 and Day 49 morning
    d48 = train[train['day'] == 48].copy()
    d49 = train[train['day'] == 49].copy()
    
    # Initialize variables to store OOF (out-of-fold) predictions for Day 49 morning validation
    lgb_oof = np.zeros(len(d49))
    xgb_oof = np.zeros(len(d49))
    cat_oof = np.zeros(len(d49))
    
    # K-Fold split setup on Day 49 morning
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    lgb_models = []
    xgb_models = []
    cat_models = []
    
    print("\nStarting 5-Fold Cross-Validation on Day 49 Morning...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(d49)):
        print(f"\n--- Fold {fold + 1} ---")
        
        # Train fold gets all of Day 48 + 80% of Day 49 morning
        train_fold_raw = pd.concat([d48, d49.iloc[train_idx]], ignore_index=True)
        val_fold_raw = d49.iloc[val_idx].copy()
        
        # Fit and transform fold-specific pipeline to prevent ANY leakage
        fold_pipeline = FeaturePipeline()
        fold_pipeline.fit(train_fold_raw)
        
        train_fold_proc = fold_pipeline.transform(train_fold_raw, is_train=True)
        val_fold_proc = fold_pipeline.transform(val_fold_raw, is_train=False)
        
        X_train, y_train = train_fold_proc[feature_cols], train_fold_proc['demand']
        X_val, y_val = val_fold_proc[feature_cols], val_fold_proc['demand']
        
        # 1. Train LightGBM
        print("Training LightGBM...")
        lgb_cfg = {
            'n_estimators': 1200,
            'learning_rate': 0.05,
            'num_leaves': 63,
            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1
        }
        if 'lgb' in best_params:
            lgb_cfg.update(best_params['lgb'])
            lgb_cfg['n_estimators'] = 2500  # allow more trees with early stopping
        lgb_model = lgb.LGBMRegressor(**lgb_cfg)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        lgb_oof[val_idx] = lgb_model.predict(X_val)
        lgb_models.append(lgb_model)
        joblib.dump(lgb_model, f"models/lgb_fold_{fold}.pkl")
        
        # 2. Train XGBoost
        # 2. Train XGBoost
        print("Training XGBoost...")
        xgb_cfg = {
            'n_estimators': 1200,
            'learning_rate': 0.05,
            'max_depth': 6,
            'random_state': 42,
            'n_jobs': -1,
            'early_stopping_rounds': 50,
            'enable_categorical': True  # Native categorical support
        }
        if 'xgb' in best_params:
            xgb_cfg.update(best_params['xgb'])
            xgb_cfg['n_estimators'] = 2500
            xgb_cfg['early_stopping_rounds'] = 100
        xgb_model = xgb.XGBRegressor(**xgb_cfg)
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
        cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
        cat_features_idx = [feature_cols.index(c) for c in cat_cols if c in feature_cols]
        
        # Convert category columns to string for CatBoost compatibility
        X_train_cat = X_train.copy()
        X_val_cat = X_val.copy()
        for col in cat_cols:
            if col in X_train_cat.columns:
                X_train_cat[col] = X_train_cat[col].astype(str)
                X_val_cat[col] = X_val_cat[col].astype(str)
                
        cat_model = CatBoostRegressor(
            iterations=1500,
            learning_rate=0.04,
            depth=6,
            random_state=42,
            verbose=False,
            thread_count=-1,
            early_stopping_rounds=100,
            cat_features=cat_features_idx
        )
        cat_model.fit(
            X_train_cat, y_train,
            eval_set=(X_val_cat, y_val)
        )
        cat_oof[val_idx] = cat_model.predict(X_val_cat)
        cat_models.append(cat_model)
        joblib.dump(cat_model, f"models/cat_fold_{fold}.pkl")
        
    print("\n=== Validation Results ===")
    
    # Clip predictions to target range [0, 1]
    lgb_oof = np.clip(lgb_oof, 0, 1)
    xgb_oof = np.clip(xgb_oof, 0, 1)
    cat_oof = np.clip(cat_oof, 0, 1)
    
    y_true = d49['demand'].values
    for name, oof in [("LightGBM", lgb_oof), ("XGBoost", xgb_oof), ("CatBoost", cat_oof)]:
        rmse = np.sqrt(mean_squared_error(y_true, oof))
        mae = mean_absolute_error(y_true, oof)
        r2 = r2_score(y_true, oof)
        print(f"{name:10s} -> OOF RMSE: {rmse:.5f} | OOF MAE: {mae:.5f} | OOF R2 Accuracy (Variance Explained): {r2 * 100:.2f}%")
        
    # Optimize ensemble weights dynamically using SLSQP
    from scipy.optimize import minimize
    
    def objective(w_candidate):
        w = w_candidate / np.sum(w_candidate)
        blend = w[0] * lgb_oof + w[1] * xgb_oof + w[2] * cat_oof
        blend = np.clip(blend, 0, 1)
        return -r2_score(y_true, blend)
        
    init_weights = [1/3, 1/3, 1/3]
    bounds = [(0, 1), (0, 1), (0, 1)]
    res = minimize(objective, init_weights, method='SLSQP', bounds=bounds)
    
    opt_weights = list(res.x / np.sum(res.x))
    print(f"\nUsing Optimized Blend Weights -> LightGBM: {opt_weights[0]:.4f} | XGBoost: {opt_weights[1]:.4f} | CatBoost: {opt_weights[2]:.4f}")
    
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
