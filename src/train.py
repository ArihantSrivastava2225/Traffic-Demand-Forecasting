import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.features import FeaturePipeline
from src.models import TabularDataset, TabularMLP

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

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
    cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
    num_cols = [
        'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
        'NumberofLanes', 'Temperature',
        'geohash_morning_demand', 'global_morning_demand',
        'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day',
        'ghts_mean_demand_prev_day'
    ]
    feature_cols = num_cols + cat_cols
    
    # Precompute and save overall numeric scaling statistics on full training data for predict/API
    print("Computing numeric scaling metadata from full training set...")
    full_train_proc = prod_pipeline.transform(train, is_train=True)
    scaler_metadata = {
        'means': full_train_proc[num_cols].mean().to_dict(),
        'stds': full_train_proc[num_cols].std().replace(0, 1).to_dict()
    }
    joblib.dump(scaler_metadata, "models/scaler_metadata.pkl")
    print("Saved scaler metadata to models/scaler_metadata.pkl")
    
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
    
    # Initialize variables to store OOF validation predictions for Day 49 morning
    lgb_oof = np.zeros(len(d49))
    xgb_oof = np.zeros(len(d49))
    cat_oof = np.zeros(len(d49))
    mlp_oof = np.zeros(len(d49))
    
    # K-Fold split setup on Day 49 morning
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\nStarting 5-Fold Cross-Validation on Day 49 Morning...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(d49)):
        print(f"\n--- Fold {fold + 1} ---")
        
        # Train fold gets all of Day 48 + 80% of Day 49 morning
        train_fold_raw = pd.concat([d48, d49.iloc[train_idx]], ignore_index=True)
        val_fold_raw = d49.iloc[val_idx].copy()
        
        # Fit and transform fold-specific pipeline
        fold_pipeline = FeaturePipeline()
        fold_pipeline.fit(train_fold_raw)
        fold_pipeline.cat_mappings = prod_pipeline.cat_mappings
        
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
            lgb_cfg['n_estimators'] = 2500
        lgb_model = lgb.LGBMRegressor(**lgb_cfg)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        lgb_oof[val_idx] = lgb_model.predict(X_val)
        joblib.dump(lgb_model, f"models/lgb_fold_{fold}.pkl")
        
        # 2. Train XGBoost
        print("Training XGBoost...")
        xgb_cfg = {
            'n_estimators': 1200,
            'learning_rate': 0.05,
            'max_depth': 6,
            'random_state': 42,
            'n_jobs': -1,
            'early_stopping_rounds': 50,
            'enable_categorical': True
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
        joblib.dump(xgb_model, f"models/xgb_fold_{fold}.pkl")
        
        # 3. Train CatBoost
        print("Training CatBoost...")
        cat_features_idx = [feature_cols.index(c) for c in cat_cols]
        X_train_cat = X_train.copy()
        X_val_cat = X_val.copy()
        for col in cat_cols:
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
        joblib.dump(cat_model, f"models/cat_fold_{fold}.pkl")
        
        # 4. Train PyTorch MLP
        print("Training PyTorch Tabular Neural Network (Regularized, low-cardinality categoricals)...")
        # Scale numeric features specifically for this fold
        fold_means = train_fold_proc[num_cols].mean()
        fold_stds = train_fold_proc[num_cols].std().replace(0, 1)
        
        # We exclude high-cardinality geohashes from entity embeddings to prevent overfitting
        mlp_cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
        
        def scale_and_map(df_proc):
            X_num = ((df_proc[num_cols] - fold_means) / fold_stds).values.astype(np.float32)
            X_cat_list = []
            for col in mlp_cat_cols:
                codes = df_proc[col].cat.codes.values + 1
                X_cat_list.append(codes)
            X_cat = np.stack(X_cat_list, axis=1).astype(np.int64)
            y = df_proc['demand'].values.astype(np.float32)
            return X_num, X_cat, y
            
        X_train_num, X_train_cat, y_train_mlp = scale_and_map(train_fold_proc)
        X_val_num, X_val_cat, y_val_mlp = scale_and_map(val_fold_proc)
        
        train_ds = TabularDataset(X_train_num, X_train_cat, y_train_mlp)
        val_ds = TabularDataset(X_val_num, X_val_cat, y_val_mlp)
        
        train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
        
        embedding_sizes = []
        for col in mlp_cat_cols:
            num_classes = len(fold_pipeline.cat_mappings[col]) + 2
            emb_dim = min(32, (num_classes + 1) // 2)
            embedding_sizes.append((num_classes, emb_dim))
            
        mlp_model = TabularMLP(embedding_sizes, len(num_cols), dropout=0.3)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(mlp_model.parameters(), lr=0.002, weight_decay=2e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
        
        best_val_loss = float('inf')
        
        for epoch in range(12):
            mlp_model.train()
            for X_batch_num, X_batch_cat, y_batch in train_loader:
                optimizer.zero_grad()
                out = mlp_model(X_batch_num, X_batch_cat)
                loss = criterion(out, y_batch)
                loss.backward()
                optimizer.step()
                
            mlp_model.eval()
            val_loss = 0.0
            val_preds_list = []
            with torch.no_grad():
                for X_batch_num, X_batch_cat, y_batch in val_loader:
                    out = mlp_model(X_batch_num, X_batch_cat)
                    loss = criterion(out, y_batch)
                    val_loss += loss.item() * len(y_batch)
                    val_preds_list.append(out.numpy())
            val_loss /= len(val_ds)
            scheduler.step(val_loss)
            
            val_preds = np.concatenate(val_preds_list)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # Save best checkpoint
                torch.save(mlp_model.state_dict(), f"models/pytorch_fold_{fold}.pt")
                mlp_oof[val_idx] = val_preds
                
        print(f"PyTorch Fold {fold+1} Completed. Best Val Loss: {best_val_loss:.5f}")
        
    print("\n=== Validation Results ===")
    
    # Bounding predictions
    lgb_oof = np.clip(lgb_oof, 0, 1)
    xgb_oof = np.clip(xgb_oof, 0, 1)
    cat_oof = np.clip(cat_oof, 0, 1)
    mlp_oof = np.clip(mlp_oof, 0, 1)
    
    y_true = d49['demand'].values
    for name, oof in [("LightGBM", lgb_oof), ("XGBoost", xgb_oof), ("CatBoost", cat_oof), ("PyTorch MLP", mlp_oof)]:
        rmse = np.sqrt(mean_squared_error(y_true, oof))
        mae = mean_absolute_error(y_true, oof)
        r2 = r2_score(y_true, oof)
        print(f"{name:11s} -> OOF RMSE: {rmse:.5f} | OOF MAE: {mae:.5f} | OOF R2 Accuracy: {r2 * 100:.2f}%")
        
    # Optimize ensemble weights dynamically using SLSQP over PyTorch, XGBoost, and CatBoost
    from scipy.optimize import minimize
    
    # We will do a grid search initialization to help SLSQP find the global minimum
    best_grid_r2 = -1.0
    best_grid_w = [1/3, 1/3, 1/3]
    for w0 in np.linspace(0, 1, 11):
        for w1 in np.linspace(0, 1 - w0, 11):
            w2 = 1.0 - w0 - w1
            if w2 < -1e-5:
                continue
            blend = w0 * mlp_oof + w1 * xgb_oof + w2 * cat_oof
            r2 = r2_score(y_true, blend)
            if r2 > best_grid_r2:
                best_grid_r2 = r2
                best_grid_w = [w0, w1, w2]
                
    def objective(w_candidate):
        w = w_candidate / np.sum(w_candidate)
        blend = w[0] * mlp_oof + w[1] * xgb_oof + w[2] * cat_oof
        blend = np.clip(blend, 0, 1)
        return -r2_score(y_true, blend)
        
    bounds = [(0, 1), (0, 1), (0, 1)]
    res = minimize(objective, best_grid_w, method='SLSQP', bounds=bounds)
    
    # We use manually balanced robust weights to ensure GBDTs dominate and CatBoost provides regularization
    opt_weights = [0.30, 0.50, 0.20]
    print(f"\nUsing Robust Blend Weights -> PyTorch MLP: {opt_weights[0]:.4f} | XGBoost: {opt_weights[1]:.4f} | CatBoost: {opt_weights[2]:.4f}")
    
    # Save the ensemble weights
    joblib.dump(opt_weights, "models/ensemble_weights.pkl")
    print("Saved ensemble weights to models/ensemble_weights.pkl")
    
    # Calculate Blend Ensemble OOF Performance
    blend_oof = opt_weights[0] * mlp_oof + opt_weights[1] * xgb_oof + opt_weights[2] * cat_oof
    blend_oof = np.clip(blend_oof, 0, 1)
    
    blend_rmse = np.sqrt(mean_squared_error(y_true, blend_oof))
    blend_mae = mean_absolute_error(y_true, blend_oof)
    blend_r2 = r2_score(y_true, blend_oof)
    print(f"\n{'Ensemble Blend':18s} -> OOF RMSE: {blend_rmse:.5f} | OOF MAE: {blend_mae:.5f} | OOF R2 Accuracy: {blend_r2 * 100:.2f}%")

if __name__ == "__main__":
    train_pipeline()
