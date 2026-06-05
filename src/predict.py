import os
import joblib
import numpy as np
import pandas as pd
import torch
from src.models import TabularDataset, TabularMLP

def generate_predictions():
    test_path = r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic\dataset\test.csv"
    train_path = r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic\dataset\train.csv"
    
    print(f"Loading test data from {test_path}...")
    test = pd.read_csv(test_path)
    print(f"Loading train data from {train_path} to build historical lag lookups...")
    train = pd.read_csv(train_path)
    
    # Load pipeline
    print("Loading feature pipeline...")
    pipeline = joblib.load("models/feature_pipeline.pkl")
    
    # Load ensemble weights
    print("Loading ensemble weights...")
    opt_weights = joblib.load("models/ensemble_weights.pkl")
    print(f"Loaded weights -> PyTorch MLP: {opt_weights[0]:.4f} | XGBoost: {opt_weights[1]:.4f} | CatBoost: {opt_weights[2]:.4f}")
    
    # Pre-process test data
    print("Pre-processing test data...")
    test_proc = pipeline.transform(test, is_train=False)
    
    cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
    num_cols = [
        'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
        'NumberofLanes', 'Temperature',
        'geohash_morning_demand', 'global_morning_demand',
        'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day',
        'ghts_mean_demand_prev_day'
    ]
    feature_cols = num_cols + cat_cols
    
    X_test = test_proc[feature_cols]
    
    # 1. Preprocess inputs for PyTorch MLP
    print("Preparing test inputs for PyTorch...")
    scaler_metadata = joblib.load("models/scaler_metadata.pkl")
    means_dict = scaler_metadata['means']
    stds_dict = scaler_metadata['stds']
    
    # Scale numeric columns
    X_test_num = np.zeros((len(test), len(num_cols)), dtype=np.float32)
    for i, col in enumerate(num_cols):
        m = means_dict[col]
        s = stds_dict[col]
        X_test_num[:, i] = (X_test[col].values - m) / s
        
    # Map categoricals to codes (+1)
    mlp_cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
    X_test_cat_list = []
    for col in mlp_cat_cols:
        codes = X_test[col].cat.codes.values + 1
        X_test_cat_list.append(codes)
    X_test_cat = np.stack(X_test_cat_list, axis=1).astype(np.int64)
    
    # 2. Preprocess inputs for CatBoost
    X_test_cb = X_test.copy()
    for col in cat_cols:
        X_test_cb[col] = X_test_cb[col].astype(str)
        
    # Accumulate predictions from all saved fold models
    mlp_preds = np.zeros(len(test))
    xgb_preds = np.zeros(len(test))
    cat_preds = np.zeros(len(test))
    
    # Embedding sizes config
    embedding_sizes = []
    for col in mlp_cat_cols:
        num_classes = len(pipeline.cat_mappings[col]) + 2
        emb_dim = min(32, (num_classes + 1) // 2)
        embedding_sizes.append((num_classes, emb_dim))
        
    print("\nGenerating predictions across all 5 folds and 3 model architectures...")
    for fold in range(5):
        # 1. PyTorch MLP
        mlp_model = TabularMLP(embedding_sizes, len(num_cols), dropout=0.3)
        mlp_model.load_state_dict(torch.load(f"models/pytorch_fold_{fold}.pt"))
        mlp_model.eval()
        with torch.no_grad():
            t_num = torch.tensor(X_test_num)
            t_cat = torch.tensor(X_test_cat)
            mlp_preds += mlp_model(t_num, t_cat).numpy() / 5.0
            
        # 2. XGBoost
        xgb_model = joblib.load(f"models/xgb_fold_{fold}.pkl")
        xgb_preds += xgb_model.predict(X_test) / 5.0
        
        # 3. CatBoost
        cat_model = joblib.load(f"models/cat_fold_{fold}.pkl")
        cat_preds += cat_model.predict(X_test_cb) / 5.0
        
    # Ensemble average using the blend weights
    final_preds = opt_weights[0] * mlp_preds + opt_weights[1] * xgb_preds + opt_weights[2] * cat_preds
    final_preds = np.clip(final_preds, 0, 1)
    
    # Create submission file
    submission = pd.DataFrame({
        'Index': test['Index'],
        'demand': final_preds
    })
    
    # Verify shape
    print("\n--- Verification ---")
    print("Submission shape:", submission.shape)
    print("Null count in predictions:", submission['demand'].isnull().sum())
    print("First 5 rows of submission:")
    print(submission.head())
    
    # Save submission file
    sub_output_path = r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic\submission.csv"
    submission.to_csv(sub_output_path, index=False)
    print(f"\nSaved submission to {sub_output_path}")

if __name__ == "__main__":
    generate_predictions()
