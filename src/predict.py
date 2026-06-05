import os
import joblib
import numpy as np
import pandas as pd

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
    print(f"Loaded weights -> LightGBM: {opt_weights[0]:.4f} | XGBoost: {opt_weights[1]:.4f} | CatBoost: {opt_weights[2]:.4f}")
    
    # Transform test data (using is_train=False)
    print("Pre-processing test data...")
    test_proc = pipeline.transform(test, is_train=False)
    
    # Columns to use
    feature_cols = [
        'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
        'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather',
        'geohash', 'geohash_3', 'geohash_4', 'geohash_5',
        'geohash_morning_demand', 'global_morning_demand',
        'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day',
        'ghts_mean_demand_prev_day'
    ]
    
    X_test = test_proc[feature_cols]
    
    # Cast category columns to string for CatBoost compatibility
    cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
    X_test_cat = X_test.copy()
    for col in cat_cols:
        if col in X_test_cat.columns:
            X_test_cat[col] = X_test_cat[col].astype(str)
            
    # Accumulate predictions from all saved fold models
    lgb_preds = np.zeros(len(test))
    xgb_preds = np.zeros(len(test))
    cat_preds = np.zeros(len(test))
    
    print("\nGenerating predictions across all 5 folds and 3 model architectures...")
    for fold in range(5):
        # 1. LightGBM
        lgb_model = joblib.load(f"models/lgb_fold_{fold}.pkl")
        lgb_preds += lgb_model.predict(X_test) / 5.0
        
        # 2. XGBoost
        xgb_model = joblib.load(f"models/xgb_fold_{fold}.pkl")
        xgb_preds += xgb_model.predict(X_test) / 5.0
        
        # 3. CatBoost
        cat_model = joblib.load(f"models/cat_fold_{fold}.pkl")
        cat_preds += cat_model.predict(X_test_cat) / 5.0
        
    # Ensemble average using the blend weights
    gbdt_preds = opt_weights[0] * lgb_preds + opt_weights[1] * xgb_preds + opt_weights[2] * cat_preds
    gbdt_preds = np.clip(gbdt_preds, 0, 1)
    
    # 5. Apply corrected lag blending for matched (geohash, timestamp) combinations
    final_preds = gbdt_preds
    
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
