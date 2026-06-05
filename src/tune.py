import sys
sys.path.append(r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic")

import pandas as pd
import numpy as np
import optuna
import joblib
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from src.features import FeaturePipeline

# Suppress optuna logging output to avoid spamming
optuna.logging.set_verbosity(optuna.logging.WARNING)

def tune_hyperparameters():
    train_path = r"c:\Users\hp\OneDrive\Desktop\ML\Machine Learning Specialization\Traffic\dataset\train.csv"
    print("Loading data...")
    train = pd.read_csv(train_path)
    
    # Process dataset
    print("Pre-processing dataset...")
    pipeline = FeaturePipeline()
    pipeline.fit(train)
    train_proc = pipeline.transform(train)
    
    # Split into train (Day 48) and val (Day 49)
    train_df = train[train['day'] == 48].copy()
    val_df = train[train['day'] == 49].copy()
    
    train_proc_fold = train_proc[train_proc['day'] == 48].copy()
    val_proc_fold = train_proc[train_proc['day'] == 49].copy()
    
    # Compute target aggregates
    train_feats = pipeline.compute_target_aggregates(train_df, train_proc_fold, m=15)
    val_feats = pipeline.compute_target_aggregates(train_df, val_proc_fold, m=15)
    
    feature_cols = [
        'lat', 'lon', 'minute_of_day', 'hour', 'minute', 'sin_hour', 'cos_hour',
        'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather',
        'geohash', 'geohash_3', 'geohash_4', 'geohash_5',
        'geohash_morning_demand', 'global_morning_demand',
        'geohash_mean_demand', 'geohash_std_demand', 
        'timestamp_mean_demand', 'timestamp_std_demand',
        'ghts_mean_demand'
    ]
    
    X_train, y_train = train_feats[feature_cols], train_feats['demand']
    X_val, y_val = val_feats[feature_cols], val_feats['demand']
    
    # 1. Tune LightGBM
    print("\nTuning LightGBM (30 trials)...")
    def lgb_objective(trial):
        params = {
            'n_estimators': 1200,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 31, 127),
            'max_depth': trial.suggest_int('max_depth', 4, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
        preds = np.clip(model.predict(X_val), 0, 1)
        return np.sqrt(mean_squared_error(y_val, preds))

    lgb_study = optuna.create_study(direction='minimize')
    lgb_study.optimize(lgb_objective, n_trials=30)
    print(f"Best LightGBM RMSE: {lgb_study.best_value:.5f}")
    print("Best LightGBM Params:", lgb_study.best_params)
    
    # 2. Tune XGBoost
    print("\nTuning XGBoost (20 trials)...")
    def xgb_objective(trial):
        params = {
            'n_estimators': 1200,
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'max_depth': trial.suggest_int('max_depth', 4, 8),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'random_state': 42,
            'n_jobs': -1,
            'early_stopping_rounds': 50
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        preds = np.clip(model.predict(X_val), 0, 1)
        return np.sqrt(mean_squared_error(y_val, preds))

    xgb_study = optuna.create_study(direction='minimize')
    xgb_study.optimize(xgb_objective, n_trials=20)
    print(f"Best XGBoost RMSE: {xgb_study.best_value:.5f}")
    print("Best XGBoost Params:", xgb_study.best_params)
    
    # Save best parameters to disk for training app
    best_params = {
        'lgb': lgb_study.best_params,
        'xgb': xgb_study.best_params
    }
    joblib.dump(best_params, "models/best_params.pkl")
    print("\nSaved best parameters to models/best_params.pkl")

if __name__ == "__main__":
    tune_hyperparameters()
