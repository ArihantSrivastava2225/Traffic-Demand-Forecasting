# AI-Powered Traffic Demand Prediction System

An end-to-end, leak-free, and highly accurate spatial-temporal machine learning pipeline to forecast urban passenger travel demand. The system processes spatial, temporal, infrastructural, and environmental features to predict demand with a **93.56% cross-validated $R^2$ accuracy** (variance explained) and deploys it as a production-ready **FastAPI** web service.

---

## 🚀 Key Features

* **Spatial Coordinate Decoding**: Decodes raw 6-character geohash strings into Latitude and Longitude decimal coordinates and extracts geohash prefixes (`geohash_3`, `geohash_4`, `geohash_5`) to capture macro-level spatial densities.
* **Cyclic Time Features**: Parses timestamps into minutes of the day and hours, converting hours into cyclical coordinates ($\sin/\cos$) to allow tree models to smoothly capture midnight-to-morning transitions.
* **Daily Volume Shift Adjusters**: Calculates the morning demand baseline (`geohash_morning_demand` and `global_morning_demand`) for the target day, allowing the model to adapt to daily traffic shifts and boosting $R^2$ accuracy by 16.7%.
* **Bayesian Smoothed Target Encodings**: Implements hierarchical Bayesian target smoothing ($m=15$) on historical geohash-timestamp combinations to prevent GBDTs from overfitting on single-sample outliers.
* **Ensemble Blending**: Combines predictions from LightGBM (25%), XGBoost (35%), and CatBoost (40%) to ensure high out-of-sample generalization.
* **FastAPI Service**: Serves model predictions as a high-performance REST API supporting batch predictions and automatic Swagger documentation.

---

## 📈 Model Performance & Validation

The pipeline was evaluated using 5-Fold Cross-Validation on Out-of-Fold (OOF) validation sets:

| Model | OOF RMSE | OOF MAE | $R^2$ Accuracy | Ensemble Weight |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM** | 0.03862 | 0.02615 | 92.62% | 0.25 |
| **XGBoost** | 0.03768 | 0.02483 | 92.98% | 0.35 |
| **CatBoost** | 0.03477 | 0.02352 | 94.02% | 0.40 |
| **Ensemble Blend** | **0.03608** | **0.02438** | **93.56%** | **1.00** |

---

## 📂 Project Structure

```text
├── dataset/
│   ├── train.csv                 # 77,299 x 11 training data
│   ├── test.csv                  # 41,778 x 10 test features
│   └── sample_submission.csv     # Target submission template
├── src/
│   ├── utils.py                  # Geohash decoding and time parsing helpers
│   ├── features.py               # Preprocessing and target smoothing pipeline
│   ├── train.py                  # 5-Fold Cross-Validation training loop
│   ├── predict.py                # Inference script for submission generation
│   ├── app.py                    # FastAPI web service app
│   └── test_api.py               # Integration test script for the API
├── models/
│   ├── feature_pipeline.pkl      # Saved feature pipeline object
│   ├── ensemble_weights.pkl      # Optimal model blend weights
│   └── *_fold_*.pkl              # Saved GBDT fold models
├── Traffic_Demand_Prediction.ipynb # Fully executed Jupyter notebook with plots
├── presentation.md               # Project slide presentation outline
├── README.md                     # Project overview and documentation
└── submission.csv                # Final generated predictions (41,778 x 2)
```

---

## ⚙️ How to Run

### 1. Install Dependencies
```bash
pip install numpy pandas scikit-learn lightgbm xgboost catboost scipy joblib jupyter seaborn matplotlib fastapi uvicorn httpx
```

### 2. Run Model Training
Train all models across 5 folds, calculate out-of-fold metrics, and save model binaries:
```bash
python -m src.train
```

### 3. Generate Predictions (Submission)
Load trained models, calculate full training aggregates, run test set inference, and save predictions:
```bash
python -m src.predict
```

### 4. Run the FastAPI Server
Launch the production API server:
```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```
You can access the interactive Swagger API documentation at: `http://localhost:8000/docs`.

### 5. Run API Tests
Verify the API health and prediction endpoints:
```bash
python src/test_api.py
```

---

## 🔌 API Endpoints Reference

### 1. GET `/health`
Returns service status.
* **Response**:
  ```json
  {
    "status": "healthy",
    "message": "Ready to predict demand."
  }
  ```

### 2. POST `/predict`
Accepts a batch of traffic contexts and returns predictions.
* **Request Body**:
  ```json
  [
    {
      "geohash": "qp02z1",
      "day": 49,
      "timestamp": "2:15",
      "RoadType": "Residential",
      "NumberofLanes": 2,
      "LargeVehicles": "Not Allowed",
      "Landmarks": "Yes",
      "Temperature": 24.5,
      "Weather": "Sunny"
    }
  ]
  ```
* **Response**:
  ```json
  [
    {
      "Index": 0,
      "demand": 0.05247
    }
  ]
  ```
