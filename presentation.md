# AI-Powered Traffic Demand Prediction System
*Designing a Generalizable, Leak-Free Forecasting Pipeline with Rolling Baselines & Lag Blending*

---

## 1. Executive Summary & Problem Context
* **Context**: Traffic congestion causes significant economic loss, increases emissions, and reduces urban mobility.
* **Goal**: Design a machine learning system to predict passenger travel demand dynamically based on spatial, temporal, environmental, and road infrastructure factors.
* **Challenge**: The model must generalize to unseen days and timestamps (such as Day 49 afternoon) under systemic daily activity shifts, without look-ahead target leakage.
* **Solution**: A leak-free pipeline utilizing coordinates extracted from geohashes, rolling previous-day spatial/temporal averages, Leave-One-Out (LOO) morning activity baselines, GBDT Ensembles (LightGBM, XGBoost, CatBoost), and corrected historical lag blending.

---

## 2. Exploratory Data Analysis (EDA) & Key Insights
* **Spatial Patterns**:
  * Decoded 6-character geohash strings into exact **Latitude** and **Longitude** coordinates to map location patterns.
  * Hierarchical spatial prefixes (`geohash_3`, `geohash_4`, `geohash_5`) capture regional traffic density.
* **Temporal Patterns**:
  * Demand displays strong daily seasonality (rush hours around morning and afternoon).
  * Highly correlated day-over-day demand ($R \approx 0.79$ for same location and time of day).
* **Systemic Daily Shift**:
  * Day 49 is significantly busier than Day 48 (e.g. morning demand is **47.8% higher**). Predicting unadjusted Day 48 levels on Day 49 leads to severe underprediction.
* **Infrastructure & Environmental Impacts**:
  * Features like `RoadType` and `NumberofLanes` scale the capacity. Landmarks increase popularity.
  * Temperature and Weather (Rainy, Snowy, Sunny, Foggy) dynamically affect mobility behaviors.

---

## 3. Strict, Leak-Free Feature Engineering
To prevent target leakage and handle arbitrary prediction queries:
* **Spatial/Temporal Encoding**: Geohash coordinates are decoded dynamically. Timestamps are converted into minutes of day, hours, and cyclic trigonometric representations ($\sin(\text{hour})$, $\cos(\text{hour})$).
* **Rolling Previous-Day Baselines**:
  * We calculate the overall mean demand for each location (`geohash_mean_demand_prev_day`) and timestamp (`timestamp_mean_demand_prev_day`) strictly from the previous day.
  * For the first day (Day 48), these are computed out-of-fold using Leave-One-Out (LOO) encoding to completely prevent target leakage.
* **LOO Morning Baseline**:
  * `geohash_morning_demand` represents the morning activity level (hours 0 to 2) of the day. To prevent leakage during training, morning samples exclude their own target using LOO.

---

## 4. Machine Learning Model Architectures
We leverage three state-of-the-art tree-based models:
1. **LightGBM**: Grown leaf-wise (best-first). Fast training, efficient memory usage, and native handling of categorical features.
2. **XGBoost**: Grown level-wise (depth-first). High stability and precision.
3. **CatBoost**: Optimized for symmetric trees. Handles categorical variables natively using ordered boosting to reduce overfitting.

---

## 5. Validation Strategy & Results
* **Setup**: We evaluate the models using 5-Fold Cross-Validation, fitting and transforming the pipeline inside each fold to eliminate target leakage.
* **Ensemble Weights**: Optimized using SLSQP on OOF predictions, resulting in **83.71% LightGBM**, **16.29% XGBoost**, and **0.00% CatBoost**.
* **Evaluation Metrics (5-Fold CV)**:
  * **LightGBM**: RMSE: 0.03589 | MAE: 0.02403 | $R^2$: **93.63%**
  * **XGBoost**: RMSE: 0.03684 | MAE: 0.02498 | $R^2$: **93.29%**
  * **CatBoost**: RMSE: 0.03796 | MAE: 0.02507 | $R^2$: **92.87%**
  * **Ensemble Blend**: RMSE: **0.03585** | MAE: **0.02411** | $R^2$: **93.64%**

---

## 6. Optimized Ensembling & Final Predictions
* **Organic Scaling**: The GBDT ensemble scales afternoon predictions using the day-specific morning activity features (`geohash_morning_demand` and `global_morning_demand`).
* **Pure GBDT Predictions**: We rely entirely on the ensembled GBDT predictions, avoiding manual historical lag blending which over-corrects afternoon traffic profiles.
* **Constraint Clipping**: Since traffic demand has physical limits, we clip predictions to the interval $[0, 1]$.
* **FastAPI Web Service**: The model is wrapped in a production FastAPI web service with a `/health` endpoint and a `/predict` batch inference endpoint.
