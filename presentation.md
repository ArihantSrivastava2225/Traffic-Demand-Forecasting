# AI-Powered Traffic Demand Prediction System
*Designing a Generalizable, Leak-Free Forecasting Pipeline for Urban Transportation Insights*

---

## 1. Executive Summary & Problem Context
* **Context**: Traffic congestion causes significant economic loss, increases emissions, and reduces urban mobility.
* **Goal**: Design a machine learning system to predict passenger travel demand dynamically based on spatial, temporal, environmental, and road infrastructure factors.
* **Challenge**: The model must generalize to unseen days, timestamps, and locations without using future target variables (no look-ahead leakage).
* **Solution**: A robust, leak-free pipeline utilizing coordinates extracted from geohashes, cyclic temporal encoding, out-of-fold target aggregates, and a GBDT Ensemble (LightGBM, XGBoost, CatBoost).

---

## 2. Exploratory Data Analysis (EDA) & Key Insights
* **Spatial Patterns**:
  * Decoded 6-character geohash strings into exact **Latitude** and **Longitude** coordinates to map location patterns.
  * Hierarchical spatial prefixes (`geohash_3`, `geohash_4`, `geohash_5`) capture regional traffic density.
* **Temporal Patterns**:
  * Demand displays strong daily seasonality (rush hours around morning and afternoon).
  * Highly correlated day-over-day demand ($R \approx 0.79$ for same location and time of day).
* **Infrastructure & Environmental Impacts**:
  * Features like `RoadType` (Highway, Street, Residential) and `NumberofLanes` directly scale the demand capacity.
  * Landmarks increase destination popularity, boosting demand.
  * Temperature and Weather (Rainy, Snowy, Sunny, Foggy) dynamically affect mobility behaviors.

---

## 3. Strict, Leak-Free Feature Engineering
To prevent target leakage and handle arbitrary prediction queries:
* **Spatial Encoding**: Geohash coordinates are decoded dynamically.
* **Temporal Encoding**: Timestamps are converted into minutes of day, hours, and cyclic trigonometric representations ($\sin(\text{hour})$, $\cos(\text{hour})$) to capture the circular nature of time.
* **Historical Aggregations**:
  * We calculate average demand per `geohash`, `timestamp`, and `(geohash, timestamp)` combination.
  * These are computed **strictly from the training fold** during cross-validation, and from the **entire train set** for final inference.
* **Robust Imputation**: 
  * Missing temperature values are imputed dynamically using the median temperature of that specific hour in the training set.
  * Missing categoricals (RoadType, Weather) are imputed using training modes.

---

## 4. Machine Learning Model Architectures
We leverage three state-of-the-art tree-based models:
1. **LightGBM**: Grown leaf-wise (best-first). Fast training, efficient memory usage, and native handling of categorical features.
2. **XGBoost**: Grown level-wise (depth-first). High stability and precision.
3. **CatBoost**: Optimized for symmetric trees. Handles high-cardinality categorical variables natively using ordered boosting to reduce overfitting.

---

## 5. Validation Strategy: 5-Fold Cross-Validation
* **Setup**: We evaluate the models using 5-Fold Cross-Validation.
* **Leakage Prevention**: For each fold, target-based aggregations (means and standard deviations of demand) are calculated only on the 4 training folds, and then mapped to the validation fold.
* **Evaluation Metrics**:
  * **RMSE** (Root Mean Squared Error): Penalizes larger errors, which is critical for capacity planning.
  * **MAE** (Mean Absolute Error): Represents the average absolute prediction error.
  * **R² Score**: Shows the proportion of variance explained by the model.

---

## 6. Ensemble and Final Predictions
* **Blending**: We combine predictions from the three architectures across all 5 folds using a simple average:
  $$\text{Final Prediction} = \frac{\text{LightGBM} + \text{XGBoost} + \text{CatBoost}}{3}$$
* **Constraint Clipping**: Since traffic demand has physical limits, we clip predictions to the interval $[0, 1]$ (matching the training demand bounds).
* **Format**: Generates a clean CSV output containing the exact index and prediction columns requested.
