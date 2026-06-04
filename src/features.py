import numpy as np
import pandas as pd
from src.utils import decode_geohash, add_time_features

class FeaturePipeline:
    def __init__(self):
        # Store fit parameters
        self.impute_values = {}
        self.cat_mappings = {}
        self.global_demand_mean = 0.0
        
        # Morning demand cache (day-specific)
        self.gh_morning_df = None
        self.global_morning_df = None
        
    def fit(self, train_df):
        """
        Learns imputation values and categorical mappings strictly from the training set.
        """
        # Save global mean of demand
        if 'demand' in train_df.columns:
            self.global_demand_mean = train_df['demand'].mean()
        else:
            self.global_demand_mean = 0.0939  # Baseline fallback
            
        # 1. Imputation values
        self.impute_values['RoadType'] = train_df['RoadType'].mode()[0] if not train_df['RoadType'].dropna().empty else 'Residential'
        self.impute_values['Weather'] = train_df['Weather'].mode()[0] if not train_df['Weather'].dropna().empty else 'Sunny'
        
        # Temperature imputation by hour
        df_temp = train_df.dropna(subset=['Temperature'])
        if not df_temp.empty:
            parts = df_temp['timestamp'].str.split(':', expand=True).astype(int)
            hours = parts[0]
            self.impute_values['Temp_by_Hour'] = df_temp.groupby(hours)['Temperature'].median().to_dict()
            self.impute_values['Temp_Global'] = df_temp['Temperature'].median()
        else:
            self.impute_values['Temp_by_Hour'] = {}
            self.impute_values['Temp_Global'] = 20.0
            
        # 2. Categorical Encodings (Label Encoding mapping)
        cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
        for col in cat_cols:
            unique_vals = train_df[col].dropna().unique()
            mapping = {val: idx for idx, val in enumerate(unique_vals)}
            self.cat_mappings[col] = mapping

        # Mappings for geohashes and prefixes (fixed, built on train)
        temp_df = train_df.copy()
        temp_df['geohash_3'] = temp_df['geohash'].str[:3]
        temp_df['geohash_4'] = temp_df['geohash'].str[:4]
        temp_df['geohash_5'] = temp_df['geohash'].str[:5]
        
        for col in ['geohash', 'geohash_3', 'geohash_4', 'geohash_5']:
            unique_vals = temp_df[col].dropna().unique()
            self.cat_mappings[col] = {val: idx for idx, val in enumerate(unique_vals)}
            
        # 3. Fit Day-Specific Morning Demand Features (timestamps 0:0 to 2:0, minutes <= 120)
        # Parse time temporarily to extract early morning records
        parts = train_df['timestamp'].str.split(':', expand=True).astype(int)
        minutes = parts[0] * 60 + parts[1]
        morning_df = train_df[minutes <= 120].copy()
        
        # Location-specific morning mean per day
        gh_morn = morning_df.groupby(['geohash', 'day'])['demand'].mean().reset_index()
        gh_morn.columns = ['geohash_raw', 'day', 'geohash_morning_demand']
        self.gh_morning_df = gh_morn
        
        # Global morning mean per day
        glob_morn = morning_df.groupby('day')['demand'].mean().reset_index()
        glob_morn.columns = ['day', 'global_morning_demand']
        self.global_morning_df = glob_morn

    def transform(self, df):
        """
        Applies feature engineering to any dataframe (train, val, or test).
        This includes coordinate decoding, time parsing, categorical encoding, and null imputation.
        """
        out_df = df.copy()
        
        # Keep raw geohash for merging target statistics and morning features
        out_df['geohash_raw'] = out_df['geohash'].astype(str)
        
        # 1. Decode geohashes to Lat/Lon
        lats = []
        lons = []
        for gh in out_df['geohash']:
            lat, lon = decode_geohash(gh)
            lats.append(lat)
            lons.append(lon)
        out_df['lat'] = lats
        out_df['lon'] = lons
        
        # Hierarchical spatial prefixes
        out_df['geohash_3'] = out_df['geohash'].str[:3]
        out_df['geohash_4'] = out_df['geohash'].str[:4]
        out_df['geohash_5'] = out_df['geohash'].str[:5]
        
        # 2. Parse time features
        out_df = add_time_features(out_df)
        
        # 3. Impute null values
        out_df['RoadType'] = out_df['RoadType'].fillna(self.impute_values['RoadType'])
        out_df['Weather'] = out_df['Weather'].fillna(self.impute_values['Weather'])
        
        # Impute temperature based on hour of day
        temp_by_hour = self.impute_values['Temp_by_Hour']
        global_temp = self.impute_values['Temp_Global']
        
        missing_temp_mask = out_df['Temperature'].isnull()
        if missing_temp_mask.any():
            imputed_temps = out_df.loc[missing_temp_mask, 'hour'].map(temp_by_hour).fillna(global_temp)
            out_df.loc[missing_temp_mask, 'Temperature'] = imputed_temps
            
        # 4. Map Day-Specific Morning Demand Features (leak-free daily volume adjustment)
        out_df = pd.merge(out_df, self.gh_morning_df, on=['geohash_raw', 'day'], how='left')
        out_df = pd.merge(out_df, self.global_morning_df, on='day', how='left')
        
        # Fill missing morning values with the global morning mean for that day
        out_df['geohash_morning_demand'] = out_df['geohash_morning_demand'].fillna(out_df['global_morning_demand'])
        
        # Fill completely missing days (e.g. if unseen day in future) with overall training global morning mean
        overall_morning_mean = self.global_morning_df['global_morning_demand'].mean() if self.global_morning_df is not None else 0.0939
        out_df['global_morning_demand'] = out_df['global_morning_demand'].fillna(overall_morning_mean)
        out_df['geohash_morning_demand'] = out_df['geohash_morning_demand'].fillna(overall_morning_mean)
            
        # 5. Map categorical columns to integers using fitted mappings
        for col in ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']:
            mapping = self.cat_mappings[col]
            out_df[col] = out_df[col].map(mapping).fillna(-1).astype(int)
            
        return out_df

    def compute_target_aggregates(self, train_fit, target_df, m=15):
        """
        Computes Bayesian smoothed historical target encodings from train_fit
        and maps them to target_df.
        Smoothing helps prevent GBDTs from memorizing single-sample outliers.
        """
        assert 'demand' in train_fit.columns, "Train df used for fitting must contain the target 'demand' column"
        out_df = target_df.copy()
        
        # Ensure train_fit has geohash as string
        train_fit = train_fit.copy()
        train_fit['geohash_raw'] = train_fit['geohash'].astype(str)
        
        # 1. Geohash aggregates (smoothed)
        gh_stats = train_fit.groupby('geohash_raw')['demand'].agg(['count', 'mean']).reset_index()
        gh_stats['geohash_mean_demand'] = (gh_stats['count'] * gh_stats['mean'] + m * self.global_demand_mean) / (gh_stats['count'] + m)
        gh_stats['geohash_std_demand'] = train_fit.groupby('geohash_raw')['demand'].std().fillna(0.0).values
        gh_stats = gh_stats[['geohash_raw', 'geohash_mean_demand', 'geohash_std_demand']]
        
        # 2. Timestamp aggregates (smoothed)
        ts_stats = train_fit.groupby('timestamp')['demand'].agg(['count', 'mean']).reset_index()
        ts_stats['timestamp_mean_demand'] = (ts_stats['count'] * ts_stats['mean'] + m * self.global_demand_mean) / (ts_stats['count'] + m)
        ts_stats['timestamp_std_demand'] = train_fit.groupby('timestamp')['demand'].std().fillna(0.0).values
        ts_stats = ts_stats[['timestamp', 'timestamp_mean_demand', 'timestamp_std_demand']]
        
        # 3. Geohash + Timestamp joint aggregates (smoothed)
        ghts_stats = train_fit.groupby(['geohash_raw', 'timestamp'])['demand'].agg(['count', 'mean']).reset_index()
        # Smooth towards the geohash's own mean demand (hierarchical smoothing)
        # First merge geohash mean to ghts_stats
        ghts_stats = pd.merge(ghts_stats, gh_stats[['geohash_raw', 'geohash_mean_demand']], on='geohash_raw', how='left')
        ghts_stats['ghts_mean_demand'] = (ghts_stats['count'] * ghts_stats['mean'] + m * ghts_stats['geohash_mean_demand']) / (ghts_stats['count'] + m)
        ghts_stats = ghts_stats[['geohash_raw', 'timestamp', 'ghts_mean_demand']]
        
        # Merge stats onto target dataframe using string keys
        out_df = pd.merge(out_df, gh_stats, on='geohash_raw', how='left')
        out_df = pd.merge(out_df, ts_stats, on='timestamp', how='left')
        out_df = pd.merge(out_df, ghts_stats, on=['geohash_raw', 'timestamp'], how='left')
        
        # Impute missing values for combinations not seen in train_fit
        out_df['geohash_mean_demand'] = out_df['geohash_mean_demand'].fillna(self.global_demand_mean)
        out_df['geohash_std_demand'] = out_df['geohash_std_demand'].fillna(0.0)
        out_df['timestamp_mean_demand'] = out_df['timestamp_mean_demand'].fillna(self.global_demand_mean)
        out_df['timestamp_std_demand'] = out_df['timestamp_std_demand'].fillna(0.0)
        
        # Fallbacks for joint (geohash, timestamp) mean
        out_df['ghts_mean_demand'] = out_df['ghts_mean_demand'].fillna(
            out_df['geohash_mean_demand']
        ).fillna(
            out_df['timestamp_mean_demand']
        ).fillna(self.global_demand_mean)
        
        return out_df
