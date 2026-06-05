import numpy as np
import pandas as pd
from src.utils import decode_geohash, add_time_features

class FeaturePipeline:
    def __init__(self):
        # Store fit parameters
        self.impute_values = {}
        self.cat_mappings = {}
        self.global_demand_mean = 0.0
        
        # Day-specific averages (for rolling prev-day)
        self.day_geohash_means = {}
        self.day_timestamp_means = {}
        self.day_ghts_means = {}
        self.day_global_means = {}
        
        # Morning demand averages (for current-day morning baseline)
        self.gh_morning_means = {}
        self.global_morning_means = {}
        
    def fit(self, train_df):
        """
        Learns imputation values, categorical mappings, and historical baselines from train_df.
        """
        train_df = train_df.copy()
        
        # Parse time features temporarily to get hours and minutes
        parts = train_df['timestamp'].str.split(':', expand=True).astype(int)
        train_df['minute_of_day'] = parts[0] * 60 + parts[1]
        train_df['hour'] = parts[0]
        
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
            self.impute_values['Temp_by_Hour'] = df_temp.groupby('hour')['Temperature'].median().to_dict()
            self.impute_values['Temp_Global'] = df_temp['Temperature'].median()
        else:
            self.impute_values['Temp_by_Hour'] = {}
            self.impute_values['Temp_Global'] = 20.0
            
        # 2. Categorical Encodings (Save categories as lists)
        cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
        for col in cat_cols:
            self.cat_mappings[col] = list(train_df[col].fillna('Missing').astype(str).unique())

        # Mappings for geohashes and prefixes
        temp_df = train_df.copy()
        temp_df['geohash_3'] = temp_df['geohash'].str[:3]
        temp_df['geohash_4'] = temp_df['geohash'].str[:4]
        temp_df['geohash_5'] = temp_df['geohash'].str[:5]
        
        for col in ['geohash', 'geohash_3', 'geohash_4', 'geohash_5']:
            self.cat_mappings[col] = list(temp_df[col].fillna('Missing').astype(str).unique())
            
        # 3. Compute and store daily averages (only if demand is present)
        if 'demand' in train_df.columns:
            unique_days = train_df['day'].unique()
            for d in unique_days:
                day_data = train_df[train_df['day'] == d]
                self.day_geohash_means[d] = day_data.groupby('geohash')['demand'].mean().to_dict()
                self.day_timestamp_means[d] = day_data.groupby('timestamp')['demand'].mean().to_dict()
                self.day_ghts_means[d] = day_data.groupby(['geohash', 'timestamp'])['demand'].mean().to_dict()
                self.day_global_means[d] = day_data['demand'].mean()
                
                # Morning averages (minute_of_day <= 120)
                morn_data = day_data[day_data['minute_of_day'] <= 120]
                if not morn_data.empty:
                    self.gh_morning_means[d] = morn_data.groupby('geohash')['demand'].mean().to_dict()
                    self.global_morning_means[d] = morn_data['demand'].mean()
                else:
                    self.gh_morning_means[d] = {}
                    self.global_morning_means[d] = self.global_demand_mean

    def transform(self, df, is_train=False):
        """
        Applies feature engineering to train, validation, or test dataframes.
        Ensures leak-free daily rolling previous day features and morning baselines.
        """
        out_df = df.copy()
        
        # Keep raw geohash for merging
        out_df['geohash_raw'] = out_df['geohash'].astype(str)
        
        # 1. Decode geohashes
        lats = []
        lons = []
        for gh in out_df['geohash']:
            lat, lon = decode_geohash(gh)
            lats.append(lat)
            lons.append(lon)
        out_df['lat'] = lats
        out_df['lon'] = lons
        
        out_df['geohash_3'] = out_df['geohash'].str[:3]
        out_df['geohash_4'] = out_df['geohash'].str[:4]
        out_df['geohash_5'] = out_df['geohash'].str[:5]
        
        # 2. Parse time features
        out_df = add_time_features(out_df)
        
        # 3. Impute nulls
        out_df['RoadType'] = out_df['RoadType'].fillna(self.impute_values['RoadType'])
        out_df['Weather'] = out_df['Weather'].fillna(self.impute_values['Weather'])
        
        temp_by_hour = self.impute_values['Temp_by_Hour']
        global_temp = self.impute_values['Temp_Global']
        missing_temp_mask = out_df['Temperature'].isnull()
        if missing_temp_mask.any():
            imputed_temps = out_df.loc[missing_temp_mask, 'hour'].map(temp_by_hour).fillna(global_temp)
            out_df.loc[missing_temp_mask, 'Temperature'] = imputed_temps
            
        # 4. Compute 'geohash_morning_demand' and 'global_morning_demand'
        if is_train and 'demand' in out_df.columns:
            # --- Global Morning LOO ---
            glob_morn_stats = out_df[out_df['minute_of_day'] <= 120].groupby('day')['demand'].agg(['sum', 'count']).reset_index()
            glob_morn_stats.columns = ['day', 'g_sum', 'g_count']
            
            out_df = pd.merge(out_df, glob_morn_stats, on='day', how='left')
            out_df['g_sum'] = out_df['g_sum'].fillna(0.0)
            out_df['g_count'] = out_df['g_count'].fillna(0)
            
            morn_cond = out_df['minute_of_day'] <= 120
            out_df['global_morning_demand'] = np.where(
                morn_cond,
                (out_df['g_sum'] - out_df['demand']) / (out_df['g_count'] - 1),
                out_df['g_sum'] / out_df['g_count']
            )
            out_df['global_morning_demand'] = out_df['global_morning_demand'].fillna(self.global_demand_mean)
            out_df.drop(columns=['g_sum', 'g_count'], inplace=True)
            
            # --- Geohash Morning LOO ---
            gh_morn_stats = out_df[out_df['minute_of_day'] <= 120].groupby(['geohash_raw', 'day'])['demand'].agg(['sum', 'count']).reset_index()
            gh_morn_stats.columns = ['geohash_raw', 'day', 'gh_sum', 'gh_count']
            
            out_df = pd.merge(out_df, gh_morn_stats, on=['geohash_raw', 'day'], how='left')
            out_df['gh_sum'] = out_df['gh_sum'].fillna(0.0)
            out_df['gh_count'] = out_df['gh_count'].fillna(0)
            
            morn_cond = out_df['minute_of_day'] <= 120
            out_df['geohash_morning_demand'] = np.where(
                morn_cond,
                (out_df['gh_sum'] - out_df['demand']) / (out_df['gh_count'] - 1),
                out_df['gh_sum'] / out_df['gh_count']
            )
            out_df['geohash_morning_demand'] = out_df['geohash_morning_demand'].fillna(out_df['global_morning_demand'])
            out_df.drop(columns=['gh_sum', 'gh_count'], inplace=True)
        else:
            glob_morn_feats = []
            morn_feats = []
            for idx, row in out_df.iterrows():
                gh = row['geohash_raw']
                day = row['day']
                g_mean = self.global_morning_means.get(day, self.global_demand_mean)
                glob_morn_feats.append(g_mean)
                gh_mean = self.gh_morning_means.get(day, {}).get(gh, g_mean)
                morn_feats.append(gh_mean)
                
            out_df['geohash_morning_demand'] = morn_feats
            out_df['global_morning_demand'] = glob_morn_feats
        
        # 5. Compute 'geohash_mean_demand_prev_day', 'timestamp_mean_demand_prev_day', and 'ghts_mean_demand_prev_day'
        prev_gh_means = np.zeros(len(out_df))
        prev_ts_means = np.zeros(len(out_df))
        prev_ghts_means = np.zeros(len(out_df))
        
        unique_days = out_df['day'].unique()
        
        for d in unique_days:
            day_mask = out_df['day'] == d
            day_slice = out_df[day_mask]
            
            if (d - 1) in self.day_geohash_means:
                g_mean = self.day_global_means[d - 1]
                prev_gh = day_slice['geohash_raw'].map(self.day_geohash_means[d - 1]).fillna(g_mean).values
                prev_ts = day_slice['timestamp'].map(self.day_timestamp_means[d - 1]).fillna(g_mean).values
                
                ghts_dict = self.day_ghts_means[d - 1]
                prev_ghts_list = [ghts_dict.get((gh, ts), np.nan) for gh, ts in zip(day_slice['geohash_raw'], day_slice['timestamp'])]
                prev_ghts = pd.Series(prev_ghts_list).fillna(pd.Series(prev_gh)).values
            else:
                if is_train and 'demand' in out_df.columns:
                    gh_stats = day_slice.groupby('geohash_raw')['demand'].agg(['sum', 'count']).reset_index()
                    gh_stats.columns = ['geohash_raw', 'gh_sum_full', 'gh_count_full']
                    temp_slice = pd.merge(day_slice, gh_stats, on='geohash_raw', how='left')
                    
                    g_mean = day_slice['demand'].mean()
                    
                    prev_gh = np.where(
                        temp_slice['gh_count_full'] > 1,
                        (temp_slice['gh_sum_full'] - temp_slice['demand']) / (temp_slice['gh_count_full'] - 1),
                        g_mean
                    )
                    
                    ts_stats = day_slice.groupby('timestamp')['demand'].agg(['sum', 'count']).reset_index()
                    ts_stats.columns = ['timestamp', 'ts_sum_full', 'ts_count_full']
                    temp_slice = pd.merge(temp_slice, ts_stats, on='timestamp', how='left')
                    
                    prev_ts = np.where(
                        temp_slice['ts_count_full'] > 1,
                        (temp_slice['ts_sum_full'] - temp_slice['demand']) / (temp_slice['ts_count_full'] - 1),
                        g_mean
                    )
                    
                    # LOO for joint is always fallback on Day 48
                    prev_ghts = prev_gh
                else:
                    g_mean = self.day_global_means.get(d, self.global_demand_mean)
                    prev_gh = day_slice['geohash_raw'].map(self.day_geohash_means.get(d, {})).fillna(g_mean).values
                    prev_ts = day_slice['timestamp'].map(self.day_timestamp_means.get(d, {})).fillna(g_mean).values
                    
                    ghts_dict = self.day_ghts_means.get(d, {})
                    prev_ghts_list = [ghts_dict.get((gh, ts), np.nan) for gh, ts in zip(day_slice['geohash_raw'], day_slice['timestamp'])]
                    prev_ghts = pd.Series(prev_ghts_list).fillna(pd.Series(prev_gh)).values
                    
            prev_gh_means[day_mask] = prev_gh
            prev_ts_means[day_mask] = prev_ts
            prev_ghts_means[day_mask] = prev_ghts
            
        out_df['geohash_mean_demand_prev_day'] = prev_gh_means
        out_df['timestamp_mean_demand_prev_day'] = prev_ts_means
        out_df['ghts_mean_demand_prev_day'] = prev_ghts_means
        
        # 6. Map categorical columns to category dtype with fixed categories
        cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash', 'geohash_3', 'geohash_4', 'geohash_5']
        for col in cat_cols:
            out_df[col] = pd.Categorical(
                out_df[col].fillna('Missing').astype(str),
                categories=self.cat_mappings[col]
            )
            
        # Clean up temporary columns
        if 'geohash_raw' in out_df.columns:
            out_df.drop(columns=['geohash_raw'], inplace=True)
            
        return out_df
