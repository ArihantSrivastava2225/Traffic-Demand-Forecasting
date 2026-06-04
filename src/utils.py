import numpy as np
import pandas as pd

def decode_geohash(geohash):
    """
    Decodes a 6-character geohash string to (latitude, longitude) coordinates.
    """
    BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
    base32_map = {c: i for i, c in enumerate(BASE32)}
    
    lat_interval = (-90.0, 90.0)
    lon_interval = (-180.0, 180.0)
    is_even = True
    
    for c in geohash:
        if c not in base32_map:
            return np.nan, np.nan
        val = base32_map[c]
        for mask in [16, 8, 4, 2, 1]:
            if is_even:
                mid = (lon_interval[0] + lon_interval[1]) / 2.0
                if val & mask:
                    lon_interval = (mid, lon_interval[1])
                else:
                    lon_interval = (lon_interval[0], mid)
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2.0
                if val & mask:
                    lat_interval = (mid, lat_interval[1])
                else:
                    lat_interval = (lat_interval[0], mid)
            is_even = not is_even
            
    lat = (lat_interval[0] + lat_interval[1]) / 2.0
    lon = (lon_interval[0] + lon_interval[1]) / 2.0
    return lat, lon

def add_time_features(df):
    """
    Extracts numerical and cyclic time features from the 'timestamp' column.
    """
    # Parse timestamp string to minutes of the day
    parts = df['timestamp'].str.split(':', expand=True).astype(int)
    df['minute_of_day'] = parts[0] * 60 + parts[1]
    df['hour'] = parts[0]
    df['minute'] = parts[1]
    
    # Cyclic encoding
    df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    
    return df
