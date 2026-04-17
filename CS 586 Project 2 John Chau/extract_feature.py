import pandas as pd
import glob
import numpy as np
from sklearn.preprocessing import StandardScaler

SEQUENCE_LENGTH = 100

def load_data(file_pattern):
    """
    Load and process CSV files matching the given file pattern, one at a time.
    """
    all_files = sorted(glob.glob(file_pattern))
    processed_data = []
    for filename in all_files:
        print("Processing file: ", filename)
        df = pd.read_csv(filename, index_col=None, header=0)
        X_processed, y_processed = preprocess_data(df)
        if X_processed.size > 0:
            processed_data.append((X_processed, y_processed))

    X_combined = np.concatenate([d[0] for d in processed_data], axis=0) if processed_data else np.array([])
    y_combined = np.concatenate([d[1] for d in processed_data], axis=0) if processed_data else np.array([])
    return X_combined, y_combined


def compute_features(plate_frame):
    """
    Compute rich features for a single plate's trajectory.
    Returns array of shape (N, num_features).
    """
    pf = plate_frame.copy()
    pf['time'] = pd.to_datetime(pf['time'])
    pf = pf.sort_values('time').reset_index(drop=True)

    lon = pf['longitude'].values.astype(np.float64)
    lat = pf['latitude'].values.astype(np.float64)
    status = pf['status'].values.astype(np.float64)

    # Time features
    hour = pf['time'].dt.hour.values.astype(np.float64)
    minute = pf['time'].dt.minute.values.astype(np.float64)
    second = pf['time'].dt.second.values.astype(np.float64)
    time_of_day = hour + minute / 60.0 + second / 3600.0  # 0-24

    # Cyclic time encoding
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)
    minute_sin = np.sin(2 * np.pi * minute / 60.0)
    minute_cos = np.cos(2 * np.pi * minute / 60.0)

    # Movement features: speed-like deltas
    dlon = np.diff(lon, prepend=lon[0])
    dlat = np.diff(lat, prepend=lat[0])
    dist = np.sqrt(dlon**2 + dlat**2)  # approximate distance per step

    # Time delta in seconds
    timestamps = pf['time'].values.astype(np.int64) / 1e9  # seconds
    dt = np.diff(timestamps, prepend=timestamps[0])
    dt = np.clip(dt, 0.1, 3600)

    speed = dist / dt  # approximate speed
    bearing = np.arctan2(dlat, dlon)  # direction of travel

    # Acceleration
    dspeed = np.diff(speed, prepend=speed[0])

    # Rolling features (window=5): local stats
    def rolling_mean(arr, w=5):
        out = np.convolve(arr, np.ones(w)/w, mode='same')
        return out

    roll_speed = rolling_mean(speed, 5)
    roll_dist = rolling_mean(dist, 5)

    # Status change
    status_change = np.diff(status, prepend=status[0]).astype(np.float64)

    features = np.stack([
        lon, lat,                       # raw GPS
        status,                         # occupancy
        time_of_day,                    # time as float
        hour_sin, hour_cos,             # cyclic hour
        minute_sin, minute_cos,         # cyclic minute
        dlon, dlat,                     # displacement
        dist,                           # step distance
        speed,                          # speed
        dspeed,                         # acceleration
        bearing,                        # heading
        roll_speed,                     # rolling speed
        roll_dist,                      # rolling distance
        status_change,                  # status change event
    ], axis=1)

    return features  # shape (N, 18)


def preprocess_data(frame):
    """
    Perform data preprocessing: feature extraction, scaling, and reshaping into trajectories.
    """
    frame = frame.copy()
    frame['plate'] = frame['plate'].astype('int64')

    scaler = StandardScaler()

    X_reshaped = []
    y_reshaped = []

    for plate in sorted(frame['plate'].unique()):
        plate_frame = frame[frame['plate'] == plate]

        if len(plate_frame) < SEQUENCE_LENGTH:
            continue

        features = compute_features(plate_frame)

        # Fit scaler per-plate per-file (consistent with test)
        X_scaled = scaler.fit_transform(features)

        num_chunks = len(X_scaled) // SEQUENCE_LENGTH
        for i in range(num_chunks):
            chunk = X_scaled[i * SEQUENCE_LENGTH:(i + 1) * SEQUENCE_LENGTH]
            X_reshaped.append(chunk)
            y_reshaped.append(plate)

        # Pad last chunk
        remainder = len(X_scaled) % SEQUENCE_LENGTH
        if remainder != 0:
            last_chunk = X_scaled[num_chunks * SEQUENCE_LENGTH:]
            pad_len = SEQUENCE_LENGTH - len(last_chunk)
            last_chunk_padded = np.pad(last_chunk, ((0, pad_len), (0, 0)), mode='edge')
            X_reshaped.append(last_chunk_padded)
            y_reshaped.append(plate)

    X_reshaped = np.array(X_reshaped, dtype=np.float32)
    y_reshaped = np.array(y_reshaped, dtype=np.int64)

    return X_reshaped, y_reshaped
