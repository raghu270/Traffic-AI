"""
NGSIM Dataset Loader & Processor
===================================
Loads and processes the NGSIM US-101 Vehicle Trajectory Dataset
from Kaggle for training and evaluation of the TrafficAI framework.

Dataset: nigelwilliams/ngsim-vehicle-trajectory-data-us-101
Source: Federal Highway Administration (FHWA)
Location: US Highway 101 (Hollywood Freeway), Los Angeles, CA
Collection: June 15, 2005, 7:50am - 8:05am

NGSIM Columns (18 fields, space-delimited):
  1. Vehicle_ID   - Unique vehicle identifier
  2. Frame_ID     - Frame number (10 Hz = 0.1s per frame)
  3. Total_Frames - Total frames this vehicle appears
  4. Global_Time  - Timestamp in milliseconds
  5. Local_X      - Lateral position (feet) from left edge
  6. Local_Y      - Longitudinal position (feet) from entry
  7. Global_X     - Global X coordinate (feet)
  8. Global_Y     - Global Y coordinate (feet)
  9. v_Length      - Vehicle length (feet)
  10. v_Width     - Vehicle width (feet)
  11. v_Class     - Vehicle type (1=motorcycle, 2=auto, 3=truck)
  12. v_Vel       - Velocity (ft/s)
  13. v_Acc       - Acceleration (ft/s^2)
  14. Lane_ID     - Lane number (1-5, 6=on-ramp, 7=off-ramp, 8=aux)
  15. Preceding   - Vehicle ID of preceding vehicle (0 if none)
  16. Following   - Vehicle ID of following vehicle (0 if none)
  17. Space_Hdwy  - Space headway to preceding vehicle (feet)
  18. Time_Hdwy   - Time headway to preceding vehicle (seconds)
"""

import numpy as np
import pandas as pd
import os
from typing import Dict, List, Tuple, Optional
from pathlib import Path


# Constants for unit conversion
FEET_TO_METERS = 0.3048
FPS_TO_MPS = 0.3048        # ft/s to m/s
FPSQ_TO_MPSQ = 0.3048     # ft/s^2 to m/s^2
NGSIM_FPS = 10             # 10 frames per second
NGSIM_DT = 0.1             # 0.1 seconds per frame


NGSIM_COLUMNS = [
    'Vehicle_ID', 'Frame_ID', 'Total_Frames', 'Global_Time',
    'Local_X', 'Local_Y', 'Global_X', 'Global_Y',
    'v_Length', 'v_Width', 'v_Class', 'v_Vel', 'v_Acc',
    'Lane_ID', 'Preceding', 'Following', 'Space_Hdwy', 'Time_Hdwy'
]

VEHICLE_CLASSES = {1: 'motorcycle', 2: 'car', 3: 'truck'}


class NGSIMDataLoader:
    """
    Loads and processes NGSIM trajectory data for the TrafficAI pipeline.
    
    Converts raw NGSIM data into the format expected by:
    - Feature Engineering module
    - Graph Transformer (interaction modeling)
    - Temporal Model (sequence processing)
    - Diffusion Predictor (trajectory forecasting)
    - Risk Estimator
    - Anomaly Detector
    """
    
    def __init__(self, data_path: str = None, 
                 history_len: int = 30,    # 3 seconds of history
                 future_len: int = 50,     # 5 seconds of future
                 min_track_length: int = 100,  # minimum 10 seconds
                 convert_to_meters: bool = True):
        """
        Args:
            data_path: Path to NGSIM .txt file
            history_len: Number of past frames to use (at 10Hz)
            future_len: Number of future frames to predict
            min_track_length: Minimum frames for a valid trajectory
            convert_to_meters: Convert from feet to meters
        """
        self.history_len = history_len
        self.future_len = future_len
        self.min_track_length = min_track_length
        self.convert_to_meters = convert_to_meters
        
        if data_path is None:
            # Default Kaggle cache path
            data_path = os.path.join(
                os.path.expanduser('~'), '.cache', 'kagglehub', 'datasets',
                'nigelwilliams', 'ngsim-vehicle-trajectory-data-us-101',
                'versions', '2', 'trajectories-0750am-0805am.txt'
            )
        
        self.data_path = data_path
        self.df = None
        self.vehicle_ids = None
        self.frame_range = None
        self.stats = {}
    
    def load(self, max_rows: Optional[int] = None) -> pd.DataFrame:
        """
        Load NGSIM data from file.
        
        Args:
            max_rows: Limit rows for faster testing (None = all)
        
        Returns:
            Processed DataFrame
        """
        print(f"Loading NGSIM data from: {self.data_path}")
        
        self.df = pd.read_csv(
            self.data_path, 
            sep=r'\s+',
            header=None,
            names=NGSIM_COLUMNS,
            nrows=max_rows
        )
        
        print(f"  Raw records: {len(self.df):,}")
        print(f"  Unique vehicles: {self.df['Vehicle_ID'].nunique()}")
        print(f"  Frame range: {self.df['Frame_ID'].min()} - {self.df['Frame_ID'].max()}")
        
        # Unit conversion
        if self.convert_to_meters:
            self.df['Local_X'] = self.df['Local_X'] * FEET_TO_METERS
            self.df['Local_Y'] = self.df['Local_Y'] * FEET_TO_METERS
            self.df['Global_X'] = self.df['Global_X'] * FEET_TO_METERS
            self.df['Global_Y'] = self.df['Global_Y'] * FEET_TO_METERS
            self.df['v_Length'] = self.df['v_Length'] * FEET_TO_METERS
            self.df['v_Width'] = self.df['v_Width'] * FEET_TO_METERS
            self.df['v_Vel'] = self.df['v_Vel'] * FPS_TO_MPS
            self.df['v_Acc'] = self.df['v_Acc'] * FPSQ_TO_MPSQ
            self.df['Space_Hdwy'] = self.df['Space_Hdwy'] * FEET_TO_METERS
        
        # Add derived features
        self._compute_derived_features()
        
        # Filter short tracks
        track_lengths = self.df.groupby('Vehicle_ID')['Frame_ID'].count()
        valid_vehicles = track_lengths[track_lengths >= self.min_track_length].index
        self.df = self.df[self.df['Vehicle_ID'].isin(valid_vehicles)].copy()
        
        self.vehicle_ids = sorted(self.df['Vehicle_ID'].unique())
        self.frame_range = (self.df['Frame_ID'].min(), self.df['Frame_ID'].max())
        
        # Compute statistics
        self._compute_stats()
        
        print(f"  After filtering: {len(self.df):,} records, {len(self.vehicle_ids)} vehicles")
        print(f"  Speed range: {self.stats['speed_min']:.1f} - {self.stats['speed_max']:.1f} m/s")
        print(f"  Lanes: {sorted(self.df['Lane_ID'].unique())}")
        
        return self.df
    
    def _compute_derived_features(self):
        """Add computed features to the dataframe."""
        # Sort by vehicle and frame for proper differencing
        self.df = self.df.sort_values(['Vehicle_ID', 'Frame_ID']).reset_index(drop=True)
        
        # Velocity components (vx = lateral, vy = longitudinal)
        self.df['vx'] = self.df.groupby('Vehicle_ID')['Local_X'].diff() / NGSIM_DT
        self.df['vy'] = self.df.groupby('Vehicle_ID')['Local_Y'].diff() / NGSIM_DT
        
        # Acceleration components
        self.df['ax'] = self.df.groupby('Vehicle_ID')['vx'].diff() / NGSIM_DT
        self.df['ay'] = self.df.groupby('Vehicle_ID')['vy'].diff() / NGSIM_DT
        
        # Jerk (derivative of acceleration)
        self.df['jerk_x'] = self.df.groupby('Vehicle_ID')['ax'].diff() / NGSIM_DT
        self.df['jerk_y'] = self.df.groupby('Vehicle_ID')['ay'].diff() / NGSIM_DT
        
        # Heading angle
        self.df['heading'] = np.arctan2(
            self.df['vx'].fillna(0), 
            self.df['vy'].fillna(0) + 1e-6
        )
        
        # Yaw rate (heading change rate)
        self.df['yaw_rate'] = self.df.groupby('Vehicle_ID')['heading'].diff() / NGSIM_DT
        
        # Speed (scalar)
        self.df['speed'] = np.sqrt(
            self.df['vx'].fillna(0)**2 + self.df['vy'].fillna(0)**2
        )
        
        # Rolling speed variance (window = 10 frames = 1 second)
        self.df['speed_var'] = self.df.groupby('Vehicle_ID')['speed'].transform(
            lambda x: x.rolling(10, min_periods=1).std()
        )
        
        # Lane center offset
        lane_centers = {1: 1.85, 2: 5.55, 3: 9.25, 4: 12.95, 5: 16.65, 6: 20.35, 7: 24.05, 8: 27.75}
        if self.convert_to_meters:
            lane_centers = {k: v for k, v in lane_centers.items()}
        self.df['lane_center'] = self.df['Lane_ID'].map(lane_centers).fillna(10.0)
        self.df['lateral_offset'] = abs(self.df['Local_X'] - self.df['lane_center'])
        
        # Lane change detection
        self.df['lane_change'] = self.df.groupby('Vehicle_ID')['Lane_ID'].diff().abs().fillna(0)
        
        # Fill NaN from differencing
        self.df = self.df.fillna(0)
    
    def _compute_stats(self):
        """Compute dataset statistics."""
        self.stats = {
            'num_vehicles': len(self.vehicle_ids) if self.vehicle_ids is not None else self.df['Vehicle_ID'].nunique(),
            'num_records': len(self.df),
            'num_frames': self.df['Frame_ID'].nunique(),
            'duration_seconds': (self.df['Frame_ID'].max() - self.df['Frame_ID'].min()) * NGSIM_DT,
            'speed_min': self.df['v_Vel'].min(),
            'speed_max': self.df['v_Vel'].max(),
            'speed_mean': self.df['v_Vel'].mean(),
            'speed_std': self.df['v_Vel'].std(),
            'acc_min': self.df['v_Acc'].min(),
            'acc_max': self.df['v_Acc'].max(),
            'acc_mean': self.df['v_Acc'].mean(),
            'num_lanes': self.df['Lane_ID'].nunique(),
            'vehicle_class_dist': self.df['v_Class'].value_counts().to_dict(),
            'lane_dist': self.df['Lane_ID'].value_counts().to_dict(),
            'avg_track_length': self.df.groupby('Vehicle_ID')['Frame_ID'].count().mean(),
            'lane_changes': int((self.df['lane_change'] > 0).sum()),
        }
    
    def get_vehicle_trajectory(self, vehicle_id: int) -> pd.DataFrame:
        """Get complete trajectory for a specific vehicle."""
        return self.df[self.df['Vehicle_ID'] == vehicle_id].sort_values('Frame_ID')
    
    def get_frame_data(self, frame_id: int) -> pd.DataFrame:
        """Get all vehicle states at a specific frame."""
        return self.df[self.df['Frame_ID'] == frame_id]
    
    def create_training_samples(self, stride: int = 5) -> Dict:
        """
        Create training samples for trajectory prediction.
        
        Each sample contains:
        - history: [history_len, features] - past trajectory
        - future: [future_len, 2] - future (x, y) positions
        - neighbors: list of neighbor histories
        - metadata: vehicle info
        
        Args:
            stride: Frame stride for sampling (reduce data redundancy)
        
        Returns:
            Dict with train/val/test splits
        """
        print("Creating training samples...")
        total_len = self.history_len + self.future_len
        
        samples = []
        feature_cols = ['Local_X', 'Local_Y', 'vx', 'vy', 'ax', 'ay', 
                        'v_Vel', 'v_Acc', 'heading', 'yaw_rate', 'speed_var',
                        'lateral_offset', 'Lane_ID', 'Space_Hdwy', 'Time_Hdwy']
        
        for vid in self.vehicle_ids:
            veh_data = self.get_vehicle_trajectory(vid)
            
            if len(veh_data) < total_len:
                continue
            
            frames = veh_data['Frame_ID'].values
            
            for start_idx in range(0, len(veh_data) - total_len, stride):
                end_idx = start_idx + total_len
                segment = veh_data.iloc[start_idx:end_idx]
                
                history = segment.iloc[:self.history_len][feature_cols].values
                future_xy = segment.iloc[self.history_len:][['Local_X', 'Local_Y']].values
                
                # Get neighbors in the history window
                mid_frame = segment.iloc[self.history_len]['Frame_ID']
                frame_data = self.get_frame_data(mid_frame)
                
                ego_x = segment.iloc[self.history_len]['Local_X']
                ego_y = segment.iloc[self.history_len]['Local_Y']
                
                neighbor_ids = []
                for _, neighbor in frame_data.iterrows():
                    if neighbor['Vehicle_ID'] == vid:
                        continue
                    dist = np.sqrt((neighbor['Local_X'] - ego_x)**2 + 
                                   (neighbor['Local_Y'] - ego_y)**2)
                    if dist < 50.0:  # 50m interaction radius
                        neighbor_ids.append(int(neighbor['Vehicle_ID']))
                
                samples.append({
                    'vehicle_id': int(vid),
                    'start_frame': int(frames[start_idx]),
                    'history': history.tolist(),
                    'future': future_xy.tolist(),
                    'neighbor_ids': neighbor_ids[:10],  # max 10 neighbors
                    'vehicle_class': int(segment.iloc[0]['v_Class']),
                    'lane_id': int(segment.iloc[self.history_len]['Lane_ID'])
                })
        
        # Split: 70% train, 15% val, 15% test
        np.random.seed(42)
        np.random.shuffle(samples)
        n = len(samples)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)
        
        result = {
            'train': samples[:train_end],
            'val': samples[train_end:val_end],
            'test': samples[val_end:],
            'feature_names': feature_cols,
            'num_features': len(feature_cols),
            'history_len': self.history_len,
            'future_len': self.future_len,
            'stats': self.stats
        }
        
        print(f"  Train: {len(result['train'])}, Val: {len(result['val'])}, Test: {len(result['test'])}")
        
        return result
    
    def convert_to_carsim_format(self) -> Dict:
        """
        Convert NGSIM data to the CarSim-compatible format used by the rest
        of the TrafficAI pipeline. This allows seamless switching between
        real NGSIM data and synthetic CarSim data.
        
        Returns:
            Dict in the same format as CarSimSimulator.generate_scenario()
        """
        frames = sorted(self.df['Frame_ID'].unique())
        
        # Sample subset of frames for manageable size
        sample_frames = frames[:min(len(frames), 1000)]
        
        all_states = []
        for frame_id in sample_frames:
            frame_data = self.get_frame_data(frame_id)
            frame_states = []
            
            for _, row in frame_data.iterrows():
                state = {
                    'vehicle_id': int(row['Vehicle_ID']),
                    'timestamp': float((frame_id - frames[0]) * NGSIM_DT),
                    'x': float(row['Local_Y']),    # NGSIM Y = longitudinal = our X
                    'y': float(row['Local_X']),    # NGSIM X = lateral = our Y
                    'vx': float(row['vy']) if not np.isnan(row['vy']) else 0.0,
                    'vy': float(row['vx']) if not np.isnan(row['vx']) else 0.0,
                    'ax': float(row['ay']) if not np.isnan(row['ay']) else 0.0,
                    'ay': float(row['ax']) if not np.isnan(row['ax']) else 0.0,
                    'heading': float(row['heading']) if not np.isnan(row['heading']) else 0.0,
                    'speed': float(row['v_Vel']) if not np.isnan(row['v_Vel']) else 0.0,
                    'lane_id': int(row['Lane_ID']),
                    'vehicle_type': VEHICLE_CLASSES.get(int(row['v_Class']), 'car'),
                    'yaw_rate': float(row['yaw_rate']) if not np.isnan(row['yaw_rate']) else 0.0
                }
                frame_states.append(state)
            
            all_states.append(frame_states)
        
        # Compute bounds
        y_max = self.df['Local_X'].max()
        x_max = self.df['Local_Y'].max()
        num_lanes = int(self.df['Lane_ID'].max())
        
        return {
            'scenario_name': 'NGSIM US-101 (7:50am-8:05am)',
            'scenario_type': 'highway',
            'num_vehicles': len(self.vehicle_ids),
            'num_timesteps': len(sample_frames),
            'dt': NGSIM_DT,
            'duration': len(sample_frames) * NGSIM_DT,
            'road_length': float(x_max),
            'num_lanes': num_lanes,
            'lane_width': float(y_max / num_lanes) if num_lanes > 0 else 3.7,
            'states': all_states,
            'metadata': {
                'source': 'NGSIM US-101',
                'location': 'Hollywood Freeway, Los Angeles, CA',
                'date': 'June 15, 2005',
                'time_period': '7:50am - 8:05am',
                'speed_limit': 29.06,  # ~65 mph in m/s
                'anomaly_probability': 0.0,
                'dataset_stats': self.stats
            }
        }
    
    def detect_anomalies(self) -> pd.DataFrame:
        """
        Detect anomalous driving behaviors in the NGSIM data.
        
        Rules:
        - Hard braking: acceleration < -3.0 m/s^2
        - Acceleration spike: acceleration > 3.0 m/s^2
        - Sudden lane change: lane changed between consecutive frames
        - High lateral movement: |lateral_offset| > 1.5m
        - Speed variation: speed_var > 5.0 m/s (zigzag)
        """
        anomalies = self.df.copy()
        
        anomalies['is_hard_braking'] = anomalies['v_Acc'] < -3.0
        anomalies['is_accel_spike'] = anomalies['v_Acc'] > 3.0
        anomalies['is_lane_change'] = anomalies['lane_change'] > 0
        anomalies['is_high_lateral'] = anomalies['lateral_offset'] > 1.5
        anomalies['is_zigzag'] = anomalies['speed_var'] > 5.0
        
        anomalies['is_anomalous'] = (
            anomalies['is_hard_braking'] | 
            anomalies['is_accel_spike'] | 
            anomalies['is_lane_change'] |
            anomalies['is_high_lateral'] |
            anomalies['is_zigzag']
        )
        
        anomaly_summary = {
            'total_anomalous_frames': int(anomalies['is_anomalous'].sum()),
            'anomaly_rate': float(anomalies['is_anomalous'].mean()),
            'hard_braking': int(anomalies['is_hard_braking'].sum()),
            'accel_spikes': int(anomalies['is_accel_spike'].sum()),
            'lane_changes': int(anomalies['is_lane_change'].sum()),
            'high_lateral': int(anomalies['is_high_lateral'].sum()),
            'zigzag': int(anomalies['is_zigzag'].sum()),
            'anomalous_vehicles': int(
                anomalies[anomalies['is_anomalous']]['Vehicle_ID'].nunique()
            )
        }
        
        print(f"\nAnomaly Detection Results:")
        for k, v in anomaly_summary.items():
            print(f"  {k}: {v}")
        
        return anomalies, anomaly_summary
    
    def get_interaction_graph(self, frame_id: int) -> Dict:
        """
        Build interaction graph for a specific frame.
        Used by Graph Transformer Network.
        
        Returns:
            Dict with nodes, edges, adjacency matrix, and edge features
        """
        frame_data = self.get_frame_data(frame_id)
        n = len(frame_data)
        
        if n == 0:
            return {'nodes': [], 'edges': [], 'adj_matrix': [], 'edge_features': []}
        
        positions = frame_data[['Local_X', 'Local_Y']].values
        velocities = frame_data[['vx', 'vy']].values
        
        # Adjacency: within 50m
        adj_matrix = np.zeros((n, n))
        edge_features = []
        edges = []
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    adj_matrix[i, j] = 1
                    continue
                dx = positions[j, 0] - positions[i, 0]
                dy = positions[j, 1] - positions[i, 1]
                dist = np.sqrt(dx**2 + dy**2)
                
                if dist < 50.0:
                    adj_matrix[i, j] = 1
                    dvx = velocities[j, 0] - velocities[i, 0]
                    dvy = velocities[j, 1] - velocities[i, 1]
                    rel_speed = np.sqrt(dvx**2 + dvy**2)
                    angle = np.arctan2(dy, dx + 1e-6)
                    ttc = dist / (rel_speed + 1e-6) if rel_speed > 0.1 else 999.0
                    
                    lane_i = frame_data.iloc[i]['Lane_ID']
                    lane_j = frame_data.iloc[j]['Lane_ID']
                    
                    edges.append({
                        'src': int(frame_data.iloc[i]['Vehicle_ID']),
                        'dst': int(frame_data.iloc[j]['Vehicle_ID']),
                        'distance': float(dist),
                        'rel_speed': float(rel_speed),
                        'ttc': float(min(ttc, 999)),
                        'angle': float(angle),
                        'lane_diff': float(abs(lane_i - lane_j))
                    })
                    edge_features.append([dx, dy, dvx, dvy, dist, angle, abs(lane_i - lane_j), min(ttc, 999)])
        
        nodes = []
        for _, row in frame_data.iterrows():
            nodes.append({
                'vehicle_id': int(row['Vehicle_ID']),
                'x': float(row['Local_X']),
                'y': float(row['Local_Y']),
                'vx': float(row['vx']),
                'vy': float(row['vy']),
                'speed': float(row['v_Vel']),
                'lane': int(row['Lane_ID']),
                'class': VEHICLE_CLASSES.get(int(row['v_Class']), 'car')
            })
        
        return {
            'nodes': nodes,
            'edges': edges,
            'adj_matrix': adj_matrix.tolist(),
            'edge_features': edge_features,
            'num_vehicles': n
        }


def load_ngsim_dataset(max_rows=None):
    """Convenience function to load NGSIM data."""
    loader = NGSIMDataLoader()
    loader.load(max_rows=max_rows)
    return loader


if __name__ == '__main__':
    # Demo: Load and explore NGSIM data
    loader = NGSIMDataLoader()
    df = loader.load(max_rows=500000)  # Load first 500K rows for demo
    
    print(f"\n--- Dataset Statistics ---")
    for key, val in loader.stats.items():
        print(f"  {key}: {val}")
    
    # Detect anomalies
    anomalies, summary = loader.detect_anomalies()
    
    # Create training samples
    samples = loader.create_training_samples(stride=10)
    
    # Convert to CarSim format
    carsim_data = loader.convert_to_carsim_format()
    print(f"\nCarSim format: {carsim_data['num_vehicles']} vehicles, "
          f"{carsim_data['num_timesteps']} frames")
    
    # Build interaction graph for a sample frame
    sample_frame = sorted(df['Frame_ID'].unique())[50]
    graph = loader.get_interaction_graph(sample_frame)
    print(f"\nInteraction graph (frame {sample_frame}): "
          f"{graph['num_vehicles']} nodes, {len(graph['edges'])} edges")
    
    print("\nNGSIM data loaded and processed successfully!")
