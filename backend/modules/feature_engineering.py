"""
Feature Engineering Pipeline
==============================
Extracts spatio-temporal features from raw vehicle states.
"""

import numpy as np
from typing import Dict, List, Optional
import math


class FeatureEngineer:
    """Extract features: position, velocity, acceleration, lane, inter-vehicle distance, etc."""
    
    FEATURE_NAMES = [
        'x', 'y', 'vx', 'vy', 'ax', 'ay', 'lane_id', 'heading',
        'speed', 'yaw_rate', 'jerk_x', 'jerk_y', 'speed_variation',
        'lateral_offset', 'time_headway'
    ]
    
    def __init__(self, history_len: int = 20, future_len: int = 30):
        self.history_len = history_len
        self.future_len = future_len
    
    def extract_features(self, scenario_data: Dict) -> Dict:
        """Extract features from scenario data."""
        states = scenario_data['states']
        dt = scenario_data['dt']
        num_timesteps = len(states)
        
        # Collect per-vehicle trajectories
        vehicle_data = {}
        for t, frame in enumerate(states):
            for state in frame:
                vid = state['vehicle_id']
                if vid not in vehicle_data:
                    vehicle_data[vid] = []
                vehicle_data[vid].append(state)
        
        # Extract features per vehicle
        all_features = {}
        for vid, traj in vehicle_data.items():
            features = self._compute_vehicle_features(traj, dt)
            all_features[vid] = features
        
        # Compute pairwise features
        pairwise = self._compute_pairwise_features(states)
        
        # Create training samples
        samples = self._create_samples(all_features, num_timesteps)
        
        return {
            'vehicle_features': all_features,
            'pairwise_features': pairwise,
            'samples': samples,
            'feature_names': self.FEATURE_NAMES,
            'num_vehicles': len(vehicle_data),
            'num_timesteps': num_timesteps
        }
    
    def _compute_vehicle_features(self, trajectory: List[Dict], dt: float) -> Dict:
        """Compute per-vehicle features over trajectory."""
        n = len(trajectory)
        features = {name: np.zeros(n) for name in self.FEATURE_NAMES}
        
        for i, state in enumerate(trajectory):
            features['x'][i] = state['x']
            features['y'][i] = state['y']
            features['vx'][i] = state['vx']
            features['vy'][i] = state['vy']
            features['ax'][i] = state['ax']
            features['ay'][i] = state['ay']
            features['lane_id'][i] = state['lane_id']
            features['heading'][i] = state['heading']
            features['speed'][i] = state['speed']
            features['yaw_rate'][i] = state.get('yaw_rate', 0)
            
            # Jerk (derivative of acceleration)
            if i > 0:
                features['jerk_x'][i] = (state['ax'] - trajectory[i-1]['ax']) / dt
                features['jerk_y'][i] = (state['ay'] - trajectory[i-1]['ay']) / dt
            
            # Speed variation (rolling std)
            if i >= 5:
                speeds = [trajectory[j]['speed'] for j in range(max(0, i-5), i+1)]
                features['speed_variation'][i] = np.std(speeds)
            
            # Lateral offset from lane center
            lane_center = state['lane_id'] * 3.7 + 1.85
            features['lateral_offset'][i] = abs(state['y'] - lane_center)
        
        return features
    
    def _compute_pairwise_features(self, states: List) -> List:
        """Compute pairwise interaction features per timestep."""
        pairwise = []
        for frame in states:
            frame_pairs = []
            for i, s1 in enumerate(frame):
                for j, s2 in enumerate(frame):
                    if i >= j:
                        continue
                    dx = s2['x'] - s1['x']
                    dy = s2['y'] - s1['y']
                    dist = math.sqrt(dx**2 + dy**2)
                    dvx = s2['vx'] - s1['vx']
                    dvy = s2['vy'] - s1['vy']
                    rel_speed = math.sqrt(dvx**2 + dvy**2)
                    ttc = dist / (rel_speed + 1e-6) if rel_speed > 0.1 else 999
                    frame_pairs.append({
                        'v1': s1['vehicle_id'], 'v2': s2['vehicle_id'],
                        'distance': dist, 'rel_speed': rel_speed,
                        'ttc': min(ttc, 999), 'dx': dx, 'dy': dy
                    })
            pairwise.append(frame_pairs)
        return pairwise
    
    def _create_samples(self, all_features: Dict, num_timesteps: int) -> List:
        """Create training samples with history/future windows."""
        samples = []
        for vid, features in all_features.items():
            n = len(features['x'])
            for t in range(self.history_len, n - self.future_len):
                history = {k: v[t-self.history_len:t].tolist() for k, v in features.items()}
                future = {
                    'x': features['x'][t:t+self.future_len].tolist(),
                    'y': features['y'][t:t+self.future_len].tolist()
                }
                samples.append({
                    'vehicle_id': vid,
                    'start_timestep': t - self.history_len,
                    'current_timestep': t,
                    'history': history,
                    'future': future
                })
        return samples
