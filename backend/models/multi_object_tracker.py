"""
Multi-Object Tracking Module - ByteTrack + Transformer MOT
============================================================
Implements continuous vehicle tracking with unique ID assignment
using ByteTrack association and Transformer-based re-identification.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import math


@dataclass 
class TrackState:
    """Represents the state of a tracked vehicle."""
    track_id: int
    bbox: np.ndarray          # [x1, y1, x2, y2]
    position: np.ndarray      # [cx, cy]
    velocity: np.ndarray      # [vx, vy]
    acceleration: np.ndarray  # [ax, ay]
    class_id: int
    class_name: str
    confidence: float
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    trajectory: List[np.ndarray] = field(default_factory=list)
    features: Optional[np.ndarray] = None
    is_activated: bool = False


class KalmanFilter2D:
    """2D Kalman Filter for motion prediction in tracking."""
    
    def __init__(self):
        # State: [cx, cy, w, h, vx, vy, vw, vh]
        self.dim_state = 8
        self.dim_obs = 4
        
        # State transition matrix
        self.F = np.eye(self.dim_state)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        
        # Observation matrix
        self.H = np.eye(self.dim_obs, self.dim_state)
        
        # Process noise
        self.Q = np.eye(self.dim_state) * 0.01
        self.Q[4:, 4:] *= 10.0
        
        # Measurement noise
        self.R = np.eye(self.dim_obs) * 1.0
        
    def initiate(self, measurement: np.ndarray):
        """Initialize state from first measurement."""
        state = np.zeros(self.dim_state)
        state[:4] = measurement
        covariance = np.eye(self.dim_state) * 10.0
        covariance[4:, 4:] *= 100.0
        return state, covariance
    
    def predict(self, state: np.ndarray, covariance: np.ndarray):
        """Predict next state."""
        state = self.F @ state
        covariance = self.F @ covariance @ self.F.T + self.Q
        return state, covariance
    
    def update(self, state: np.ndarray, covariance: np.ndarray, 
               measurement: np.ndarray):
        """Update state with measurement."""
        innovation = measurement - self.H @ state
        S = self.H @ covariance @ self.H.T + self.R
        K = covariance @ self.H.T @ np.linalg.inv(S)
        
        state = state + K @ innovation
        covariance = (np.eye(self.dim_state) - K @ self.H) @ covariance
        return state, covariance


class ReIDTransformer(nn.Module):
    """Transformer-based Re-Identification network for robust tracking."""
    
    def __init__(self, feature_dim: int = 128, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, nhead=num_heads,
            dim_feedforward=feature_dim * 4, dropout=0.1,
            activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        B, C, H, W = features.shape
        features = features.reshape(B, C, H * W).permute(0, 2, 1)
        features = self.transformer(features)
        features = features.mean(dim=1)  # Global average pooling
        features = self.projection(features)
        features = F.normalize(features, p=2, dim=-1)
        return features


class ByteTracker:
    """
    ByteTrack-style Multi-Object Tracker
    
    Implements a two-stage association strategy:
    1. High-confidence detections matched first
    2. Low-confidence detections used for recovery
    """
    
    def __init__(self, max_age: int = 30, min_hits: int = 3,
                 high_threshold: float = 0.6, low_threshold: float = 0.1):
        self.max_age = max_age
        self.min_hits = min_hits
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.kalman = KalmanFilter2D()
        self.tracks: List[Dict] = []
        self.next_id = 1
        self.frame_count = 0
    
    def update(self, detections: List[Dict]) -> List[TrackState]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of detection dicts with 'bbox', 'class_id', 
                       'class_name', 'confidence'
        
        Returns:
            List of active TrackState objects
        """
        self.frame_count += 1
        
        # Separate high and low confidence detections
        high_dets = [d for d in detections if d['confidence'] >= self.high_threshold]
        low_dets = [d for d in detections 
                    if self.low_threshold <= d['confidence'] < self.high_threshold]
        
        # Predict all existing tracks
        for track in self.tracks:
            track['state'], track['covariance'] = self.kalman.predict(
                track['state'], track['covariance']
            )
        
        # First association: high confidence detections
        if high_dets and self.tracks:
            cost_matrix = self._compute_cost_matrix(self.tracks, high_dets)
            matched, unmatched_tracks, unmatched_dets = self._hungarian_match(
                cost_matrix, threshold=0.7
            )
            
            for t_idx, d_idx in matched:
                self._update_track(self.tracks[t_idx], high_dets[d_idx])
            
            remaining_tracks = [self.tracks[i] for i in unmatched_tracks]
            remaining_dets_idx = unmatched_dets
        else:
            remaining_tracks = self.tracks.copy()
            remaining_dets_idx = list(range(len(high_dets)))
        
        # Second association: low confidence detections with remaining tracks
        if low_dets and remaining_tracks:
            cost_matrix = self._compute_cost_matrix(remaining_tracks, low_dets)
            matched, unmatched_tracks2, _ = self._hungarian_match(
                cost_matrix, threshold=0.5
            )
            
            for t_idx, d_idx in matched:
                self._update_track(remaining_tracks[t_idx], low_dets[d_idx])
        
        # Create new tracks for unmatched high detections
        for d_idx in remaining_dets_idx:
            if d_idx < len(high_dets):
                self._create_track(high_dets[d_idx])
        
        # Remove dead tracks
        self.tracks = [t for t in self.tracks 
                       if t['time_since_update'] < self.max_age]
        
        # Return active tracks
        active_tracks = []
        for track in self.tracks:
            if track['hits'] >= self.min_hits or self.frame_count <= self.min_hits:
                cx, cy = track['state'][0], track['state'][1]
                w, h = track['state'][2], track['state'][3]
                
                # Compute velocity and acceleration
                if len(track['trajectory']) >= 2:
                    prev = track['trajectory'][-1]
                    velocity = np.array([cx - prev[0], cy - prev[1]])
                else:
                    velocity = np.array([0.0, 0.0])
                
                if len(track['trajectory']) >= 3:
                    prev_vel = track['trajectory'][-1] - track['trajectory'][-2]
                    curr_vel = velocity
                    acceleration = curr_vel - prev_vel
                else:
                    acceleration = np.array([0.0, 0.0])
                
                track['trajectory'].append(np.array([cx, cy]))
                
                active_tracks.append(TrackState(
                    track_id=track['id'],
                    bbox=np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2]),
                    position=np.array([cx, cy]),
                    velocity=velocity,
                    acceleration=acceleration,
                    class_id=track['class_id'],
                    class_name=track['class_name'],
                    confidence=track['confidence'],
                    age=track['age'],
                    hits=track['hits'],
                    time_since_update=track['time_since_update'],
                    trajectory=track['trajectory'].copy(),
                    is_activated=True
                ))
        
        return active_tracks
    
    def _create_track(self, detection: Dict):
        """Create a new track from detection."""
        bbox = detection['bbox']
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        state, covariance = self.kalman.initiate(np.array([cx, cy, w, h]))
        
        self.tracks.append({
            'id': self.next_id,
            'state': state,
            'covariance': covariance,
            'class_id': detection.get('class_id', 0),
            'class_name': detection.get('class_name', 'unknown'),
            'confidence': detection['confidence'],
            'age': 0,
            'hits': 1,
            'time_since_update': 0,
            'trajectory': [np.array([cx, cy])]
        })
        self.next_id += 1
    
    def _update_track(self, track: Dict, detection: Dict):
        """Update existing track with new detection."""
        bbox = detection['bbox']
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        
        track['state'], track['covariance'] = self.kalman.update(
            track['state'], track['covariance'], np.array([cx, cy, w, h])
        )
        track['confidence'] = detection['confidence']
        track['hits'] += 1
        track['time_since_update'] = 0
        track['age'] += 1
    
    def _compute_cost_matrix(self, tracks: List[Dict], 
                              detections: List[Dict]) -> np.ndarray:
        """Compute IoU-based cost matrix between tracks and detections."""
        cost = np.zeros((len(tracks), len(detections)))
        
        for i, track in enumerate(tracks):
            cx, cy, w, h = track['state'][:4]
            track_bbox = np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
            
            for j, det in enumerate(detections):
                det_bbox = np.array(det['bbox'])
                iou = self._compute_iou(track_bbox, det_bbox)
                cost[i, j] = 1.0 - iou
        
        return cost
    
    @staticmethod
    def _compute_iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """Compute IoU between two bounding boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        
        return inter / (area1 + area2 - inter + 1e-6)
    
    @staticmethod
    def _hungarian_match(cost_matrix: np.ndarray, 
                         threshold: float) -> Tuple[List, List, List]:
        """Simple greedy matching (simplified Hungarian)."""
        matched = []
        unmatched_tracks = list(range(cost_matrix.shape[0]))
        unmatched_dets = list(range(cost_matrix.shape[1]))
        
        if cost_matrix.size == 0:
            return matched, unmatched_tracks, unmatched_dets
        
        # Greedy matching by minimum cost
        while True:
            if cost_matrix.size == 0:
                break
            min_idx = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
            if cost_matrix[min_idx] > threshold:
                break
            
            t_idx, d_idx = min_idx
            matched.append((unmatched_tracks[t_idx], unmatched_dets[d_idx]))
            
            cost_matrix = np.delete(cost_matrix, t_idx, axis=0)
            cost_matrix = np.delete(cost_matrix, d_idx, axis=1)
            
            unmatched_tracks.pop(t_idx)
            unmatched_dets.pop(d_idx)
        
        return matched, unmatched_tracks, unmatched_dets


import torch.nn.functional as F
