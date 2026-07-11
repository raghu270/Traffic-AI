"""
Abnormal Behavior Detection Module
====================================
Detects anomalous driving patterns using Spatio-Temporal Anomaly Transformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional
import math


class SpatioTemporalAnomalyTransformer(nn.Module):
    """Transformer-based anomaly detector learning normal driving patterns."""
    
    def __init__(self, input_dim=128, d_model=128, num_heads=8, 
                 num_layers=3, ff_dim=512, dropout=0.1, window_size=20):
        super().__init__()
        self.window_size = window_size
        self.input_embed = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.sigma = nn.Parameter(torch.ones(1) * 5.0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.series_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.reconstruction_head = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, input_dim)
        )
        self.anomaly_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1)
        )
    
    def forward(self, x):
        embedded = self.input_embed(x)
        series_out = self.series_encoder(embedded)
        reconstruction = self.reconstruction_head(series_out)
        anomaly_scores = torch.sigmoid(self.anomaly_head(series_out).squeeze(-1))
        recon_error = F.mse_loss(reconstruction, x, reduction='none').mean(dim=-1)
        combined_score = 0.5 * anomaly_scores + 0.5 * torch.sigmoid(recon_error * 10)
        return {
            'anomaly_scores': combined_score, 'reconstruction': reconstruction,
            'reconstruction_error': recon_error, 'raw_scores': anomaly_scores
        }


class ContrastiveLearningModule(nn.Module):
    """Self-supervised contrastive learning for anomaly detection."""
    
    def __init__(self, feature_dim=128, projection_dim=64, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim), nn.GELU(), nn.Linear(feature_dim, projection_dim)
        )
        self.aug1 = nn.Sequential(nn.Dropout(0.2), nn.Linear(feature_dim, feature_dim), nn.GELU())
        self.aug2 = nn.Sequential(nn.Dropout(0.3), nn.Linear(feature_dim, feature_dim), nn.GELU())
    
    def forward(self, features):
        view1, view2 = self.aug1(features), self.aug2(features)
        z1, z2 = self.projection(view1), self.projection(view2)
        z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
        sim = torch.mm(z1, z2.T) / self.temperature
        labels = torch.arange(z1.shape[0], device=z1.device)
        loss = F.cross_entropy(sim, labels)
        return {'contrastive_loss': loss, 'projection_1': z1, 'projection_2': z2}


class AbnormalBehaviorDetector(nn.Module):
    """Complete Abnormal Behavior Detection System."""
    
    BEHAVIOR_TYPES = [
        'sudden_lane_change', 'acceleration_spike', 'zigzag_motion',
        'hard_braking', 'erratic_steering', 'wrong_way'
    ]
    
    def __init__(self, input_dim=128, d_model=128, window_size=20, anomaly_threshold=0.7):
        super().__init__()
        self.anomaly_threshold = anomaly_threshold
        self.anomaly_transformer = SpatioTemporalAnomalyTransformer(input_dim, d_model, window_size=window_size)
        self.contrastive_module = ContrastiveLearningModule(d_model)
        self.behavior_classifier = nn.Sequential(
            nn.Linear(d_model + 1, d_model), nn.GELU(), nn.LayerNorm(d_model),
            nn.Linear(d_model, len(self.BEHAVIOR_TYPES)), nn.Sigmoid()
        )
        self.register_buffer('accel_threshold', torch.tensor(4.0))
        self.register_buffer('brake_threshold', torch.tensor(-6.0))
    
    def forward(self, sequence_features, kinematics=None):
        anomaly_output = self.anomaly_transformer(sequence_features)
        anomaly_scores = anomaly_output['anomaly_scores']
        temporal_pool = sequence_features.mean(dim=1)
        contrastive_output = self.contrastive_module(temporal_pool)
        series_out = self.anomaly_transformer.series_encoder(
            self.anomaly_transformer.input_embed(sequence_features)
        )
        class_input = torch.cat([series_out, anomaly_scores.unsqueeze(-1)], dim=-1)
        behavior_probs = self.behavior_classifier(class_input)
        is_anomalous = (anomaly_scores > self.anomaly_threshold).float()
        return {
            'anomaly_scores': anomaly_scores, 'behavior_labels': behavior_probs,
            'behavior_types': self.BEHAVIOR_TYPES, 'is_anomalous': is_anomalous,
            'reconstruction_error': anomaly_output['reconstruction_error'],
            'contrastive_loss': contrastive_output['contrastive_loss']
        }
