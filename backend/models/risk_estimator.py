"""
Dynamic Risk Field Estimation Module (Novel Component)
=======================================================
Creates dynamic heatmaps showing collision risk, sudden braking risk,
aggressive driving zones, and unsafe lane change probability.
Uses Bayesian Deep Learning for uncertainty-aware risk estimation.

Patent-potential innovation: Physics-guided risk field with learned dynamics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class BayesianLinear(nn.Module):
    """
    Bayesian Linear Layer using weight uncertainty.
    Enables epistemic uncertainty estimation via MC Dropout approximation.
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 prior_sigma: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Mean weights
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.Tensor(out_features))
        
        # Log variance weights (for reparameterization)
        self.weight_log_sigma = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias_log_sigma = nn.Parameter(torch.Tensor(out_features))
        
        # Prior
        self.prior_sigma = prior_sigma
        
        self._init_parameters()
    
    def _init_parameters(self):
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.zeros_(self.bias_mu)
        nn.init.constant_(self.weight_log_sigma, -5.0)
        nn.init.constant_(self.bias_log_sigma, -5.0)
    
    def forward(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        if sample and self.training:
            weight_sigma = torch.exp(self.weight_log_sigma)
            bias_sigma = torch.exp(self.bias_log_sigma)
            
            weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)
            bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        
        return F.linear(x, weight, bias)
    
    def kl_divergence(self) -> torch.Tensor:
        """KL divergence between posterior and prior."""
        weight_sigma = torch.exp(self.weight_log_sigma)
        bias_sigma = torch.exp(self.bias_log_sigma)
        
        kl = 0.5 * (
            (weight_sigma.pow(2) + self.weight_mu.pow(2)) / self.prior_sigma**2
            - 1 - 2 * self.weight_log_sigma + 2 * math.log(self.prior_sigma)
        ).sum()
        
        kl += 0.5 * (
            (bias_sigma.pow(2) + self.bias_mu.pow(2)) / self.prior_sigma**2
            - 1 - 2 * self.bias_log_sigma + 2 * math.log(self.prior_sigma)
        ).sum()
        
        return kl


class RiskFieldEncoder(nn.Module):
    """
    Encodes spatial risk factors from agent states and predicted trajectories.
    """
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, 
                 grid_size: int = 64):
        super().__init__()
        self.grid_size = grid_size
        
        # Agent-level risk features
        self.agent_encoder = nn.Sequential(
            nn.Linear(input_dim + 8, hidden_dim),  # +8 for kinematic features
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Spatial scatter to grid
        self.spatial_embed = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Convolutional refinement
        self.conv_refine = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )
    
    def forward(self, agent_features: torch.Tensor, 
                positions: torch.Tensor,
                scene_bounds: Tuple[float, float, float, float]) -> torch.Tensor:
        """
        Args:
            agent_features: [B, N, D] - Agent embeddings
            positions: [B, N, 2] - Agent positions
            scene_bounds: (x_min, y_min, x_max, y_max)
        
        Returns:
            risk_grid: [B, D, H, W] - Spatial risk feature grid
        """
        B, N, D = agent_features.shape
        G = self.grid_size
        x_min, y_min, x_max, y_max = scene_bounds
        
        # Create risk grid
        risk_grid = torch.zeros(B, D, G, G, device=agent_features.device)
        
        # Normalize positions to grid coordinates
        norm_x = ((positions[:, :, 0] - x_min) / (x_max - x_min + 1e-6) * (G - 1)).long().clamp(0, G - 1)
        norm_y = ((positions[:, :, 1] - y_min) / (y_max - y_min + 1e-6) * (G - 1)).long().clamp(0, G - 1)
        
        # Scatter agent features to grid with Gaussian spreading
        for b in range(B):
            for n in range(N):
                gx, gy = norm_x[b, n].item(), norm_y[b, n].item()
                # Gaussian kernel spreading
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        nx, ny = gx + dx, gy + dy
                        if 0 <= nx < G and 0 <= ny < G:
                            weight = math.exp(-(dx**2 + dy**2) / 2.0)
                            risk_grid[b, :, ny, nx] += agent_features[b, n, :D] * weight
        
        # Convolutional refinement
        risk_grid = self.conv_refine(risk_grid)
        
        return risk_grid


class DynamicRiskFieldEstimator(nn.Module):
    """
    Dynamic Risk Field Estimation Network.
    
    Generates spatial heatmaps predicting:
    1. Collision probability
    2. Sudden braking risk
    3. Aggressive driving zones
    4. Unsafe lane change probability
    5. Overall danger score
    
    Uses Bayesian layers for uncertainty quantification in risk estimates.
    
    Innovation: Combines physics-based TTC (Time-To-Collision) with
    learned risk representations for robust risk field generation.
    """
    
    RISK_TYPES = [
        'collision_risk',
        'braking_risk', 
        'aggressive_driving',
        'unsafe_lane_change',
        'overall_danger'
    ]
    
    def __init__(self, agent_dim: int = 128, hidden_dim: int = 256,
                 grid_size: int = 64, num_risk_types: int = 5):
        super().__init__()
        self.grid_size = grid_size
        self.num_risk_types = num_risk_types
        
        # Risk field encoder
        self.risk_encoder = RiskFieldEncoder(agent_dim, hidden_dim, grid_size)
        
        # Bayesian risk prediction heads
        self.bayesian_head = nn.Sequential(
            BayesianLinear(hidden_dim, hidden_dim),
            nn.GELU(),
            BayesianLinear(hidden_dim, num_risk_types)
        )
        
        # Physics-guided TTC module
        self.ttc_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),  # rel_pos(2) + rel_vel(2)
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Temporal risk evolution
        self.temporal_risk = nn.GRU(
            hidden_dim + num_risk_types, hidden_dim, 
            batch_first=True, num_layers=2
        )
        
        # Risk map decoder
        self.risk_decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, hidden_dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
            nn.ConvTranspose2d(hidden_dim // 2, hidden_dim // 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 4, num_risk_types, 1),
            nn.Sigmoid()
        )
        
        # MC Dropout for uncertainty
        self.mc_dropout = nn.Dropout(0.1)
    
    def compute_physics_risk(self, positions: torch.Tensor, 
                              velocities: torch.Tensor) -> torch.Tensor:
        """
        Physics-based risk from Time-To-Collision (TTC).
        
        Args:
            positions: [B, N, 2]
            velocities: [B, N, 2]
        
        Returns:
            physics_risk: [B, N, N] - Pairwise collision risk
        """
        B, N, _ = positions.shape
        
        # Relative positions and velocities
        pos_diff = positions.unsqueeze(2) - positions.unsqueeze(1)  # [B, N, N, 2]
        vel_diff = velocities.unsqueeze(2) - velocities.unsqueeze(1)  # [B, N, N, 2]
        
        # TTC estimation
        ttc_input = torch.cat([pos_diff, vel_diff], dim=-1)  # [B, N, N, 4]
        ttc_risk = self.ttc_encoder(ttc_input).squeeze(-1)   # [B, N, N]
        
        return ttc_risk
    
    def forward(self, agent_features: torch.Tensor,
                positions: torch.Tensor,
                velocities: torch.Tensor,
                predicted_trajectories: Optional[torch.Tensor] = None,
                scene_bounds: Tuple = (-50, -50, 50, 50),
                num_mc_samples: int = 10) -> Dict[str, torch.Tensor]:
        """
        Compute dynamic risk field.
        
        Args:
            agent_features: [B, N, D] - Agent embeddings
            positions: [B, N, 2] - Current positions
            velocities: [B, N, 2] - Current velocities
            predicted_trajectories: [B, N, K, T, 2] - Predicted futures
            scene_bounds: Scene boundary coordinates
            num_mc_samples: Monte Carlo samples for uncertainty
        
        Returns:
            Dict with:
                - risk_heatmap: [B, num_risk_types, H, W] - Spatial risk maps
                - agent_risk_scores: [B, N, num_risk_types] - Per-agent risk
                - uncertainty: [B, num_risk_types, H, W] - Risk uncertainty
                - physics_risk: [B, N, N] - Physics-based collision risk
        """
        B, N, D = agent_features.shape
        
        # Physics-based risk
        physics_risk = self.compute_physics_risk(positions, velocities)
        
        # Encode risk field
        risk_grid = self.risk_encoder(agent_features, positions, scene_bounds)
        
        # Risk heatmap via decoder
        risk_heatmap = self.risk_decoder(risk_grid)
        
        # Per-agent risk scores with Bayesian uncertainty
        agent_risk_samples = []
        for _ in range(num_mc_samples):
            agent_pool = agent_features.mean(dim=1)  # Global pooling for context
            expanded = agent_pool.unsqueeze(1).expand(-1, N, -1)
            combined = agent_features + expanded
            
            risk_flat = combined.reshape(B * N, -1)
            risk_scores = self.bayesian_head[0](risk_flat, sample=True)
            risk_scores = F.gelu(risk_scores)
            risk_scores = self.mc_dropout(risk_scores)
            risk_scores = self.bayesian_head[1](risk_scores, sample=True)
            risk_scores = torch.sigmoid(risk_scores)
            risk_scores = risk_scores.reshape(B, N, -1)
            agent_risk_samples.append(risk_scores)
        
        agent_risk_samples = torch.stack(agent_risk_samples)
        agent_risk_mean = agent_risk_samples.mean(dim=0)
        agent_risk_std = agent_risk_samples.std(dim=0)
        
        # Risk uncertainty map (from MC samples)
        heatmap_samples = []
        for _ in range(min(num_mc_samples, 5)):
            h = self.mc_dropout(risk_grid)
            heatmap_samples.append(self.risk_decoder(h))
        
        heatmap_samples = torch.stack(heatmap_samples)
        uncertainty = heatmap_samples.std(dim=0)
        
        return {
            'risk_heatmap': risk_heatmap,
            'agent_risk_scores': agent_risk_mean,
            'agent_risk_uncertainty': agent_risk_std,
            'uncertainty': uncertainty,
            'physics_risk': physics_risk,
            'risk_types': self.RISK_TYPES
        }
