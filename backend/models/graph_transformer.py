"""
Graph Transformer Network (GTN) for Multi-Agent Interaction Modeling
=====================================================================
Models traffic as a dynamic graph where vehicles are nodes and
interactions are edges. Uses transformer-based attention to capture
complex multi-agent dependencies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer with multi-head attention.
    Learns attention weights between connected vehicle nodes.
    """
    
    def __init__(self, in_features: int, out_features: int, 
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads
        assert out_features % num_heads == 0
        
        self.W_q = nn.Linear(in_features, out_features, bias=False)
        self.W_k = nn.Linear(in_features, out_features, bias=False)
        self.W_v = nn.Linear(in_features, out_features, bias=False)
        self.W_e = nn.Linear(in_features, out_features, bias=False)  # Edge features
        
        self.out_proj = nn.Linear(out_features, out_features)
        self.layer_norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)
        
        # Edge gate for controlling information flow
        self.edge_gate = nn.Sequential(
            nn.Linear(out_features * 2, out_features),
            nn.GELU(),
            nn.Linear(out_features, 1),
            nn.Sigmoid()
        )
    
    def forward(self, node_features: torch.Tensor, adj_matrix: torch.Tensor,
                edge_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            node_features: [B, N, D] - Node feature matrix
            adj_matrix: [B, N, N] - Adjacency matrix
            edge_features: [B, N, N, D] - Optional edge features
        """
        B, N, D = node_features.shape
        
        Q = self.W_q(node_features).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.W_k(node_features).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.W_v(node_features).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Scaled dot-product attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Mask with adjacency matrix
        mask = adj_matrix.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)
        out = out.permute(0, 2, 1, 3).reshape(B, N, -1)
        out = self.out_proj(out)
        
        # Residual connection
        if node_features.shape[-1] == out.shape[-1]:
            out = self.layer_norm(out + node_features)
        else:
            out = self.layer_norm(out)
        
        return out


class InteractionEncoder(nn.Module):
    """
    Encodes pairwise vehicle interactions including:
    - Relative position
    - Relative velocity
    - Lane adjacency
    - Time-to-collision estimation
    """
    
    def __init__(self, feature_dim: int = 128):
        super().__init__()
        # Input: relative_pos(2) + relative_vel(2) + distance(1) + 
        #        relative_angle(1) + lane_diff(1) + ttc(1) = 8
        self.encoder = nn.Sequential(
            nn.Linear(8, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU()
        )
    
    def forward(self, agent_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute pairwise interaction features.
        
        Args:
            agent_states: [B, N, S] where S contains [x, y, vx, vy, ax, ay, lane, heading]
        
        Returns:
            edge_features: [B, N, N, D]
            adj_matrix: [B, N, N]
        """
        B, N, S = agent_states.shape
        
        positions = agent_states[:, :, :2]    # [B, N, 2]
        velocities = agent_states[:, :, 2:4]  # [B, N, 2]
        lanes = agent_states[:, :, 6:7]       # [B, N, 1]
        
        # Pairwise relative features
        pos_i = positions.unsqueeze(2).expand(-1, -1, N, -1)
        pos_j = positions.unsqueeze(1).expand(-1, N, -1, -1)
        rel_pos = pos_j - pos_i  # [B, N, N, 2]
        
        vel_i = velocities.unsqueeze(2).expand(-1, -1, N, -1)
        vel_j = velocities.unsqueeze(1).expand(-1, N, -1, -1)
        rel_vel = vel_j - vel_i  # [B, N, N, 2]
        
        # Distance
        distance = torch.norm(rel_pos, dim=-1, keepdim=True)  # [B, N, N, 1]
        
        # Relative angle
        angle = torch.atan2(rel_pos[:, :, :, 1], rel_pos[:, :, :, 0] + 1e-6)
        angle = angle.unsqueeze(-1)  # [B, N, N, 1]
        
        # Lane difference
        lane_i = lanes.unsqueeze(2).expand(-1, -1, N, -1)
        lane_j = lanes.unsqueeze(1).expand(-1, N, -1, -1)
        lane_diff = torch.abs(lane_j - lane_i)  # [B, N, N, 1]
        
        # Time-to-collision (simplified)
        closing_speed = torch.sum(rel_vel * (rel_pos / (distance + 1e-6)), dim=-1, keepdim=True)
        ttc = distance / (torch.abs(closing_speed) + 1e-6)
        ttc = torch.clamp(ttc, 0, 100)  # [B, N, N, 1]
        
        # Combine all features
        edge_input = torch.cat([rel_pos, rel_vel, distance, angle, lane_diff, ttc], dim=-1)
        edge_features = self.encoder(edge_input)  # [B, N, N, D]
        
        # Adjacency matrix based on distance threshold
        adj_matrix = (distance.squeeze(-1) < 50.0).float()  # 50m interaction radius
        # Self-loops
        adj_matrix = adj_matrix + torch.eye(N, device=agent_states.device).unsqueeze(0)
        adj_matrix = (adj_matrix > 0).float()
        
        return edge_features, adj_matrix


class GraphTransformerBlock(nn.Module):
    """Complete Graph Transformer Block with interaction-aware attention."""
    
    def __init__(self, d_model: int = 128, num_heads: int = 4, 
                 ff_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.graph_attn = GraphAttentionLayer(d_model, d_model, num_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor, 
                edge_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.graph_attn(x, adj, edge_feat)
        x = self.norm(x + self.ffn(x))
        return x


class GraphTransformerNetwork(nn.Module):
    """
    Complete Graph Transformer Network for Multi-Agent Interaction Modeling.
    
    Captures:
    - Overtaking behavior
    - Lane change influence  
    - Vehicle-to-vehicle dependency
    - Group dynamics
    """
    
    def __init__(self, input_dim: int = 8, d_model: int = 128, 
                 num_heads: int = 4, num_layers: int = 4, 
                 ff_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        
        # Node feature embedding
        self.node_embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Interaction encoder
        self.interaction_encoder = InteractionEncoder(d_model)
        
        # Graph Transformer layers
        self.layers = nn.ModuleList([
            GraphTransformerBlock(d_model, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        
        # Attention weight storage for explainability
        self.attention_weights = None
    
    def forward(self, agent_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            agent_states: [B, N, S] where S = [x, y, vx, vy, ax, ay, lane, heading]
        
        Returns:
            Dict with:
                - node_embeddings: [B, N, D] - Updated node features
                - edge_features: [B, N, N, D] - Interaction features
                - adj_matrix: [B, N, N] - Adjacency matrix
                - interaction_scores: [B, N, N] - Pairwise interaction importance
        """
        B, N, S = agent_states.shape
        
        # Encode node features
        node_features = self.node_embed(agent_states)
        
        # Encode interactions
        edge_features, adj_matrix = self.interaction_encoder(agent_states)
        
        # Apply Graph Transformer layers
        for layer in self.layers:
            node_features = layer(node_features, adj_matrix, edge_features)
        
        # Output projection
        node_embeddings = self.output_proj(node_features)
        
        # Compute interaction importance scores
        interaction_scores = torch.bmm(node_embeddings, node_embeddings.transpose(1, 2))
        interaction_scores = interaction_scores / math.sqrt(node_embeddings.shape[-1])
        interaction_scores = torch.sigmoid(interaction_scores) * adj_matrix
        
        return {
            'node_embeddings': node_embeddings,
            'edge_features': edge_features,
            'adj_matrix': adj_matrix,
            'interaction_scores': interaction_scores
        }
