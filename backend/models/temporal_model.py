"""
Temporal Modeling - Motion Transformer + TrajFormer + LSTM Hybrid
=================================================================
Captures long-term dependencies, sequential movement patterns,
and behavior evolution over time using a hybrid architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Tuple, Optional


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal sequences."""
    
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                             (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MotionTransformerEncoder(nn.Module):
    """
    Motion Transformer for scene-level trajectory encoding.
    Uses attention over time steps and across agents simultaneously.
    """
    
    def __init__(self, d_model: int = 128, num_heads: int = 8, 
                 num_layers: int = 4, ff_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads,
            dim_feedforward=ff_dim, dropout=dropout,
            activation='gelu', batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, T, D] temporal features
            mask: Optional attention mask
        Returns:
            [B, T, D] encoded features
        """
        x = self.pos_encoding(x)
        x = self.encoder(x, src_key_padding_mask=mask)
        return self.layer_norm(x)


class TemporalLSTM(nn.Module):
    """
    Bi-directional LSTM for capturing local temporal dynamics.
    Complements transformer's global attention with local sequential modeling.
    """
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 256, 
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.projection = nn.Linear(hidden_dim * 2, input_dim)
        self.layer_norm = nn.LayerNorm(input_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple]:
        """
        Args:
            x: [B, T, D]
        Returns:
            output: [B, T, D]
            (h_n, c_n): final hidden states
        """
        output, (h_n, c_n) = self.lstm(x)
        output = self.projection(output)
        output = self.layer_norm(output + x)  # Residual
        return output, (h_n, c_n)


class CrossAttentionFusion(nn.Module):
    """
    Cross-attention module to fuse Transformer and LSTM features.
    Allows each representation to attend to the other.
    """
    
    def __init__(self, d_model: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, query: torch.Tensor, 
                key_value: torch.Tensor) -> torch.Tensor:
        attended, _ = self.cross_attn(query, key_value, key_value)
        x = self.norm1(query + attended)
        x = self.norm2(x + self.ffn(x))
        return x


class TrajFormerHybrid(nn.Module):
    """
    Hybrid Temporal Model: Motion Transformer + LSTM + Cross-Attention Fusion
    
    Architecture:
    1. Input projection → shared embedding
    2. Motion Transformer → global temporal context
    3. Bi-LSTM → local sequential patterns
    4. Cross-attention fusion → combine both views
    5. Temporal aggregation → final representation
    
    Captures:
    - Long-term dependencies (Transformer)
    - Sequential movement patterns (LSTM)
    - Behavior evolution over time (Fusion)
    """
    
    def __init__(self, input_dim: int = 128, d_model: int = 128, 
                 num_heads: int = 8, num_transformer_layers: int = 4,
                 num_lstm_layers: int = 2, ff_dim: int = 512, 
                 dropout: float = 0.1, max_seq_len: int = 50):
        super().__init__()
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Temporal branches
        self.motion_transformer = MotionTransformerEncoder(
            d_model, num_heads, num_transformer_layers, ff_dim, dropout
        )
        
        self.temporal_lstm = TemporalLSTM(
            d_model, d_model, num_lstm_layers, dropout
        )
        
        # Fusion
        self.fusion_t2l = CrossAttentionFusion(d_model, num_heads, dropout)
        self.fusion_l2t = CrossAttentionFusion(d_model, num_heads, dropout)
        
        # Gated combination
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        # Output
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        
        # Temporal attention for aggregation
        self.temporal_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )
    
    def forward(self, trajectory_features: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Args:
            trajectory_features: [B, T, D] - Temporal feature sequence
            mask: Optional padding mask [B, T]
        
        Returns:
            Dict with:
                - temporal_features: [B, T, D] - Time-step features
                - aggregated: [B, D] - Aggregated temporal representation
                - attention_weights: [B, T] - Temporal attention weights
        """
        B, T, D = trajectory_features.shape
        
        # Project input
        x = self.input_proj(trajectory_features)
        
        # Transformer branch - global context
        transformer_out = self.motion_transformer(x, mask)
        
        # LSTM branch - local patterns
        lstm_out, hidden = self.temporal_lstm(x)
        
        # Cross-attention fusion
        fused_t2l = self.fusion_t2l(transformer_out, lstm_out)
        fused_l2t = self.fusion_l2t(lstm_out, transformer_out)
        
        # Gated combination
        combined = torch.cat([fused_t2l, fused_l2t], dim=-1)
        gate_value = self.gate(combined)
        fused = gate_value * fused_t2l + (1 - gate_value) * fused_l2t
        
        # Output projection
        output = self.output_proj(fused)
        
        # Temporal attention for aggregation
        attn_scores = self.temporal_attn(output).squeeze(-1)  # [B, T]
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        aggregated = torch.bmm(attn_weights.unsqueeze(1), output).squeeze(1)  # [B, D]
        
        return {
            'temporal_features': output,
            'aggregated': aggregated,
            'attention_weights': attn_weights
        }
