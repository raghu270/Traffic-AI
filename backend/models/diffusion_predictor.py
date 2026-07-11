"""
Diffusion-based Multimodal Trajectory Prediction Model
=======================================================
Generates multiple possible future trajectories using a
denoising diffusion probabilistic model (DDPM) conditioned
on agent history, interaction features, and scene context.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Dict, List, Tuple, Optional


def get_timestep_embedding(timesteps: torch.Tensor, 
                           embedding_dim: int) -> torch.Tensor:
    """Sinusoidal timestep embedding for diffusion."""
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class ConditionalResBlock(nn.Module):
    """Residual block conditioned on timestep and context."""
    
    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        # Conditional modulation (FiLM)
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, dim * 2)
        )
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(self.linear1(h))
        
        # Apply condition via FiLM (Feature-wise Linear Modulation)
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        h = h * (1 + scale) + shift
        
        h = self.norm2(h)
        h = self.dropout(F.silu(self.linear2(h)))
        return x + h


class DiffusionTrajectoryDenoiser(nn.Module):
    """
    Denoising network for trajectory prediction.
    Takes noisy future trajectory + context → predicts noise.
    """
    
    def __init__(self, traj_dim: int = 2, d_model: int = 256,
                 cond_dim: int = 128, pred_horizon: int = 30,
                 num_layers: int = 6, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.pred_horizon = pred_horizon
        self.traj_dim = traj_dim
        
        # Trajectory input projection
        self.traj_embed = nn.Sequential(
            nn.Linear(traj_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        
        # Timestep embedding
        self.time_embed = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )
        
        # Context conditioning
        self.context_proj = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, pred_horizon, d_model) * 0.02)
        
        # Conditional residual blocks
        self.res_blocks = nn.ModuleList([
            ConditionalResBlock(d_model, d_model, dropout)
            for _ in range(num_layers)
        ])
        
        # Self-attention layers
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.attn_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, traj_dim)
        )
    
    def forward(self, noisy_traj: torch.Tensor, timestep: torch.Tensor,
                context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            noisy_traj: [B, T_pred, 2] - Noisy future trajectory
            timestep: [B] - Diffusion timestep
            context: [B, D_cond] - Conditioning context
        
        Returns:
            predicted_noise: [B, T_pred, 2]
        """
        B = noisy_traj.shape[0]
        
        # Embed trajectory
        h = self.traj_embed(noisy_traj) + self.pos_encoding[:, :noisy_traj.shape[1]]
        
        # Embed timestep
        t_emb = get_timestep_embedding(timestep, h.shape[-1])
        t_emb = self.time_embed(t_emb)
        
        # Embed context
        c_emb = self.context_proj(context)
        
        # Combined condition
        cond = t_emb + c_emb  # [B, D]
        
        # Process through conditional blocks
        for res_block, attn, norm in zip(self.res_blocks, self.attn_layers, self.attn_norms):
            h = res_block(h, cond)
            # Self-attention
            attn_out, _ = attn(h, h, h)
            h = norm(h + attn_out)
        
        # Predict noise
        noise_pred = self.output_proj(h)
        return noise_pred


class DiffusionTrajectoryPredictor(nn.Module):
    """
    Complete Diffusion-based Trajectory Prediction System.
    
    Features:
    - Multimodal: Generates K diverse future trajectories
    - Probabilistic: Models uncertainty through diffusion process
    - Conditioned: Uses agent history, interactions, and scene context
    - More stable training than GAN-based approaches
    
    Process:
    1. Forward process: gradually add noise to ground truth trajectory
    2. Reverse process: iteratively denoise from random noise → predicted trajectory
    """
    
    def __init__(self, traj_dim: int = 2, d_model: int = 256,
                 cond_dim: int = 128, pred_horizon: int = 30,
                 num_diffusion_steps: int = 100, num_modes: int = 6,
                 beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        
        self.pred_horizon = pred_horizon
        self.traj_dim = traj_dim
        self.num_diffusion_steps = num_diffusion_steps
        self.num_modes = num_modes
        
        # Denoising network
        self.denoiser = DiffusionTrajectoryDenoiser(
            traj_dim, d_model, cond_dim, pred_horizon
        )
        
        # Mode selector - predicts which modes are most likely
        self.mode_selector = nn.Sequential(
            nn.Linear(cond_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_modes)
        )
        
        # Noise schedule (linear)
        betas = torch.linspace(beta_start, beta_end, num_diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', 
                             torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))
    
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, 
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: add noise to trajectory."""
        if noise is None:
            noise = torch.randn_like(x0)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise
    
    def training_loss(self, future_traj: torch.Tensor, 
                      context: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.
        
        Args:
            future_traj: [B, T_pred, 2] - Ground truth future trajectory
            context: [B, D_cond] - Context features
        """
        B = future_traj.shape[0]
        
        # Sample random timesteps
        t = torch.randint(0, self.num_diffusion_steps, (B,), 
                          device=future_traj.device)
        
        # Sample noise
        noise = torch.randn_like(future_traj)
        
        # Forward diffusion
        noisy_traj = self.q_sample(future_traj, t, noise)
        
        # Predict noise
        noise_pred = self.denoiser(noisy_traj, t, context)
        
        # MSE loss
        diffusion_loss = F.mse_loss(noise_pred, noise)
        
        # Mode selection loss (if we have mode labels)
        mode_logits = self.mode_selector(context)
        
        return {
            'diffusion_loss': diffusion_loss,
            'mode_logits': mode_logits,
            'total_loss': diffusion_loss
        }
    
    @torch.no_grad()
    def sample(self, context: torch.Tensor, 
               num_samples: int = 6) -> Dict[str, torch.Tensor]:
        """
        Generate multiple trajectory predictions via reverse diffusion.
        
        Args:
            context: [B, D_cond] - Context features
            num_samples: Number of trajectory samples per agent
        
        Returns:
            Dict with:
                - trajectories: [B, K, T_pred, 2] - Predicted trajectories
                - probabilities: [B, K] - Mode probabilities
        """
        B = context.shape[0]
        device = context.device
        
        all_trajs = []
        
        for k in range(num_samples):
            # Start from pure noise
            x = torch.randn(B, self.pred_horizon, self.traj_dim, device=device)
            
            # Reverse diffusion
            for t_idx in reversed(range(self.num_diffusion_steps)):
                t = torch.full((B,), t_idx, device=device, dtype=torch.long)
                
                # Predict noise
                noise_pred = self.denoiser(x, t, context)
                
                # Compute x_{t-1}
                beta = self.betas[t_idx]
                alpha = self.alphas[t_idx]
                alpha_cumprod = self.alphas_cumprod[t_idx]
                
                x = self.sqrt_recip_alphas[t_idx] * (
                    x - beta / self.sqrt_one_minus_alphas_cumprod[t_idx] * noise_pred
                )
                
                # Add noise (except at final step)
                if t_idx > 0:
                    noise = torch.randn_like(x)
                    x = x + torch.sqrt(beta) * noise
            
            all_trajs.append(x)
        
        trajectories = torch.stack(all_trajs, dim=1)  # [B, K, T_pred, 2]
        
        # Mode probabilities
        mode_logits = self.mode_selector(context)
        probabilities = F.softmax(mode_logits[:, :num_samples], dim=-1)
        
        return {
            'trajectories': trajectories,
            'probabilities': probabilities
        }
