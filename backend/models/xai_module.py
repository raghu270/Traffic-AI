"""
Explainable AI (XAI) Module
=============================
Provides interpretability via SHAP, attention visualization,
and saliency maps for safety-critical transparency.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional


class AttentionExplainer:
    """Extract and visualize attention weights from models."""
    
    def __init__(self):
        self.attention_cache = {}
    
    def extract_attention(self, model_output: Dict) -> Dict:
        weights = {}
        if 'interaction_scores' in model_output:
            scores = model_output['interaction_scores']
            if isinstance(scores, torch.Tensor):
                scores = scores.detach().cpu().numpy()
            weights['interaction_attention'] = scores.tolist() if hasattr(scores, 'tolist') else scores
        if 'attention_weights' in model_output:
            aw = model_output['attention_weights']
            if isinstance(aw, torch.Tensor):
                aw = aw.detach().cpu().numpy()
            weights['temporal_attention'] = aw.tolist() if hasattr(aw, 'tolist') else aw
        return weights
    
    def compute_feature_importance(self, model, input_data, target_idx=0):
        """Gradient-based feature importance (saliency)."""
        input_data.requires_grad_(True)
        output = model(input_data)
        if isinstance(output, dict):
            target = list(output.values())[0]
        else:
            target = output
        if target.dim() > 1:
            target = target.sum()
        target.backward()
        saliency = input_data.grad.abs()
        importance = saliency.mean(dim=list(range(1, saliency.dim())))
        return {
            'saliency_map': saliency.detach().cpu().numpy().tolist(),
            'feature_importance': importance.detach().cpu().numpy().tolist()
        }


class SHAPExplainer:
    """SHAP-inspired feature attribution for trajectory predictions."""
    
    def __init__(self, num_samples: int = 50):
        self.num_samples = num_samples
    
    def explain_prediction(self, model, input_features, baseline=None):
        if baseline is None:
            baseline = torch.zeros_like(input_features)
        model.eval()
        with torch.no_grad():
            base_output = model(baseline)
            full_output = model(input_features)
        D = input_features.shape[-1]
        shapley_values = torch.zeros_like(input_features)
        for _ in range(self.num_samples):
            perm = torch.randperm(D)
            for i in range(D):
                mask_with = baseline.clone()
                mask_without = baseline.clone()
                for j in range(i + 1):
                    idx = perm[j].item()
                    mask_with[..., idx] = input_features[..., idx]
                for j in range(i):
                    idx = perm[j].item()
                    mask_without[..., idx] = input_features[..., idx]
                with torch.no_grad():
                    out_with = model(mask_with)
                    out_without = model(mask_without)
                if isinstance(out_with, dict):
                    val_with = list(out_with.values())[0]
                    val_without = list(out_without.values())[0]
                else:
                    val_with, val_without = out_with, out_without
                marginal = (val_with - val_without).mean().item()
                shapley_values[..., perm[i].item()] += marginal
        shapley_values /= self.num_samples
        return {'shapley_values': shapley_values.detach().cpu().numpy().tolist()}


class XAIModule:
    """Complete XAI pipeline combining attention, SHAP, and saliency."""
    
    def __init__(self):
        self.attention_explainer = AttentionExplainer()
        self.shap_explainer = SHAPExplainer(num_samples=20)
    
    def explain(self, model_outputs: Dict, model=None, input_data=None):
        explanations = {}
        explanations['attention'] = self.attention_explainer.extract_attention(model_outputs)
        if 'risk_heatmap' in model_outputs:
            risk = model_outputs['risk_heatmap']
            if isinstance(risk, torch.Tensor):
                risk = risk.detach().cpu().numpy()
            explanations['risk_visualization'] = risk.tolist() if hasattr(risk, 'tolist') else risk
        if 'anomaly_scores' in model_outputs:
            scores = model_outputs['anomaly_scores']
            if isinstance(scores, torch.Tensor):
                scores = scores.detach().cpu().numpy()
            explanations['anomaly_explanation'] = {
                'scores': scores.tolist() if hasattr(scores, 'tolist') else scores,
                'threshold': 0.7
            }
        if 'behavior_labels' in model_outputs:
            labels = model_outputs['behavior_labels']
            if isinstance(labels, torch.Tensor):
                labels = labels.detach().cpu().numpy()
            explanations['behavior_explanation'] = labels.tolist() if hasattr(labels, 'tolist') else labels
        return explanations
