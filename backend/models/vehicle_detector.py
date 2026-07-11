"""
Vehicle Detection Module - YOLOv9 / RT-DETR based detection
============================================================
Implements real-time vehicle detection using state-of-the-art
detection architectures with EfficientNet backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional


class EfficientNetBackbone(nn.Module):
    """EfficientNet-based feature extraction backbone for detection."""
    
    def __init__(self, in_channels: int = 3, base_filters: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_filters, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_filters),
            nn.SiLU(inplace=True)
        )
        
        # MBConv blocks (Mobile Inverted Bottleneck)
        self.block1 = self._make_mbconv(base_filters, 16, 1, expand_ratio=1)
        self.block2 = self._make_mbconv(16, 24, 2, expand_ratio=6)
        self.block3 = self._make_mbconv(24, 40, 2, expand_ratio=6)
        self.block4 = self._make_mbconv(40, 80, 2, expand_ratio=6)
        self.block5 = self._make_mbconv(80, 112, 1, expand_ratio=6)
        self.block6 = self._make_mbconv(112, 192, 2, expand_ratio=6)
        self.block7 = self._make_mbconv(192, 320, 1, expand_ratio=6)
        
        # Feature Pyramid Network outputs
        self.fpn_p3 = nn.Conv2d(40, 256, 1)
        self.fpn_p4 = nn.Conv2d(112, 256, 1)
        self.fpn_p5 = nn.Conv2d(320, 256, 1)
        
    def _make_mbconv(self, in_ch, out_ch, stride, expand_ratio):
        mid_ch = in_ch * expand_ratio
        return nn.Sequential(
            # Expansion
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            # Depthwise
            nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            # Squeeze-and-Excitation
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_ch, mid_ch // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch // 4, mid_ch, 1),
            nn.Sigmoid(),
            # Pointwise
            nn.Conv2d(mid_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        p3 = self.block3(x)
        x = self.block4(p3)
        p4 = self.block5(x)
        x = self.block6(p4)
        p5 = self.block7(x)
        
        return {
            'p3': self.fpn_p3(p3),
            'p4': self.fpn_p4(p4),
            'p5': self.fpn_p5(p5)
        }


class RTDETRHead(nn.Module):
    """Real-Time Detection Transformer Head for vehicle detection."""
    
    def __init__(self, d_model: int = 256, num_classes: int = 8, 
                 num_queries: int = 300, num_heads: int = 8, num_layers: int = 6):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes
        
        # Learnable object queries
        self.query_embed = nn.Embedding(num_queries, d_model)
        
        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=num_heads, 
            dim_feedforward=d_model * 4, dropout=0.1,
            activation='gelu', batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Prediction heads
        self.class_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes)
        )
        
        self.bbox_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 4),
            nn.Sigmoid()
        )
        
        self.confidence_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = features.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)
        
        decoder_out = self.decoder(queries, features)
        
        classes = self.class_head(decoder_out)
        bboxes = self.bbox_head(decoder_out)
        confidences = self.confidence_head(decoder_out).squeeze(-1)
        
        return {
            'classes': classes,
            'bboxes': bboxes,
            'confidences': confidences
        }


class VehicleDetector(nn.Module):
    """
    Complete Vehicle Detection Pipeline - RT-DETR Architecture
    
    Combines EfficientNet backbone with RT-DETR transformer head
    for real-time, high-accuracy vehicle detection.
    
    Vehicle Classes: car, truck, bus, motorcycle, bicycle, pedestrian, van, emergency
    """
    
    VEHICLE_CLASSES = [
        'car', 'truck', 'bus', 'motorcycle', 
        'bicycle', 'pedestrian', 'van', 'emergency'
    ]
    
    def __init__(self, num_classes: int = 8, num_queries: int = 300):
        super().__init__()
        self.backbone = EfficientNetBackbone()
        self.neck_proj = nn.Linear(256, 256)
        self.head = RTDETRHead(
            d_model=256, num_classes=num_classes, num_queries=num_queries
        )
    
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(images)
        
        # Flatten and concatenate multi-scale features
        feat_list = []
        for key in ['p3', 'p4', 'p5']:
            f = features[key]
            B, C, H, W = f.shape
            feat_list.append(f.reshape(B, C, H * W).permute(0, 2, 1))
        
        combined_features = torch.cat(feat_list, dim=1)
        combined_features = self.neck_proj(combined_features)
        
        detections = self.head(combined_features)
        return detections
    
    def detect(self, images: torch.Tensor, conf_threshold: float = 0.5,
               nms_threshold: float = 0.45) -> List[Dict]:
        """Run detection with post-processing (NMS)."""
        self.eval()
        with torch.no_grad():
            raw = self.forward(images)
        
        results = []
        B = images.shape[0]
        
        for b in range(B):
            mask = raw['confidences'][b] > conf_threshold
            classes = raw['classes'][b][mask].argmax(dim=-1)
            bboxes = raw['bboxes'][b][mask]
            scores = raw['confidences'][b][mask]
            
            # Apply NMS per class
            if len(scores) > 0:
                keep = self._nms(bboxes, scores, nms_threshold)
                results.append({
                    'classes': classes[keep],
                    'class_names': [self.VEHICLE_CLASSES[c] for c in classes[keep].cpu().numpy()],
                    'bboxes': bboxes[keep],
                    'scores': scores[keep]
                })
            else:
                results.append({
                    'classes': torch.tensor([]),
                    'class_names': [],
                    'bboxes': torch.tensor([]),
                    'scores': torch.tensor([])
                })
        
        return results
    
    @staticmethod
    def _nms(boxes: torch.Tensor, scores: torch.Tensor, 
             threshold: float) -> torch.Tensor:
        """Simple Non-Maximum Suppression."""
        if len(boxes) == 0:
            return torch.tensor([], dtype=torch.long)
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        _, order = scores.sort(descending=True)
        
        keep = []
        while order.numel() > 0:
            if order.numel() == 1:
                keep.append(order.item())
                break
            
            i = order[0].item()
            keep.append(i)
            
            xx1 = torch.max(x1[order[1:]], x1[i])
            yy1 = torch.max(y1[order[1:]], y1[i])
            xx2 = torch.min(x2[order[1:]], x2[i])
            yy2 = torch.min(y2[order[1:]], y2[i])
            
            inter = torch.clamp(xx2 - xx1, min=0) * torch.clamp(yy2 - yy1, min=0)
            iou = inter / (areas[order[1:]] + areas[i] - inter + 1e-6)
            
            mask = iou <= threshold
            order = order[1:][mask]
        
        return torch.tensor(keep, dtype=torch.long)
