# -*- coding: utf-8 -*-
"""
Export ONNX for HALCON - 避免 Shape 算子
"""
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ============================================================
# 3-level UNet (必须与训练时完全一致)
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

class UNetEdgeExtractor(nn.Module):
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        # Encoder (3 levels)
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = ConvBlock(256, 512)
        
        # Decoder (3 levels)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)
        
        # Output
        self.out_conv = nn.Conv2d(64, num_classes, 1)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)           # [B, 64, H, W]
        e2 = self.enc2(self.pool(e1))  # [B, 128, H/2, W/2]
        e3 = self.enc3(self.pool(e2))  # [B, 256, H/4, W/4]
        
        # Bottleneck
        b = self.bottleneck(self.pool(e3))  # [B, 512, H/8, W/8]
        
        # Decoder (使用固定尺寸的上采样，避免 interpolate)
        d3 = self.up3(b)            # [B, 256, H/4, W/4]
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        
        d2 = self.up2(d3)           # [B, 128, H/2, W/2]
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        
        d1 = self.up1(d2)           # [B, 64, H, W]
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        
        logits = self.out_conv(d1)  # [B, 2, H, W]
        
        # Softmax for segmentation probabilities
        edge_prob = torch.softmax(logits, dim=1)[:, 1:2, :, :]  # [B, 1, H, W]
        
        return logits, edge_prob

# ============================================================
# Export
# ============================================================

def export():
    # 加载模型
    model = UNetEdgeExtractor(in_channels=3, num_classes=2)
    
    ckpt_path = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    
    model.eval()
    
    # 固定输入尺寸 [1, 3, 256, 192]
    dummy_input = torch.randn(1, 3, 256, 192)
    
    output_path = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model_halcon_fixed.onnx"
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['image'],
        output_names=['logits', 'edge_prob'],
        opset_version=11,
        do_constant_folding=True,
        # 关键：禁用所有动态 shape
        keep_initializers_as_inputs=False,
    )
    
    print(f"✅ ONNX 导出成功: {output_path}")
    
    # 验证
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX 验证通过")
    
    # 检查是否有 Shape 算子
    shape_ops = [n for n in onnx_model.graph.node if n.op_type == 'Shape']
    if shape_ops:
        print(f"⚠️  警告: 仍有 {len(shape_ops)} 个 Shape 算子")
        for n in shape_ops:
            print(f"   - {n.name}")
    else:
        print("✅ 无 Shape 算子")

if __name__ == "__main__":
    export()
