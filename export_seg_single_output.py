# -*- coding: utf-8 -*-
"""
Export ONNX for HALCON Segmentation — single output (softmax probabilities)

HALCON segmentation models expect:
  - Input: image [B, C, H, W]
  - Output: class probabilities [B, num_classes, H, W] (after softmax)

We bake ImageNet normalization into the model so HALCON doesn't need to
handle it externally. The single output makes it unambiguous for
HALCON to interpret as a segmentation model.
"""
import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ============================================================
# 3-level UNet — exact checkpoint match (v4)
# ============================================================

class UNetEdgeExtractor(nn.Module):
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()

        self.enc1 = nn.Module()
        self.enc1.conv = nn.ModuleDict({
            'block': nn.Sequential(
                nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
        })
        self.enc2 = nn.Module()
        self.enc2.conv = nn.ModuleDict({
            'block': nn.Sequential(
                nn.Conv2d(64, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
            )
        })
        self.enc3 = nn.Module()
        self.enc3.conv = nn.ModuleDict({
            'block': nn.Sequential(
                nn.Conv2d(128, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )
        })

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = nn.Module()
        self.bottleneck.block = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        def make_decoder(in_ch, skip_ch, out_ch):
            m = nn.Module()
            m.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
            m.conv = nn.ModuleDict({
                'block': nn.Sequential(
                    nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                )
            })
            return m

        self.dec3 = make_decoder(512, 256, 256)
        self.dec2 = make_decoder(256, 128, 128)
        self.dec1 = make_decoder(128, 64, 64)

        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1.conv['block'](x)
        e2 = self.enc2.conv['block'](self.pool(e1))
        e3 = self.enc3.conv['block'](self.pool(e2))
        b  = self.bottleneck.block(self.pool(e3))
        d3 = self.dec3.conv['block'](torch.cat([self.dec3.up(b), e3], dim=1))
        d2 = self.dec2.conv['block'](torch.cat([self.dec2.up(d3), e2], dim=1))
        d1 = self.dec1.conv['block'](torch.cat([self.dec1.up(d2), e1], dim=1))
        logits = self.out_conv(d1)
        return logits


# ============================================================
# Wrapper: ImageNet normalization + UNet + softmax
# ============================================================

class NormUNetSoftmax(nn.Module):
    """Bakes ImageNet normalization + softmax into ONNX.

    Input:  [0, 255] uint8-equivalent float tensor [B, 3, H, W]
    Output: softmax probabilities [B, 2, H, W]
    """
    def __init__(self, unet):
        super().__init__()
        self.unet = unet
        # ImageNet normalization constants
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        # x is [0, 255], normalize to ImageNet range
        x = (x / 255.0 - self.mean) / self.std
        logits = self.unet(x)          # [B, 2, H, W]
        probs = torch.softmax(logits, dim=1)  # [B, 2, H, W]
        return probs


def main():
    ckpt_path = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model.pth"
    output_path = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model_seg_single.onnx"

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    # Build UNet
    unet = UNetEdgeExtractor(in_channels=3, num_classes=2)
    unet.load_state_dict(sd, strict=True)
    print(f"[OK] UNet loaded ({len(sd)} keys)")

    # Wrap with normalization + softmax
    model = NormUNetSoftmax(unet)
    model.eval()

    # Export
    dummy = torch.randn(1, 3, 256, 192)
    raw_path = output_path.replace('.onnx', '_raw.onnx')

    torch.onnx.export(
        model, dummy, raw_path,
        input_names=['image'],
        output_names=['probabilities'],
        opset_version=11,
        do_constant_folding=True,
        keep_initializers_as_inputs=False,
    )
    print(f"[1/3] Raw exported: {raw_path}")

    # Simplify to remove Shape ops
    import onnx, onnxsim
    m = onnx.load(raw_path)
    shape_before = len([n for n in m.graph.node if n.op_type == 'Shape'])
    m2, ok = onnxsim.simplify(m, overwrite_input_shapes={'image': [1, 3, 256, 192]})
    shape_after = len([n for n in m2.graph.node if n.op_type == 'Shape'])
    print(f"[2/3] Shape ops: {shape_before} -> {shape_after}  simplify_ok={ok}")

    onnx.save(m2, output_path)
    sz = Path(output_path).stat().st_size / 1024 / 1024
    print(f"[3/3] Saved: {output_path} ({sz:.1f} MB)")

    # Verify with onnxruntime
    import onnxruntime as ort
    import numpy as np
    sess = ort.InferenceSession(output_path)
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    print(f"\nVerification:")
    print(f"  Input:  {inp.name} {inp.shape} {inp.type}")
    print(f"  Output: {out.name} {out.shape} {out.type}")

    # Quick numerical test
    test_input = np.random.randint(0, 256, size=[1, 3, 256, 192]).astype(np.float32)
    result = sess.run(None, {inp.name: test_input})[0]
    print(f"  Output range: [{result.min():.4f}, {result.max():.4f}]")
    print(f"  Output sum per pixel (should be ~1.0): {result[0, :, 128, 96].sum():.4f}")
    print(f"  Channel 0 (bg) mean: {result[0, 0].mean():.4f}")
    print(f"  Channel 1 (edge) mean: {result[0, 1].mean():.4f}")

    if shape_after == 0 and result.min() >= 0 and result.max() <= 1.0:
        print("\n✅ Export successful — ready for HALCON segmentation!")
    else:
        print("\n⚠️  Check warnings above")


if __name__ == "__main__":
    main()
