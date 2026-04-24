# -*- coding: utf-8 -*-
"""
UNetEdgeExtractor — exact checkpoint match (v4)
enc1: direct block Conv2d(3,64)  → enc1.conv.block.0.weight [64,3,3,3]
enc2: direct block Conv2d(64,128) → enc2.conv.block.0.weight [128,64,3,3]  (NO in_conv!)
enc3: direct block Conv2d(128,256) → enc3.conv.block.0.weight [256,128,3,3] (NO in_conv!)
bottleneck: direct block (no .conv wrapper) → bottleneck.block.0.weight [512,256,3,3]
"""
import torch, torch.nn as nn, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))


class UNetEdgeExtractor(nn.Module):
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()

        # All encoders: direct block, NO in_conv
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

        # bottleneck: direct block (no .conv) → bottleneck.block.0.weight
        self.bottleneck = nn.Module()
        self.bottleneck.block = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Decoders: dec3.up.weight  +  dec3.conv.block.0.weight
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
        edge_prob = torch.softmax(logits, dim=1)[:, 1:2, :, :]
        return logits, edge_prob


def main():
    ckpt_path = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model.pth"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    model = UNetEdgeExtractor(in_channels=3)

    # Verify key-by-key match
    ck_keys = list(sd.keys())
    m_keys  = list(model.state_dict().keys())
    print(f"Checkpoint: {len(ck_keys)} keys")
    print(f"Model:     {len(m_keys)} keys")

    # Find first mismatch
    all_match = (set(ck_keys) == set(m_keys))
    print(f"All keys match: {all_match}")

    if not all_match:
        missing = set(m_keys) - set(ck_keys)
        extra   = set(ck_keys) - set(m_keys)
        if missing: print(f"Model has, checkpoint doesn't: {missing}")
        if extra:   print(f"Checkpoint has, model doesn't: {extra}")

    model.load_state_dict(sd, strict=True)
    print("[OK] Loaded!")

    model.eval()
    dummy = torch.randn(1, 3, 256, 192)
    raw = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model_raw.onnx"
    torch.onnx.export(model, dummy, raw,
        input_names=['image'], output_names=['logits', 'edge_prob'],
        opset_version=11, do_constant_folding=True)
    print(f"[1/3] Raw: {raw}")

    import onnx, onnxsim
    m = onnx.load(raw)
    before = len([n for n in m.graph.node if n.op_type == 'Shape'])
    m2, ok = onnxsim.simplify(m, overwrite_input_shapes={'image': [1, 3, 256, 192]})
    after = len([n for n in m2.graph.node if n.op_type == 'Shape'])
    print(f"[2/3] Shape ops: {before} -> {after}  ok={ok}")

    out = r"C:\Users\23501\.qclaw\workspace\bsds500_output\best_model_halcon.onnx"
    onnx.save(m2, out)
    sz = Path(out).stat().st_size / 1024 / 1024
    print(f"[3/3] HALCON ONNX: {out} ({sz:.1f} MB)")
    print("DONE")


if __name__ == "__main__":
    main()