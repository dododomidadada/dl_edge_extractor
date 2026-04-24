# -*- coding: utf-8 -*-
"""
export_onnx.py
==============
将 train_bsds500.py 训练好的 best_model.pth 导出为 ONNX 格式。

修复记录：
  - in_channels=3（RGB，与训练一致）
  - image_size=(256, 192) → dummy_input shape [1,3,256,192]
  - checkpoint 用 ckpt["model_state_dict"] 加载（已确认格式）
  - ONNX 输出名统一为 ['logits', 'edge_prob']
  - infer_onnx / infer_openvino 的 session.run 输出名同步修正
"""

import os
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# 模型架构（与 train_bsds500.py 中的 UNetEdgeExtractor 完全一致）
# 注意：这是 3 级 UNet（enc1/2/3 + bottleneck 512），
#       与 edge_extractor_pytorch.py 中的 4 级版本不同！
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        return self.pool(self.conv(x)), self.conv(x)

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNetEdgeExtractor(nn.Module):
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        self.num_classes = num_classes
        # 3 级编码器
        self.enc1 = EncoderBlock(in_channels, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.bottleneck = ConvBlock(256, 512)
        # 3 级解码器
        self.dec3 = DecoderBlock(512, 256)
        self.dec2 = DecoderBlock(256, 128)
        self.dec1 = DecoderBlock(128, 64)
        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        _, s1 = self.enc1(x)
        _, s2 = self.enc2(s1)
        _, s3 = self.enc3(s2)
        x = self.bottleneck(s3)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        logits = self.out_conv(x)
        prob_edge = torch.sigmoid(logits[:, 1:2, :, :])
        return logits, prob_edge


def skeletonize(binary_image):
    img = binary_image.copy()
    img = (img > 0).astype(np.uint8)
    skeleton = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skeleton = cv2.bitwise_or(skeleton, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skeleton


def prune_skeleton(skeleton, max_prune=5):
    if cv2.countNonZero(skeleton) == 0:
        return skeleton
    result = skeleton.copy()
    contours, _ = cv2.findContours(skeleton, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        if len(cnt) < max_prune:
            cv2.drawContours(result, [cnt], -1, 0, -1)
    return result

# ============================================================
# 默认路径（与 train_bsds500.py 保持一致）
# ============================================================
DEFAULT_CKPT   = os.path.join(os.path.dirname(SCRIPT_DIR),
                              'bsds500_output', 'best_model.pth')
# 如果上面路径不存在，再试 workspace 根目录下的 bsds500_output
if not os.path.exists(DEFAULT_CKPT):
    DEFAULT_CKPT = r'C:\Users\23501\.qclaw\workspace\bsds500_output\best_model.pth'

DEFAULT_ONNX   = os.path.join(os.path.dirname(SCRIPT_DIR),
                              'bsds500_output', 'best_model.onnx')
if not os.path.exists(os.path.dirname(DEFAULT_ONNX)):
    DEFAULT_ONNX = r'C:\Users\23501\.qclaw\workspace\bsds500_output\best_model.onnx'


# ============================================================
# 1. 导出 ONNX
# ============================================================

def export_to_onnx(
    ckpt_path=DEFAULT_CKPT,
    output_path=DEFAULT_ONNX,
    image_size=(256, 192),   # (H, W)，与训练一致
    in_channels=3,           # RGB，与训练一致
    opset=11,
):
    """
    加载 best_model.pth 并导出为 ONNX。

    参数
    ----
    ckpt_path   : checkpoint 路径（dict 格式，含 model_state_dict）
    output_path : 输出 .onnx 路径
    image_size  : (H, W)，必须与训练时一致，默认 (256, 192)
    in_channels : 输入通道数，训练用 RGB=3
    opset       : ONNX opset 版本，默认 11
    """
    print(f"[export] checkpoint : {ckpt_path}")
    print(f"[export] output     : {output_path}")
    print(f"[export] image_size : H={image_size[0]}, W={image_size[1]}")
    print(f"[export] in_channels: {in_channels}")

    # 加载模型
    model = UNetEdgeExtractor(in_channels=in_channels, num_classes=2)
    ckpt  = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
        print(f"[export] epoch={ckpt.get('epoch','?')}  "
              f"F1={ckpt.get('f1_best','?'):.4f}  "
              f"IoU={ckpt.get('iou','?'):.4f}")
    elif isinstance(ckpt, dict):
        # 纯 state_dict（无包装）
        state_dict = ckpt
    else:
        raise ValueError(f"未知 checkpoint 格式: {type(ckpt)}")

    model.load_state_dict(state_dict)
    model.eval()

    # dummy 输入：[B, C, H, W]
    H, W = image_size
    dummy = torch.randn(1, in_channels, H, W)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=['image'],
        output_names=['logits', 'edge_prob'],   # logits=[B,2,H,W]  edge_prob=[B,1,H,W]
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes={
            'image':     {0: 'batch'},
            'logits':    {0: 'batch'},
            'edge_prob': {0: 'batch'},
        },
    )

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"[export] ONNX 导出成功：{output_path}  ({size_mb:.1f} MB)")
    return output_path


# ============================================================
# 2. ONNX Runtime 推理
# ============================================================

def infer_onnx(
    onnx_path,
    image_path,
    image_size=(256, 192),   # (H, W)
    min_confidence=0.5,
):
    """
    用 ONNX Runtime 推理单张图像。

    输入预处理：BGR→RGB，resize，(pixel/255 - mean) / std
    （与 train_bsds500.py 的 MEAN/STD 归一化一致）
    """
    import onnxruntime as ort

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session   = ort.InferenceSession(onnx_path, providers=providers)
    print(f"[infer_onnx] providers: {session.get_providers()}")

    # 读取 & 预处理（与训练一致：RGB + ImageNet 归一化）
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")
    orig_h, orig_w = bgr.shape[:2]

    H, W = image_size
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb  = cv2.resize(rgb, (W, H)).astype(np.float32) / 255.0

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb  = (rgb - MEAN) / STD                          # [H, W, 3]
    inp  = rgb.transpose(2, 0, 1)[np.newaxis]          # [1, 3, H, W]

    # 推理 —— 输出名与 export_to_onnx 中 output_names 一致
    logits, edge_prob = session.run(
        ['logits', 'edge_prob'],
        {'image': inp}
    )
    # edge_prob: [1, 1, H, W]，值域 [0, 1]
    prob = edge_prob[0, 0]                             # [H, W]

    # 二值化 + 后处理
    seg_image = (prob > 0.5).astype(np.uint8) * 255
    conf_mask = (prob >= min_confidence).astype(np.uint8) * 255
    edge_roi  = cv2.bitwise_and(seg_image, conf_mask)

    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_roi  = cv2.dilate(edge_roi, kernel, iterations=1)
    skeleton  = skeletonize(edge_roi)
    skeleton  = prune_skeleton(skeleton, max_prune=5)

    ys, xs = np.where(skeleton > 0)
    if len(ys):
        xs_orig = (xs / W * orig_w).astype(np.int32)
        ys_orig = (ys / H * orig_h).astype(np.int32)
        edges   = np.column_stack([xs_orig, ys_orig])
    else:
        edges = np.zeros((0, 2), dtype=np.int32)

    return edges, seg_image, prob


# ============================================================
# 3. OpenVINO 推理
# ============================================================

def infer_openvino(
    onnx_path,
    image_path,
    image_size=(256, 192),
    min_confidence=0.5,
    device='AUTO',
):
    """
    用 OpenVINO 直接读取 ONNX（无需手动转 IR）并推理。
    """
    import openvino as ov

    core  = ov.Core()
    model = core.read_model(onnx_path)
    cmodel = core.compile_model(model, device)
    print(f"[infer_openvino] device={device}")

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")
    orig_h, orig_w = bgr.shape[:2]

    H, W = image_size
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb  = cv2.resize(rgb, (W, H)).astype(np.float32) / 255.0
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb  = (rgb - MEAN) / STD
    inp  = rgb.transpose(2, 0, 1)[np.newaxis]

    results = cmodel({'image': inp})

    # 取 edge_prob 输出（第二个输出节点）
    out_keys = list(results.keys())
    # logits=out_keys[0], edge_prob=out_keys[1]
    edge_prob = results[out_keys[1]][0, 0]             # [H, W]

    seg_image = (edge_prob > 0.5).astype(np.uint8) * 255
    conf_mask = (edge_prob >= min_confidence).astype(np.uint8) * 255
    edge_roi  = cv2.bitwise_and(seg_image, conf_mask)

    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_roi = cv2.dilate(edge_roi, kernel, iterations=1)
    skeleton = skeletonize(edge_roi)
    skeleton = prune_skeleton(skeleton, max_prune=5)

    ys, xs = np.where(skeleton > 0)
    if len(ys):
        xs_orig = (xs / W * orig_w).astype(np.int32)
        ys_orig = (ys / H * orig_h).astype(np.int32)
        edges   = np.column_stack([xs_orig, ys_orig])
    else:
        edges = np.zeros((0, 2), dtype=np.int32)

    return edges, seg_image, edge_prob


# ============================================================
# 4. 主程序
# ============================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Export & infer edge extractor ONNX')
    parser.add_argument('--mode', choices=['export', 'infer_onnx', 'infer_openvino'],
                        default='export')
    parser.add_argument('--ckpt',   default=DEFAULT_CKPT,  help='checkpoint 路径')
    parser.add_argument('--onnx',   default=DEFAULT_ONNX,  help='ONNX 路径')
    parser.add_argument('--image',  default='',            help='测试图像路径')
    parser.add_argument('--H',      type=int, default=256, help='输入高度')
    parser.add_argument('--W',      type=int, default=192, help='输入宽度')
    parser.add_argument('--conf',   type=float, default=0.5, help='置信度阈值')
    args = parser.parse_args()

    image_size = (args.H, args.W)

    if args.mode == 'export':
        export_to_onnx(
            ckpt_path=args.ckpt,
            output_path=args.onnx,
            image_size=image_size,
        )

    elif args.mode == 'infer_onnx':
        if not args.image:
            parser.error('--image 必须指定')
        edges, seg, prob = infer_onnx(
            args.onnx, args.image,
            image_size=image_size,
            min_confidence=args.conf,
        )
        print(f"Edge points: {len(edges)}")
        print(f"Prob range : [{prob.min():.3f}, {prob.max():.3f}]")

    elif args.mode == 'infer_openvino':
        if not args.image:
            parser.error('--image 必须指定')
        edges, seg, prob = infer_openvino(
            args.onnx, args.image,
            image_size=image_size,
            min_confidence=args.conf,
        )
        print(f"Edge points: {len(edges)}")
        print(f"Prob range : [{prob.min():.3f}, {prob.max():.3f}]")
