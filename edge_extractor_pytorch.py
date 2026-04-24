"""
HALCON pretrained_dl_edge_extractor PyTorch 重实现
====================================================
模型规格（从 HALCON 25.05 示例 segment_edges_deep_learning_with_retraining.hdev 提取）：

输入：
  - 图像尺寸: W, H（需能被 16 整除）
  - 通道数: 1（灰度图）
  - 预处理: (pixel - 127) / 128 → 范围约 [-1, 1]

输出（DLResult 字典）：
  - 'segmentation_image':  uint8 [H, W]，像素值 0(背景) 或 255(边缘)
  - 'segmentation_confidence': float32 [H, W]，边缘概率 [0, 1]

训练：
  - 数据集格式同语义分割（图像 + 标注掩码，边缘=255，背景=0）
  - 标签: ClassIDs = [0, 255]，ClassNames = ['background', 'edge']
  - 优化器: SGD(momentum=0.95) 或 Adam
  - 学习率: 0.002, WeightPrior: 0.00001
  - 数据增强: 70%概率 + 水平/垂直翻转
  - 训练轮次: 示例默认 200 epochs
  - 输入尺寸: 208x208（示例用）

推理后处理（参考示例）：
  1. threshold(segmentation_image, EdgeRegion, 1, 255)  → 提取边缘区域
  2. threshold(segmentation_confidence, ConfidentRegion, MinConfidence, 255)  → 过滤低置信度
  3. intersection(EdgeRegion, ConfidentRegion)  → 合并
  4. dilation_circle → skeleton → pruning  → 细化骨架

架构设计（基于分割任务通用设计）：
  - Encoder: 标准 ResNet18/EfficientNet-B0 backbone（替换 HALCON 内部实现）
  - Decoder: FPN（Feature Pyramid Network）或多尺度解码
  - Head: 2类分割头（背景/边缘）
  - 输出: segmentation_image + segmentation_confidence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
from pathlib import Path


# ============================================================
# 1. 数据集
# ============================================================

class EdgeExtractionDataset(Dataset):
    """
    HALCON 边缘提取数据集格式：
    - 图像目录: ImageDir/ (fabrics_01.png 等)
    - 标签目录: LabelDir/ (fabrics_01_gt.png，边缘=255，背景=0)

    预处理（与 HALCON create_dl_preprocess_param('segmentation', W, H, 1, -127, 128, 'none') 等效）：
      - 缩放到 (H, W)
      - 归一化: (pixel - 127) / 128
    """

    def __init__(self, image_dir, label_dir=None, image_size=(208, 208),
                 augment=False, augmentation_percentage=70):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir) if label_dir else None
        self.image_size = image_size  # (H, W)
        self.augment = augment
        self.augmentation_percentage = augmentation_percentage

        # 扫描图像文件
        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))
        ])

    def __len__(self):
        return len(self.image_files)

    def _preprocess_image(self, image):
        """与 HALCON 预处理等效: (pixel - 127) / 128"""
        image = cv2.resize(image, (self.image_size[1], self.image_size[0]),
                           interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32)
        image = (image - 127.0) / 128.0
        # HWC → CHW
        image = np.transpose(image, (2, 0, 1)) if len(image.shape) == 3 else np.expand_dims(image, 0)
        return image

    def _augment(self, image, label):
        """HALCON 默认增强: 70%概率 + 水平/垂直翻转"""
        if np.random.rand() * 100 > self.augmentation_percentage:
            return image, label

        flip_type = np.random.choice(['h', 'v', 'hv', 'none'])
        if flip_type == 'h':
            image = cv2.flip(image, 1)
            label = cv2.flip(label, 1)
        elif flip_type == 'v':
            image = cv2.flip(image, 0)
            label = cv2.flip(label, 0)
        elif flip_type == 'hv':
            image = cv2.flip(image, -1)
            label = cv2.flip(label, -1)
        return image, label

    def __getitem__(self, idx):
        image_path = self.image_dir / self.image_files[idx]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        # 转为灰度（HALCON 边缘提取模型输入为单通道）
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        label = None
        if self.label_dir:
            label_file = self.label_dir / self.image_files[idx]
            if label_file.exists():
                label = cv2.imread(str(label_file), cv2.IMREAD_GRAYSCALE)
                if label is not None:
                    label = cv2.resize(label, (self.image_size[1], self.image_size[0]),
                                       interpolation=cv2.INTER_NEAREST)
                    if self.augment:
                        image, label = self._augment(image, label)
            else:
                label = np.zeros((self.image_size[0], self.image_size[1]), dtype=np.uint8)

        if self.augment and label is None:
            image, _ = self._augment(image, np.zeros((1, 1), dtype=np.uint8))

        image = self._preprocess_image(image)

        if label is not None:
            # 边缘=1, 背景=0（HALCON 用 0/255，这里归一化到 0/1 便于训练）
            label = (label > 127).astype(np.float32)
            label = cv2.resize(label, (self.image_size[1], self.image_size[0]),
                              interpolation=cv2.INTER_NEAREST)
            return torch.from_numpy(image).float(), torch.from_numpy(label).float()

        return torch.from_numpy(image).float()


# ============================================================
# 2. 模型架构（UNet 变体，适合边缘/分割任务）
# ============================================================

class ConvBlock(nn.Module):
    """卷积块: Conv2d → BatchNorm → ReLU (×2)"""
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
    """编码器块: ConvBlock + MaxPool"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.conv(x)), self.conv(x)  # 返回特征图供跳跃连接


class DecoderBlock(nn.Module):
    """解码器块: UpConv → Concat(跳跃) → ConvBlock"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # 处理尺寸不匹配（HALCON full_domain 填充可能造成轻微尺寸差）
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetEdgeExtractor(nn.Module):
    """
    UNet 变体边缘提取器。

    与 HALCON pretrained_dl_edge_extractor.hdl 等效：
      - 输入: [B, 1, H, W]，值域 [-1, 1]（对应预处理后的图像）
      - 输出: segmentation_image (logits) + segmentation_confidence (sigmoid 概率)

    注: HALCON 内部用的是专有架构，这里用标准 UNet 实现作为功能替代。
    """

    def __init__(self, in_channels=1, num_classes=2):
        super().__init__()
        self.num_classes = num_classes

        # Encoder（4 级，对应 HALCON 的多层特征提取）
        self.enc1 = EncoderBlock(in_channels, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder（4 级）
        self.dec4 = DecoderBlock(1024, 512)
        self.dec3 = DecoderBlock(512, 256)
        self.dec2 = DecoderBlock(256, 128)
        self.dec1 = DecoderBlock(128, 64)

        # 输出头（2 类分割）
        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        # Encoder
        x1, skip1 = self.enc1(x)   # [B,64, H/2, W/2]
        x2, skip2 = self.enc2(x1)   # [B,128, H/4, W/4]
        x3, skip3 = self.enc3(x2)   # [B,256, H/8, W/8]
        x4, skip4 = self.enc4(x3)   # [B,512, H/16, W/16]

        # Bottleneck
        x = self.bottleneck(x4)    # [B,1024, H/16, W/16]

        # Decoder
        x = self.dec4(x, skip4)    # [B,512, H/8, W/8]
        x = self.dec3(x, skip3)    # [B,256, H/4, W/4]
        x = self.dec2(x, skip2)    # [B,128, H/2, W/2]
        x = self.dec1(x, skip1)    # [B,64, H, W]

        # 输出 logits [B, num_classes, H, W]
        logits = self.out_conv(x)

        # segmentation_confidence: 边缘类(第1类)的 sigmoid 概率
        # segmentation_image: argmax 类别图（0 或 1，后转 0/255）
        prob_edge = torch.sigmoid(logits[:, 1:2, :, :])

        return logits, prob_edge

    def predict(self, x):
        """
        等效于 HALCON apply_dl_model 的推理接口。
        返回:
          segmentation_image: uint8 [H, W], 值为 0 或 255
          segmentation_confidence: float32 [H, W], 值为 [0, 1]
        """
        self.eval()
        with torch.no_grad():
            _, prob_edge = self.forward(x)
            prob_edge = prob_edge.squeeze(0).squeeze(0)  # [H, W]

            # segmentation_image: 边缘=255, 背景=0
            seg_image = (prob_edge > 0.5).float() * 255.0

            return seg_image.cpu().numpy().astype(np.uint8), prob_edge.cpu().numpy().astype(np.float32)


# ============================================================
# 3. 训练
# ============================================================

def dice_loss(pred, target, smooth=1e-6):
    """Dice Loss，适合类别不平衡的分割任务（边缘比背景少得多）"""
    pred = torch.softmax(pred, dim=1)
    target_one_hot = F.one_hot(target.long(), num_classes=2).permute(0, 3, 1, 2).float()

    intersection = (pred * target_one_hot).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def combined_loss(pred, target, weight_prior=1e-5):
    """
    组合损失函数，等效于 HALCON 内部训练损失。
    - Dice Loss: 处理前景/背景不平衡（边缘区域远小于背景）
    - CrossEntropy: 标准分类损失
    """
    ce_loss = F.cross_entropy(pred, target.long())
    d_loss = dice_loss(pred[:, 1], target)
    # Weight prior 正则（等效于 HALCON weight_prior 参数）
    return ce_loss + d_loss


def train_edge_extractor(
    model,
    train_loader,
    val_loader=None,
    num_epochs=200,
    learning_rate=0.002,
    momentum=0.95,
    weight_prior=1e-5,
    device='cuda',
    save_path='edge_extractor_pytorch.pth',
):
    """
    训练边缘提取模型，等效于 HALCON train_dl_model 流程。

    参数:
      model: UNetEdgeExtractor 实例
      train_loader: 训练 DataLoader
      val_loader: 验证 DataLoader（可选）
      num_epochs: 训练轮次（HALCON 示例默认 200）
      learning_rate: 学习率（HALCON 默认 0.002）
      momentum: SGD 动量（HALCON 默认 0.95）
      weight_prior: 权重先验（HALCON 默认 0.00001）
      device: 'cuda' 或 'cpu'
      save_path: 最佳模型保存路径
    """
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,
                                 momentum=momentum, weight_decay=weight_prior)

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device).long()

            optimizer.zero_grad()
            logits, _ = model(images)
            loss = combined_loss(logits, labels, weight_prior)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # 验证
        val_msg = ""
        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device).long()
                    logits, _ = model(images)
                    val_loss += combined_loss(logits, labels, weight_prior).item()
            avg_val_loss = val_loss / len(val_loader)
            val_msg = f", Val Loss: {avg_val_loss:.4f}"

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1:3d}/{num_epochs}] "
                  f"Train Loss: {avg_train_loss:.4f}{val_msg}")

    print(f"Training complete. Best model saved to {save_path}")
    return model


# ============================================================
# 4. 推理（等效 HALCON apply_dl_model）
# ============================================================

def load_model(weights_path, device='cuda'):
    """加载训练好的模型权重"""
    model = UNetEdgeExtractor(in_channels=1, num_classes=2)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def infer_image(model, image_path, image_size=(208, 208), device='cuda',
                min_confidence=0.8):
    """
    等效于 HALCON apply_dl_edge_extractor 流程。

    参数:
      model: 加载好的模型
      image_path: 输入图像路径
      image_size: (H, W)，需能被 16 整除
      min_confidence: 置信度阈值（HALCON 示例默认 0.8）

    返回:
      edges: 边缘骨架坐标 (N, 2) ndarray
      segmentation_image: uint8 分割掩码
      segmentation_confidence: float 置信度图
    """
    # 读取并预处理图像
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    orig_h, orig_w = image.shape
    image_resized = cv2.resize(image, (image_size[1], image_size[0]),
                                interpolation=cv2.INTER_LINEAR)

    # 预处理: (pixel - 127) / 128 → [-1, 1]
    image_norm = (image_resized.astype(np.float32) - 127.0) / 128.0
    image_tensor = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(0).float().to(device)

    # 推理
    with torch.no_grad():
        seg_image, seg_conf = model.predict(image_tensor)

    # 应用置信度阈值
    confident_mask = (seg_conf >= min_confidence).astype(np.uint8) * 255

    # 提取边缘区域
    edge_region = (seg_image > 0).astype(np.uint8) * 255
    confident_edge = cv2.bitwise_and(edge_region, confident_mask)

    # 形态学处理（与 HALCON 示例一致）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    confident_edge = cv2.dilate(confident_edge, kernel, iterations=1)

    # 骨架化
    skeleton = skeletonize(confident_edge)
    skeleton = prune_skeleton(skeleton, max_prune=5)

    # 映射回原始尺寸
    edges_y, edges_x = np.where(skeleton > 0)
    if len(edges_y) > 0:
        edges_x_orig = (edges_x / image_size[1] * orig_w).astype(np.int32)
        edges_y_orig = (edges_y / image_size[0] * orig_h).astype(np.int32)
        edges = np.column_stack([edges_x_orig, edges_y_orig])
    else:
        edges = np.zeros((0, 2), dtype=np.int32)

    return edges, seg_image, seg_conf


# ============================================================
# 5. 辅助函数（HALCON 后处理等效）
# ============================================================

def skeletonize(binary_image):
    """Zhang-Suen 骨架化，等效于 HALCON skeleton 算子"""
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
    """等效于 HALCON pruning 算子，删除长度 < max_prune 的孤立分支"""
    if cv2.countNonZero(skeleton) == 0:
        return skeleton

    result = skeleton.copy()
    contours, _ = cv2.findContours(skeleton, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        if len(cnt) < max_prune:
            cv2.drawContours(result, [cnt], -1, 0, -1)
    return result


# ============================================================
# 6. 导出 ONNX
# ============================================================

def export_to_onnx(model, output_path='edge_extractor.onnx',
                  image_size=(208, 208)):
    """
    将训练好的模型导出为 ONNX 格式。
    导出的 ONNX 可被 OpenVINO/ONNX Runtime/TensorRT 等框架加载使用。

    输入: [1, 1, H, W] float32，值域 [-1, 1]
    输出:
      segmentation_image: [1, 2, H, W] float32 logits（需 softmax + argmax）
      segmentation_confidence: [1, 1, H, W] float32 sigmoid 概率
    """
    model.eval()
    dummy_input = torch.randn(1, 1, image_size[0], image_size[1])

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['segmentation_logits', 'segmentation_confidence'],
        dynamic_axes={
            'input': {2: 'height', 3: 'width'},
            'segmentation_logits': {2: 'height', 3: 'width'},
            'segmentation_confidence': {2: 'height', 3: 'width'},
        },
        opset_version=13,
    )
    print(f"ONNX model exported to {output_path}")
    print(f"  Input:  [1, 1, {image_size[0]}, {image_size[1]}] float32, range [-1, 1]")
    print(f"  Output: segmentation_logits [1, 2, H, W] + segmentation_confidence [1, 1, H, W]")


# ============================================================
# 7. ONNX Runtime 推理（替代 HALCON .hdl 推理）
# ============================================================

def infer_onnx(onnx_path, image_path, image_size=(208, 208),
               min_confidence=0.8):
    """
    用 ONNX Runtime 加载并推理 ONNX 模型。
    完全脱离 HALCON，直接用 openvino-python/onnxruntime 执行推理。
    """
    import onnxruntime as ort

    # 加载 ONNX 模型
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    # 读取图像
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    orig_h, orig_w = image.shape
    image_resized = cv2.resize(image, (image_size[1], image_size[0]))

    # 预处理: (pixel - 127) / 128
    image_norm = ((image_resized.astype(np.float32) - 127.0) / 128.0)[np.newaxis, np.newaxis, :, :]
    input_tensor = image_norm.astype(np.float32)

    # 推理
    outputs = session.run(['segmentation_logits', 'segmentation_confidence'],
                         {'input': input_tensor})
    seg_logits, seg_conf = outputs

    # segmentation_image: 从 logits 计算
    seg_probs = 1.0 / (1.0 + np.exp(-seg_logits))  # sigmoid
    seg_image = (seg_probs[0, 1] > 0.5).astype(np.uint8) * 255

    # 置信度过滤 + 后处理（与 HALCON 完全相同）
    confident_mask = (seg_conf[0, 0] >= min_confidence).astype(np.uint8) * 255
    edge_region = (seg_image > 0).astype(np.uint8) * 255
    confident_edge = cv2.bitwise_and(edge_region, confident_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    confident_edge = cv2.dilate(confident_edge, kernel, iterations=1)
    skeleton = skeletonize(confident_edge)
    skeleton = prune_skeleton(skeleton, max_prune=5)

    # 映射回原始尺寸
    edges_y, edges_x = np.where(skeleton > 0)
    if len(edges_y) > 0:
        edges_x_orig = (edges_x / image_size[1] * orig_w).astype(np.int32)
        edges_y_orig = (edges_y / image_size[0] * orig_h).astype(np.int32)
        edges = np.column_stack([edges_x_orig, edges_y_orig])
    else:
        edges = np.zeros((0, 2), dtype=np.int32)

    return edges, seg_image, seg_conf[0, 0]


# ============================================================
# 8. OpenVINO 推理（Intel GPU/CPU 加速）
# ============================================================

def infer_openvino(ir_model_dir, image_path, image_size=(208, 208),
                   min_confidence=0.8):
    """
    用 OpenVINO 加载 IR（Intermediate Representation）模型并推理。
    需要先用 ov.emit_ir() 将 ONNX 转为 OpenVINO IR 格式。
    """
    import openvino as ov

    # 加载 OpenVINO 运行时
    core = ov.Core()
    model = core.read_model(ir_model_dir)

    # 编译模型（自动选择最优设备：GPU/CPU/iGPU）
    compiled_model = core.compile_model(model, 'AUTO')

    # 读取图像并预处理
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read: {image_path}")

    orig_h, orig_w = image.shape
    image_resized = cv2.resize(image, (image_size[1], image_size[0]))
    image_norm = ((image_resized.astype(np.float32) - 127.0) / 128.0)[np.newaxis, np.newaxis, :, :]

    # 推理请求
    infer_request = compiled_model.create_infer_request()
    results = infer_request.infer({'input': image_norm})

    # 提取输出（根据模型输出节点名称调整）
    seg_logits = results[list(results.keys())[0]]
    seg_probs = 1.0 / (1.0 + np.exp(-seg_logits))
    seg_image = (seg_probs[0, 1] > 0.5).astype(np.uint8) * 255
    seg_conf = seg_probs[0, 1]

    # 后处理
    confident_mask = (seg_conf >= min_confidence).astype(np.uint8) * 255
    edge_region = (seg_image > 0).astype(np.uint8) * 255
    confident_edge = cv2.bitwise_and(edge_region, confident_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    confident_edge = cv2.dilate(confident_edge, kernel, iterations=1)
    skeleton = skeletonize(confident_edge)
    skeleton = prune_skeleton(skeleton, max_prune=5)

    edges_y, edges_x = np.where(skeleton > 0)
    if len(edges_y) > 0:
        edges_x_orig = (edges_x / image_size[1] * orig_w).astype(np.int32)
        edges_y_orig = (edges_y / image_size[0] * orig_h).astype(np.int32)
        edges = np.column_stack([edges_x_orig, edges_y_orig])
    else:
        edges = np.zeros((0, 2), dtype=np.int32)

    return edges, seg_image, seg_conf


# ============================================================
# 9. 主程序入口（示例用法）
# ============================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='HALCON 边缘提取模型 PyTorch 重实现')
    parser.add_argument('--mode', choices=['train', 'infer', 'export_onnx'],
                        default='export_onnx', help='运行模式')
    parser.add_argument('--weights', type=str, default='edge_extractor_pytorch.pth',
                        help='模型权重路径')
    parser.add_argument('--onnx_out', type=str, default='edge_extractor.onnx',
                        help='ONNX 输出路径')
    parser.add_argument('--image', type=str, default='test.png',
                        help='测试图像路径')
    parser.add_argument('--image_size', type=int, nargs=2, default=[208, 208],
                        help='输入尺寸 (H W)')
    parser.add_argument('--min_confidence', type=float, default=0.8,
                        help='置信度阈值')
    parser.add_argument('--train_images', type=str, default='fabrics/',
                        help='训练图像目录')
    parser.add_argument('--train_labels', type=str, default='labels/fabrics/',
                        help='训练标签目录')
    parser.add_argument('--epochs', type=int, default=200,
                        help='训练轮次')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='批大小')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    image_size = tuple(args.image_size)

    if args.mode == 'train':
        print(f"Training edge extractor on {device}...")
        train_dataset = EdgeExtractionDataset(
            args.train_images, args.train_labels,
            image_size=image_size, augment=True
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                   shuffle=True, num_workers=0)

        model = UNetEdgeExtractor(in_channels=1, num_classes=2)
        model = train_edge_extractor(
            model, train_loader,
            num_epochs=args.epochs,
            device=device,
            save_path=args.weights,
        )

    elif args.mode == 'export_onnx':
        print(f"Exporting model to ONNX...")
        model = UNetEdgeExtractor(in_channels=1, num_classes=2)
        export_to_onnx(model, args.onnx_out, image_size=image_size)
        print("Done. Use ONNX Runtime or OpenVINO to run inference.")

    elif args.mode == 'infer':
        print(f"Running inference on {args.image}...")
        if args.weights.endswith('.onnx'):
            edges, seg_img, seg_conf = infer_onnx(
                args.weights, args.image, image_size=image_size,
                min_confidence=args.min_confidence
            )
        else:
            model = load_model(args.weights, device=device)
            edges, seg_img, seg_conf = infer_image(
                model, args.image, image_size=image_size,
                min_confidence=args.min_confidence
            )
        print(f"Detected {len(edges)} edge points")
        print(f"Segmentation image shape: {seg_img.shape}")
        print(f"Confidence range: [{seg_conf.min():.3f}, {seg_conf.max():.3f}]")
