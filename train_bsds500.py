"""
BSDS500 边缘提取训练脚本
========================
数据集: Berkeley BSDS500 (500张图像 + 人类标注边缘)
- 训练: 200 张 (有 GT)
- 验证: 100 张 (有 GT)
- 测试: 200 张 (有 GT)

预处理: (pixel - [104, 117, 123]) / 255 (BSDS RGB均值)
图像尺寸: 256x192 (原图约321x481，保持宽高比resize)
模型: UNetEdgeExtractor (~2M params)
损失: 加权 CE (edge_weight=8) + 0.5 * Dice
优化器: SGD(momentum=0.9, lr=0.005)
训练: 100 epochs, batch_size=8, GPU约占用 2.3GB VRAM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
import time
import json
from pathlib import Path
import scipy.io as sio

# ============================================================
# 1. 配置
# ============================================================

IMG_DIR = r'C:\Users\23501\.qclaw\workspace\halcon\projects\dl_edge_extractor\datasets\BSR\BSDS500\data\images'
GT_DIR  = r'C:\Users\23501\.qclaw\workspace\halcon\projects\dl_edge_extractor\datasets\bsds500_edges'
OUT_DIR = r'C:\Users\23501\.qclaw\workspace\bsds500_output'

# BSDS RGB均值 (ImageNet风格，但不严格对应)
IMG_MEAN = np.array([104.0, 117.0, 123.0], dtype=np.float32)
IMG_SIZE = (192, 256)  # (H, W)，能被 16 整除
DEVICE   = 'cuda'
BATCH    = 2
EPOCHS   = 70
LR       = 0.01
MOMENTUM = 0.9
WD       = 1e-4
SAVE_EVERY = 1

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 2. BSDS500 数据集
# ============================================================

class BSDS500Dataset(Dataset):
    """
    BSDS500 加载器。
    图像: JPG RGB → 转灰度后 (pixel - 127)/128 或直接 RGB 标准化
    GT:    _edge.png，0=背景, 255=边缘
    """

    def __init__(self, subset='train', image_size=(192, 256),
                 augment=True, aug_pct=70):
        self.img_dir  = Path(IMG_DIR) / subset
        self.gt_dir  = Path(GT_DIR)  / subset
        self.H, self.W = image_size
        self.augment = augment
        self.aug_pct = aug_pct

        # 扫描 JPG 图像
        self.images = sorted([
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith('.jpg')
        ])
        # 对应的 GT 文件（key = base name，如 '100075_edge'）
        self.gt_map = {os.path.splitext(f)[0]: f
                       for f in os.listdir(self.gt_dir)
                       if f.endswith('.png')}

        # 配对检查（图像 base 如 '100075' 对应 GT key '100075_edge'）
        paired = sum(1 for img_f in self.images
                     if os.path.splitext(img_f)[0] + '_edge' in self.gt_map)
        print(f"  BSDS500 {subset}: {len(self.images)} images, {paired} paired")

    def __len__(self):
        return len(self.images)

    def _preprocess(self, image):
        """
        RGB 图像预处理: 归一化到 [-1, 1]
        等效 HALCON: (pixel - mean) / 128
        """
        image = cv2.resize(image, (self.W, self.H),
                          interpolation=cv2.INTER_LINEAR)
        image = image.astype(np.float32)
        # RGB → BGR (cv2 reads as BGR) then normalize per channel
        image = image[:, :, ::-1]  # BGR → RGB
        image = (image - IMG_MEAN) / 128.0
        # HWC → CHW
        image = np.transpose(image, (2, 0, 1))
        return image

    def _augment(self, image, label):
        """水平/垂直翻转 + 随机亮度对比度"""
        if np.random.rand() * 100 > self.aug_pct:
            return image, label
        flip = np.random.choice([0, 1, -1])
        if flip != 0:
            image = cv2.flip(image, flip)
            label = cv2.flip(label, flip)
        # 随机亮度/对比度
        if np.random.rand() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)
            beta  = np.random.uniform(-10, 10)
            image = np.clip(image * alpha + beta, 0, 255)
        return image, label

    def __getitem__(self, idx):
        img_file = self.images[idx]
        base     = os.path.splitext(img_file)[0]

        # 读取 RGB 图像
        img = cv2.imread(str(self.img_dir / img_file))
        if img is None:
            raise FileNotFoundError(f"Cannot read: {self.img_dir / img_file}")

        # 读取 GT 边缘掩码
        gt_file = self.gt_map.get(base + '_edge')
        if gt_file:
            gt = cv2.imread(str(self.gt_dir / gt_file), cv2.IMREAD_GRAYSCALE)
            if gt is not None:
                gt = cv2.resize(gt, (self.W, self.H),
                               interpolation=cv2.INTER_NEAREST)
                # 255(边缘) → 1, 0(背景) → 0
                gt = ((gt > 127).astype(np.float32))
                gt = gt[np.newaxis, :, :]  # [1, H, W]
            else:
                gt = np.zeros((1, self.H, self.W), dtype=np.float32)
        else:
            gt = np.zeros((1, self.H, self.W), dtype=np.float32)

        if self.augment and gt.sum() > 0:
            img, gt = self._augment(img, gt)

        img = self._preprocess(img)
        return torch.from_numpy(img).float(), torch.from_numpy(gt).float()


# ============================================================
# 3. UNet 模型 (轻量版, ~2M params)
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
        pooled = self.pool(self.conv(x))
        return pooled, self.conv(x)  # (下采样特征, 跳跃特征)

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:],
                             mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNetEdgeExtractor(nn.Module):
    """
    轻量级 UNet (3级编码器, ~2M params)。
    输入: [B,3,H,W] RGB float32, range [-1,1]
    输出: logits[B,2,H,W] + prob_edge[B,1,H,W] (sigmoid)
    """
    def __init__(self, in_channels=3, num_classes=2):
        super().__init__()
        # Encoder (3级)
        self.enc1 = EncoderBlock(in_channels, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        # Bottleneck
        self.bottleneck = ConvBlock(256, 512)
        # Decoder
        self.dec3 = DecoderBlock(512, 256)
        self.dec2 = DecoderBlock(256, 128)
        self.dec1 = DecoderBlock(128, 64)
        # 输出
        self.out_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        _, s1 = self.enc1(x)   # [B,64, H/2, W/2]
        _, s2 = self.enc2(s1)  # [B,128, H/4, W/4]
        _, s3 = self.enc3(s2)  # [B,256, H/8, W/8]
        x = self.bottleneck(s3)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        logits   = self.out_conv(x)
        prob_edge = torch.sigmoid(logits[:, 1:2, :, :])
        return logits, prob_edge


# ============================================================
# 4. 损失函数
# ============================================================

def dice_loss(pred_prob, target, smooth=1e-6):
    """Dice Loss for binary edge segmentation."""
    pred_prob = torch.sigmoid(pred_prob) if pred_prob.min() < 0 else pred_prob
    intersection = (pred_prob * target).sum(dim=(2, 3))
    union = pred_prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()

def combined_loss(logits, target, edge_weight=8.0):
    """
    加权 CE + Dice 组合损失。
    edge_weight=8: BSDS 边缘占 ~6%，够用
    """
    target_ce = target.squeeze(1).long()  # [B,H,W]
    weight = torch.tensor([1.0, edge_weight], device=logits.device)
    ce = F.cross_entropy(logits, target_ce, weight=weight)
    d  = dice_loss(logits[:, 1:, :, :], target)
    return ce + 0.5 * d


# ============================================================
# 5. 指标
# ============================================================

def compute_metrics(pred_prob, target, threshold=0.5):
    """
    计算边缘分割指标 (relaxed threshold for edge detection).
    pred_prob: sigmoid [B,1,H,W] or [H,W]
    target:    binary [B,1,H,W] or [H,W]
    """
    if pred_prob.dim() == 4:
        pred_prob = pred_prob.squeeze(0).squeeze(0)
    if target.dim() == 4:
        target = target.squeeze(0).squeeze(0)
    pred_prob = pred_prob.cpu()
    target    = target.cpu()

    # 尝试多个阈值，找最优 F1
    best_f1 = 0
    best_thr = 0.5
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        pred_bin = (pred_prob > thr).float()
        target_f = target.float()
        tp = (pred_bin * target_f).sum().item()
        fp = (pred_bin * (1 - target_f)).sum().item()
        fn = ((1 - pred_bin) * target_f).sum().item()
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    # 固定阈值 0.5 的指标
    pred_bin = (pred_prob > 0.5).float()
    target_f = target.float()
    tp = (pred_bin * target_f).sum().item()
    fp = (pred_bin * (1 - target_f)).sum().item()
    fn = ((1 - pred_bin) * target_f).sum().item()
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1_05     = 2 * precision * recall / (precision + recall + 1e-8)
    iou       = tp / (tp + fp + fn + 1e-8)

    return {
        'f1_best':   best_f1,
        'thr_best': best_thr,
        'f1_05':    f1_05,
        'iou':      iou,
        'precision': precision,
        'recall':   recall,
    }


# ============================================================
# 6. 可视化
# ============================================================

def save_visualization(model, dataset, device, save_dir, num=4):
    """保存推理可视化：原图 + GT边缘 + 预测边缘"""
    import matplotlib.pyplot as plt

    model.eval()
    out_path = Path(save_dir) / 'vis'
    out_path.mkdir(exist_ok=True)

    fig, axes = plt.subplots(num, 4, figsize=(16, 4 * num))
    if num == 1:
        axes = axes.reshape(1, -1)

    for i in range(min(num, len(dataset))):
        img_t, gt_t = dataset[i]
        H, W = dataset.H, dataset.W

        with torch.no_grad():
            logits, prob = model(img_t.unsqueeze(0).to(device))
            prob = prob.squeeze().cpu().numpy()

        # 原图 (反归一化)
        img_rgb = (img_t.numpy().transpose(1, 2, 0) * 128 + IMG_MEAN).clip(0, 255).astype(np.uint8)
        img_rgb = img_rgb[:, :, ::-1]  # RGB → BGR for display

        # GT
        gt_disp = (gt_t.squeeze().numpy() * 255).astype(np.uint8)

        # 预测 (threshold 0.5)
        pred_disp = (prob > 0.5).astype(np.uint8) * 255

        # 预测 + GT overlay
        overlay = img_rgb.copy()
        edges_overlay = np.stack([pred_disp * 0, pred_disp, gt_disp * 0], axis=-1)
        overlay = np.where(edges_overlay > 0, edges_overlay, img_rgb // 2 + 64)

        axes[i, 0].imshow(img_rgb)
        axes[i, 0].set_title(f'Input: {dataset.images[i]}')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(gt_disp, cmap='gray')
        axes[i, 1].set_title('GT Edge')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(pred_disp, cmap='gray')
        axes[i, 2].set_title('Pred (thr=0.5)')
        axes[i, 2].axis('off')

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title('Overlay (green=pred, blue=GT)')
        axes[i, 3].axis('off')

    plt.tight_layout()
    out_file = out_path / f'edges_epoch_{time.strftime("%H%M%S")}.png'
    plt.savefig(out_file, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Visualization saved to {out_file}")


# ============================================================
# 7. 训练主循环
# ============================================================

def train():
    print("=" * 60)
    print("BSDS500 Edge Extractor Training")
    print("=" * 60)
    print(f"  Device:      {DEVICE}")
    print(f"  Epochs:      {EPOCHS}")
    print(f"  Batch size: {BATCH}")
    print(f"  LR:          {LR}")
    print(f"  Momentum:    {MOMENTUM}")
    print(f"  Image size: {IMG_SIZE[1]}x{IMG_SIZE[0]}")
    print(f"  Output:     {OUT_DIR}")
    print("=" * 60)

    train_ds = BSDS500Dataset('train', IMG_SIZE, augment=True)
    val_ds   = BSDS500Dataset('val',   IMG_SIZE, augment=False)
    test_ds  = BSDS500Dataset('test',  IMG_SIZE, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                               num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False,
                               num_workers=0, pin_memory=True)

    model = UNetEdgeExtractor(in_channels=3, num_classes=2).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {total_params:,}")

    optimizer = torch.optim.SGD(model.parameters(), lr=LR,
                                 momentum=MOMENTUM, weight_decay=WD,
                                 nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler    = torch.amp.GradScaler('cuda')

    best_f1 = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_f1': [], 'val_iou': [],
                'val_f1_best': [], 'lr': []}

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        # --- 训练 ---
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs   = imgs.to(DEVICE)
            labels = labels.to(DEVICE).long()

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                logits, _ = model(imgs)
                loss = combined_loss(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # --- 验证 ---
        model.eval()
        val_loss = 0.0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs   = imgs.to(DEVICE)
                labels = labels.to(DEVICE).long()
                with torch.amp.autocast('cuda'):
                    logits, prob = model(imgs)
                    vloss = combined_loss(logits, labels)
                val_loss += vloss.item()
                all_preds.append(prob.cpu())
                all_targets.append(labels.float().cpu())

        avg_val_loss = val_loss / len(val_loader)
        all_preds   = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        metrics = compute_metrics(all_preds, all_targets)

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_f1'].append(metrics['f1_05'])
        history['val_iou'].append(metrics['iou'])
        history['val_f1_best'].append(metrics['f1_best'])
        history['lr'].append(current_lr)

        is_best = metrics['f1_best'] > best_f1
        if is_best:
            best_f1 = metrics['f1_best']
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'f1_best': metrics['f1_best'],
                'iou':    metrics['iou'],
            }, os.path.join(OUT_DIR, 'best_model.pth'))

        elapsed = time.time() - epoch_start

        # 每 5 轮或最佳时打印
        if epoch % 5 == 0 or is_best:
            marker = " <-- BEST" if is_best else ""
            print(f"Epoch {epoch:3d}/{EPOCHS} | "
                  f"train={avg_train_loss:.4f} | val={avg_val_loss:.4f} | "
                  f"F1_0.5={metrics['f1_05']:.4f} | "
                  f"F1_best={metrics['f1_best']:.4f}(thr={metrics['thr_best']:.2f}) | "
                  f"IoU={metrics['iou']:.4f} | "
                  f"lr={current_lr:.6f}{marker} | "
                  f"{elapsed:.1f}s")

        # 每 SAVE_EVERY 轮保存 checkpoint
        if epoch % SAVE_EVERY == 0:
            ckpt = os.path.join(OUT_DIR, f'checkpoint_epoch_{epoch:03d}.pth')
            torch.save({'model_state_dict': model.state_dict(),
                        'epoch': epoch,
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict':  scheduler.state_dict()},
                       ckpt)

        # 每 20 轮可视化
        if epoch % 20 == 0:
            print(f"  Generating visualization...")
            save_visualization(model, val_ds, DEVICE, OUT_DIR, num=3)

    # 保存历史
    with open(os.path.join(OUT_DIR, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete! Best F1: {best_f1:.4f}")
    print(f"Model: {OUT_DIR}/best_model.pth")
    print(f"History: {OUT_DIR}/history.json")

    # 最终可视化
    print("\nFinal visualization...")
    if os.path.exists(os.path.join(OUT_DIR, 'best_model.pth')):
        ckpt = torch.load(os.path.join(OUT_DIR, 'best_model.pth'))
        model.load_state_dict(ckpt['model_state_dict'])
    save_visualization(model, test_ds, DEVICE, OUT_DIR, num=5)

    return model, history


if __name__ == '__main__':
    train()
