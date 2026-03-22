"""
train.py — HS300 Transformer 训练脚本

运行方式 (使用 conda gpu_torch 环境):
    conda run -n gpu_torch python train.py

训练数据: 2024-01-01 之前的所有 HS300 成分股数据
模型将被保存至: src/strategies/TF_hs300/checkpoints/best_model.pth
"""

import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np

# 相对导入 (同目录)
import sys
sys.path.insert(0, os.path.dirname(__file__))
from data_loader import build_dataloaders
from model import TransformerForecast
import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 超参数配置
# ─────────────────────────────────────────────
DATA_ROOT   = r'c:\Users\21444\Desktop\code\bs2.0\data'
CKPT_DIR    = os.path.join(os.path.dirname(__file__), 'checkpoints')
os.makedirs(CKPT_DIR, exist_ok=True)

LOOKBACK    = 30
HORIZON     = 4     # 预测输出维度 [3, 5, 10, 15] 变成 4 维！
BATCH_SIZE  = 128
EPOCHS      = 50
LR          = 1e-4
WEIGHT_DECAY = 1e-3  # 加大正则化

# Transformer 超参数 (大幅削减防止死记硬背)
D_MODEL     = 32
NUM_HEADS   = 4
NUM_LAYERS  = 2
D_FF        = 64
DROPOUT     = 0.4

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[Train] 使用设备: {DEVICE}")


def weighted_mse_loss(pred, target):
    # weights: 3d(0.5), 5d(0.3), 10d(0.15), 15d(0.05)
    weights = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=pred.dtype, device=pred.device)
    # 计算按维度加权的 MSE
    squared_error = (pred - target) ** 2
    weighted_se = squared_error * weights
    # return average over batch and sum over features
    return weighted_se.sum(dim=1).mean()

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(X)
        loss = weighted_mse_loss(pred, y)
        loss.backward()
        # 梯度裁剪, 防止梯度爆炸
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            loss = weighted_mse_loss(pred, y)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    # ── 1. 加载数据 ──
    print("[Train] 正在加载数据 (首次运行可能需要数分钟)...")
    t0 = time.time()
    train_loader, test_loader, feature_cols, scaler = build_dataloaders(
        data_root=DATA_ROOT,
        lookback=LOOKBACK,
        horizon=HORIZON,
        batch_size=BATCH_SIZE,
        num_workers=0,
        verbose=True
    )
    n_features = len(feature_cols)
    print(f"[Train] 数据加载完成, 耗时 {time.time() - t0:.1f}s, 特征维度={n_features}")

    # 保存 feature_cols 和 scaler 供评估使用
    import pickle
    with open(os.path.join(CKPT_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    with open(os.path.join(CKPT_DIR, 'feature_cols.pkl'), 'wb') as f:
        pickle.dump(feature_cols, f)

    # ── 2. 初始化模型 ──
    model = TransformerForecast(
        n_features=n_features,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        d_ff=D_FF,
        dropout=DROPOUT,
        horizon=HORIZON,
        lookback=LOOKBACK
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] 模型参数量: {n_params:,}")

    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # ── 3. 检查是否存在 checkpoint ──
    CKPT_PATH = os.path.join(CKPT_DIR, 'best_model.pth')
    start_epoch = 1
    best_epoch = 0
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    if os.path.exists(CKPT_PATH):
        print(f"[Train] 发现模型 checkpoint: {CKPT_PATH}, 正在加载...")
        # map_location=DEVICE 确保在不同设备间迁移时正常加载
        checkpoint = torch.load(CKPT_PATH, map_location=DEVICE)
        
        # 加载模型和优化器权重
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        best_epoch = checkpoint['epoch']
        
        print(f"  ✅ 模型加载完成, 将从 Epoch {start_epoch} 开始训练 (之前最佳 val_loss: {best_val_loss:.6f})")
        
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print("  ✅ 学习率调度器已恢复")
        else:
            # 向后兼容：如果 checkpoint 中没存 scheduler，手动步进以同步
            for _ in range(1, start_epoch):
                scheduler.step()
            print("  ⚠️ Checkpoint 未包含 scheduler，已手动步进同步进度")
    else:
        print("[Train] 未发现 checkpoint, 从头开始训练")

    # 如果 start_epoch 已经超过 EPOCHS，提示并退出
    if start_epoch > EPOCHS:
        print(f"[Train] 当前进度 ({start_epoch-1}) 已达到或超过总 Epochs ({EPOCHS})。")
        print("  若需继续训练，请增大 train.py 中的 EPOCHS 超参数。")
        return

    # ── 4. 训练循环 ──
    print(f"\n[Train] 开始训练 (从 Epoch {start_epoch} 到 {EPOCHS})...")
    print("-" * 55)

    # Early stopping 设置
    patience = 5
    no_improve_epochs = 0

    for epoch in range(start_epoch, EPOCHS + 1):
        t_start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss   = eval_epoch(model, test_loader, criterion, DEVICE)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        elapsed = time.time() - t_start
        print(f"Epoch {epoch:3d}/{EPOCHS} | train_loss={train_loss:.6f} | "
              f"val_loss={val_loss:.6f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'n_features': n_features,
                'feature_cols': feature_cols,
                'hparams': {
                    'd_model': D_MODEL, 'num_heads': NUM_HEADS,
                    'num_layers': NUM_LAYERS, 'd_ff': D_FF,
                    'dropout': DROPOUT, 'horizon': HORIZON, 'lookback': LOOKBACK
                }
            }, CKPT_PATH)
            print(f"  ✅ 模型已保存 (best_val_loss={best_val_loss:.6f})")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"  ⚠️ 连续 {patience} 个 Epoch 验证集没有任何改善，触发 Early Stopping 提前结束训练！")
                break

    print("-" * 55)
    print(f"[Train] 训练完成! 最佳 val_loss={best_val_loss:.6f} @ Epoch {best_epoch}")
    print(f"[Train] 模型保存至: {CKPT_PATH}")

    # 保存训练历史
    import json
    with open(os.path.join(CKPT_DIR, 'train_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f"[Train] 训练历史已保存至: {CKPT_DIR}/train_history.json")


if __name__ == '__main__':
    main()
