"""
evaluate.py — HS300 Transformer 评估脚本

运行方式 (使用 conda gpu_torch 环境):
    conda run -n gpu_torch python evaluate.py

评估数据: 2024-01-01 之后的数据 (完全未参与训练)
输出:
  - 控制台: 各指标 (MSE, MAE, RMSE, 方向准确率)
  - 文件:   checkpoints/eval_results.csv  (每条样本的预测vs真实)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import build_dataloaders
from model import TransformerForecast

CKPT_DIR = os.path.join(os.path.dirname(__file__), 'checkpoints')
DATA_ROOT = r'c:\Users\21444\Desktop\code\bs2.0\data'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(ckpt_path: str) -> tuple:
    """加载检查点, 返回 (model, hparams)."""
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    hp = ckpt['hparams']
    model = TransformerForecast(
        n_features=ckpt['n_features'],
        d_model=hp['d_model'],
        num_heads=hp['num_heads'],
        num_layers=hp['num_layers'],
        d_ff=hp['d_ff'],
        dropout=0.0,        # 评估时关闭 dropout
        horizon=hp['horizon'],
        lookback=hp['lookback']
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"[Eval] 模型已加载: epoch={ckpt['epoch']}, val_loss={ckpt['val_loss']:.6f}")
    return model, hp


def inverse_close(scaled_vals: np.ndarray, scaler, close_idx: int) -> np.ndarray:
    """
    将归一化后的收盘价序列反归一化回真实价格.
    scaled_vals: (..., horizon) 只含收盘价列
    """
    n_features = scaler.scale_.shape[0]
    # 构造完整维度的 dummy 数组
    dummy = np.zeros((scaled_vals.reshape(-1).shape[0], n_features))
    dummy[:, close_idx] = scaled_vals.reshape(-1)
    inv = scaler.inverse_transform(dummy)
    return inv[:, close_idx].reshape(scaled_vals.shape)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                         y_prev: np.ndarray) -> float:
    """
    方向准确率: 预测的价格方向 (涨/跌) 与真实方向一致的比例.
    y_prev: 预测起始点之前一天的收盘价 (即 window 的最后一天)
    取第一步 (t+1) 的方向准确率.
    """
    true_dir = (y_true[:, 0] > y_prev) * 1
    pred_dir = (y_pred[:, 0] > y_prev) * 1
    return (true_dir == pred_dir).mean()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算评估指标."""
    mse  = np.mean((y_true - y_pred) ** 2)
    mae  = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(mse)
    # 相对误差 (MAPE)
    mask = np.abs(y_true) > 1e-6
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse, 'MAPE(%)': mape}


def main():
    ckpt_path = os.path.join(CKPT_DIR, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        print(f"[Eval] 未找到模型文件: {ckpt_path}")
        print("请先运行 train.py 进行训练!")
        return

    # ── 加载 scaler 和特征列 ──
    with open(os.path.join(CKPT_DIR, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(CKPT_DIR, 'feature_cols.pkl'), 'rb') as f:
        feature_cols = pickle.load(f)
    close_idx = feature_cols.index('stk_close')

    # ── 加载模型 ──
    model, hp = load_model(ckpt_path)
    lookback = hp['lookback']
    horizon  = hp['horizon']

    # ── 加载评估数据 ──
    print("[Eval] 正在加载评估数据...")
    _, test_loader, _, _ = build_dataloaders(
        data_root=DATA_ROOT,
        lookback=lookback,
        horizon=horizon,
        batch_size=256,
        num_workers=0,
        verbose=False
    )

    # ── 推理 ──
    all_pred_scaled = []
    all_true_scaled = []
    all_last_close_scaled = []   # 窗口最后一天的收盘价 (用于方向准确率)

    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(DEVICE)
            pred = model(X)
            all_pred_scaled.append(pred.cpu().numpy())
            all_true_scaled.append(y.numpy())
            # 取窗口最后一天的 close 列 (已归一化)
            all_last_close_scaled.append(X[:, -1, close_idx].cpu().numpy())

    pred_scaled = np.vstack(all_pred_scaled)    # (N, horizon)
    true_scaled = np.vstack(all_true_scaled)    # (N, horizon)
    last_close_scaled = np.concatenate(all_last_close_scaled)  # (N,)

    # ── 反归一化 ──
    pred_real = inverse_close(pred_scaled, scaler, close_idx)
    true_real = inverse_close(true_scaled, scaler, close_idx)
    last_close_real = inverse_close(last_close_scaled[:, np.newaxis], scaler, close_idx).ravel()

    # ── 计算指标 ──
    metrics = compute_metrics(true_real, pred_real)
    dir_acc = directional_accuracy(true_real, pred_real, last_close_real)

    print("\n" + "=" * 55)
    print("           评估结果 (2024-01-01 之后数据)")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print(f"  {'方向准确率':<12}: {dir_acc:.4f}  ({dir_acc*100:.2f}%)")
    print("=" * 55)

    # 各时间步指标
    print("\n各预测步长 (t+1 ~ t+15) 的 MAE (真实价格):")
    step_maes = np.mean(np.abs(true_real - pred_real), axis=0)
    for i, mae in enumerate(step_maes):
        print(f"  t+{i+1:2d}: MAE={mae:.4f}")

    # ── 保存结果 ──
    # 前 3 个预测步的真实值和预测值
    results = pd.DataFrame({
        'last_close_real': last_close_real,
        **{f'true_t+{i+1}': true_real[:, i] for i in range(min(3, horizon))},
        **{f'pred_t+{i+1}': pred_real[:, i] for i in range(min(3, horizon))},
    })
    out_path = os.path.join(CKPT_DIR, 'eval_results.csv')
    results.to_csv(out_path, index=False, float_format='%.4f')
    print(f"\n[Eval] 详细结果已保存至: {out_path}")


if __name__ == '__main__':
    main()
