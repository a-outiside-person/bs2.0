"""
model.py — 时序 Transformer 模型定义

架构:
  Input  (B, T, n_features)
    │
  Linear Projection  → d_model
    │
  Positional Encoding (sinusoidal)
    │
  TransformerEncoder (num_layers 层, num_heads 头)
    │
  取最后一个时间步的隐向量
    │
  MLP Decoder → horizon (15维预测输出)

用法:
    from model import TransformerForecast
    model = TransformerForecast(n_features=26, horizon=15)
    out = model(x)   # x: (B, T, n_features) → out: (B, horizon)
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """标准正弦位置编码."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerForecast(nn.Module):
    """
    时序 Transformer 预测模型.

    Args:
        n_features (int): 输入特征维度
        d_model    (int): Transformer 内部维度 (需为 num_heads 的倍数)
        num_heads  (int): 多头注意力头数
        num_layers (int): TransformerEncoder 层数
        d_ff       (int): 前馈网络隐层维度
        dropout    (float): Dropout 概率
        horizon    (int): 预测步长 (输出维度)
        lookback   (int): 输入序列长度 (用于位置编码 max_len)
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
        horizon: int = 15,
        lookback: int = 60
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除!"

        # 输入投影层
        self.input_proj = nn.Linear(n_features, d_model)

        # 位置编码
        self.pos_enc = PositionalEncoding(d_model, max_len=lookback + 10, dropout=dropout)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True   # 使用 (B, T, d_model) 格式
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

        # MLP 解码头
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, n_features)  归一化后的输入序列
        Returns:
            out: (B, horizon)  预测的未来 horizon 步的收盘价 (归一化空间)
        """
        # 特征投影: (B, T, n_features) -> (B, T, d_model)
        x = self.input_proj(x)

        # 叠加位置编码
        x = self.pos_enc(x)

        # Transformer 编码
        x = self.transformer_encoder(x)   # (B, T, d_model)

        # 取最后一个时间步
        x = x[:, -1, :]   # (B, d_model)

        # 解码为预测输出
        out = self.decoder(x)   # (B, horizon)
        return out


if __name__ == '__main__':
    # 快速验证模型尺寸
    B, T, F = 4, 60, 26
    model = TransformerForecast(n_features=F, d_model=128, num_heads=8,
                                num_layers=4, horizon=15, lookback=T)
    x = torch.randn(B, T, F)
    out = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数量: {n_params:,}")
