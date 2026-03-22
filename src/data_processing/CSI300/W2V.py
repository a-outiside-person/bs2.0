"""
使用 hfl/chinese-roberta-wwm-ext 模型提取 CSI300 股吧评论的 CLS hidden state。
将 CLS embedding (768维) 作为新列保存到原始 CSV 文件中。

运行环境: conda activate gpu_torch
运行命令: python W2V.py
"""

import os
import json
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# ======================== 配置 ========================
MODEL_NAME = "hfl/chinese-roberta-wwm-ext"
CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "datasets",
    "CSI300 Guba Comments 2015-2024.csv"
)
CSV_PATH = os.path.normpath(CSV_PATH)

BATCH_SIZE = 64        # 根据 GPU 显存调整
MAX_LENGTH = 128       # BERT 输入最大长度（评论一般较短，128 足够）
NEW_COL_NAME = "CLS_hidden"  # 新增列名

# ======================== 初始化模型 ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 使用设备: {device}")

print(f"[INFO] 加载模型: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

# ======================== 读取数据 ========================
print(f"[INFO] 读取 CSV: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"[INFO] 数据行数: {len(df)}, Contents 列空值: {df['Contents'].isnull().sum()}")

# 删除 Contents 为空的行
df = df.dropna(subset=["Contents"]).reset_index(drop=True)
print(f"[INFO] 删除空值后剩余行数: {len(df)}")
contents = df["Contents"].astype(str).tolist()

# ======================== 批量推理 ========================
print(f"[INFO] 开始提取 CLS hidden state, batch_size={BATCH_SIZE}, max_length={MAX_LENGTH}")

all_cls_vectors = []
num_batches = (len(contents) + BATCH_SIZE - 1) // BATCH_SIZE

with torch.no_grad():
    for i in tqdm(range(num_batches), desc="Extracting CLS"):
        batch_texts = contents[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        outputs = model(**encoded)
        # CLS token 是第一个 token 的隐藏状态
        cls_hidden = outputs.last_hidden_state[:, 0, :]  # (batch, 768)
        cls_hidden = cls_hidden.cpu().numpy()

        for vec in cls_hidden:
            all_cls_vectors.append(json.dumps(vec.tolist()))

# ======================== 保存结果 ========================
print(f"[INFO] 提取完成, 共 {len(all_cls_vectors)} 条向量")
df[NEW_COL_NAME] = all_cls_vectors

# 保存回原始 CSV
df.to_csv(CSV_PATH, index=False)
print(f"[INFO] 已保存到: {CSV_PATH}")
print(f"[INFO] 新增列: '{NEW_COL_NAME}' (768 维 CLS hidden state, JSON 格式)")
