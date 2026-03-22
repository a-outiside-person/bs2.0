"""
data_loader.py — HS300 Transformer 数据流水线

特征来源:
  1. stock_history_qfq/  -> 开盘, 收盘, 最高, 最低, 成交量, 成交额, 振幅, 涨跌幅  (8维)
  2. stock_index/sh000300.csv -> hs300_开盘, hs300_收盘, hs300_最高, hs300_最低, hs300_成交量 (5维)
  3. stock_fundamentals/  -> EPSJB, BPS, TOTALOPERATEREVE, PARENTNETPROFIT,
                            ROE_DILUTED, TOTALOPERATEREVETETZ  (6维, 季度→日 ffill)
  4. macro_economy/china/ -> cpi, m2, pmi, ppi, bond_yield_1y, bond_yield_10y  (6维, 月→日 ffill)
                            gdp (季度→日 ffill, 1维)
合计: 8 + 5 + 6 + 7 = 26 维输入特征

标签: 未来 15 个交易日的收盘价  (15维, 使用原始前复权收盘价, 归一化后预测)

训练集: 日期 < 2024-01-01
评估集: 日期 >= 2024-01-01

使用方法:
    from data_loader import build_dataloaders
    train_loader, test_loader, scaler_info = build_dataloaders(
        data_root='c:/Users/21444/Desktop/code/bs2.0/data',
        lookback=60,
        horizon=15,
        batch_size=64
    )
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 路径常量
# ─────────────────────────────────────────────
DATA_ROOT = r'c:\Users\21444\Desktop\code\bs2.0\data'
STOCK_INFO_PATH = os.path.join(DATA_ROOT, 'stock_info', 'all_stocks.csv')
QFQ_DIR = os.path.join(DATA_ROOT, 'stock_history_qfq')
INDEX_PATH = os.path.join(DATA_ROOT, 'stock_index', 'sh000300.csv')
FUND_DIR = os.path.join(DATA_ROOT, 'stock_fundamentals')
MACRO_DIR = os.path.join(DATA_ROOT, 'macro_economy', 'china')

TRAIN_END = '2023-12-31'
TEST_START = '2024-01-01'
LOOKBACK = 60   # 回望窗口: 60个交易日
HORIZON = 15    # 预测步长: 15个交易日


# ─────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────

def _load_hs300_info():
    """从 all_stocks.csv 中读取代码及行业 One-Hot DataFrame."""
    info = pd.read_csv(STOCK_INFO_PATH, dtype={'股票代码': str})
    hs300_df = info[info['is_hs300'] == 1].copy()
    codes = hs300_df['股票代码'].tolist()
    
    # 行业 One-Hot 编码
    industry_dummies = pd.get_dummies(hs300_df['行业'], prefix='ind', dtype=float)
    industry_df = pd.concat([hs300_df[['股票代码']], industry_dummies], axis=1).set_index('股票代码')
    
    return codes, industry_df


def _load_index_features() -> pd.DataFrame:
    """加载沪深300指数日线, 列名加前缀 idx_."""
    df = pd.read_csv(INDEX_PATH, parse_dates=['日期'])
    df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
    df = df.dropna(subset=['日期'])
    df = df.rename(columns={
        '开盘': 'idx_open', '最高': 'idx_high', '最低': 'idx_low',
        '收盘': 'idx_close', '成交量': 'idx_volume'
    })
    df = df[['日期', 'idx_open', 'idx_high', 'idx_low', 'idx_close', 'idx_volume']]
    df = df.sort_values('日期').set_index('日期')
    df = df[~df.index.duplicated(keep='last')]
    # 转换为按日收益率/变化率
    df = df.pct_change()
    return df


def _parse_chinese_date(s: str) -> pd.Timestamp:
    """
    解析中文日期格式，例如:
      '2025年01月份'  -> 2025-01-01
      '2025年第1季度' -> 2025-01-01  (取该季度第一个月)
      '2025年第1-4季度' -> 2025-01-01
    """
    import re
    s = str(s).strip()
    # 匹配 '2025年01月份' 或 '2025年1月份'
    m = re.match(r'(\d{4})年(\d{1,2})月', s)
    if m:
        return pd.Timestamp(int(m.group(1)), int(m.group(2)), 1)
    # 匹配 '2025年第1季度' 或 '2025年第1-4季度'
    m = re.match(r'(\d{4})年第(\d)', s)
    if m:
        quarter_month = {1: 1, 2: 4, 3: 7, 4: 10}
        return pd.Timestamp(int(m.group(1)), quarter_month.get(int(m.group(2)), 1), 1)
    return pd.NaT


def _load_macro_features() -> pd.DataFrame:
    """
    加载宏观经济数据并合并到日频 (各文件格式不同，逐一解析).

    文件格式:
      cpi.csv / ppi.csv : 商品, 日期, 今值, 预测值, 前值  (日期为 YYYY-MM-DD)
      gdp.csv           : 季度, 国内生产总值-绝对值, ...  (季度为中文如 '2025年第1-4季度')
      m2.csv            : 月份, 货币和准货币(M2)-数量(亿元), ...  (月份为中文如 '2025年01月份')
      pmi.csv           : 月份, 制造业-指数, ...           (月份同上)
      bond_yield.csv    : 曲线名称, 日期, 3月, 6月, 1年, 3年, 5年, 7年, 10年, 30年
    """
    dfs = []

    # ── CPI / PPI ── 格式: 商品, 日期, 今值, 预测值, 前值
    for fname, out_col in [('cpi.csv', 'macro_cpi'), ('ppi.csv', 'macro_ppi')]:
        fpath = os.path.join(MACRO_DIR, fname)
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
        df = df[['日期', '今值']].rename(columns={'今值': out_col})
        df = df.dropna(subset=['日期']).sort_values('日期')
        df[out_col] = pd.to_numeric(df[out_col], errors='coerce')
        df = df.set_index('日期')
        df = df[~df.index.duplicated(keep='last')]
        dfs.append(df)

    # ── GDP ── 格式: 季度(中文), 国内生产总值-绝对值, 国内生产总值-同比增长, ...
    gdp_path = os.path.join(MACRO_DIR, 'gdp.csv')
    if os.path.exists(gdp_path):
        df = pd.read_csv(gdp_path)
        date_col = df.columns[0]          # '季度'
        yoy_col  = df.columns[2]          # '国内生产总值-同比增长'
        df['日期'] = df[date_col].apply(_parse_chinese_date)
        # 仅取 '第X季度' (单季) 行
        mask = df[date_col].str.contains(r'第\d季度$', na=False, regex=True)
        df = df[mask].copy()
        df = df[['日期', yoy_col]].rename(columns={yoy_col: 'macro_gdp_yoy'})
        df = df.dropna(subset=['日期']).sort_values('日期')
        df['macro_gdp_yoy'] = pd.to_numeric(df['macro_gdp_yoy'], errors='coerce')
        df = df.set_index('日期')
        df = df[~df.index.duplicated(keep='last')]
        dfs.append(df)

    # ── M2 ── 格式: 月份(中文), 货币和准货币(M2)-数量(亿元), ...-同比增长, ...
    m2_path = os.path.join(MACRO_DIR, 'm2.csv')
    if os.path.exists(m2_path):
        df = pd.read_csv(m2_path)
        date_col = df.columns[0]   # '月份'
        m2_yoy   = df.columns[2]   # '货币和准货币(M2)-同比增长'
        df['日期'] = df[date_col].apply(_parse_chinese_date)
        df = df[['日期', m2_yoy]].rename(columns={m2_yoy: 'macro_m2_yoy'})
        df = df.dropna(subset=['日期']).sort_values('日期')
        df['macro_m2_yoy'] = pd.to_numeric(df['macro_m2_yoy'], errors='coerce')
        df = df.set_index('日期')
        df = df[~df.index.duplicated(keep='last')]
        dfs.append(df)

    # ── PMI ── 格式: 月份(中文), 制造业-指数, 制造业-同比增长, 非制造业-指数, ...
    pmi_path = os.path.join(MACRO_DIR, 'pmi.csv')
    if os.path.exists(pmi_path):
        df = pd.read_csv(pmi_path)
        date_col   = df.columns[0]   # '月份'
        mfg_col    = df.columns[1]   # '制造业-指数'
        svc_col    = df.columns[3]   # '非制造业-指数'
        df['日期'] = df[date_col].apply(_parse_chinese_date)
        df = df[['日期', mfg_col, svc_col]].rename(columns={
            mfg_col: 'macro_pmi_mfg', svc_col: 'macro_pmi_svc'})
        df = df.dropna(subset=['日期']).sort_values('日期')
        for c in ['macro_pmi_mfg', 'macro_pmi_svc']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.set_index('日期')
        df = df[~df.index.duplicated(keep='last')]
        dfs.append(df)

    # ── Bond Yield ── 格式: 曲线名称, 日期, 3月, 6月, 1年, 3年, 5年, 7年, 10年, 30年
    by_path = os.path.join(MACRO_DIR, 'bond_yield.csv')
    if os.path.exists(by_path):
        df = pd.read_csv(by_path)
        df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
        # 取 '1年' 和 '10年'
        cols_to_take = {}
        if '1年' in df.columns:
            cols_to_take['1年'] = 'macro_bond1y'
        if '10年' in df.columns:
            cols_to_take['10年'] = 'macro_bond10y'
        if cols_to_take:
            src_cols = list(cols_to_take.keys())
            df = df[['日期'] + src_cols].rename(columns=cols_to_take)
            df = df.dropna(subset=['日期']).sort_values('日期')
            for c in cols_to_take.values():
                df[c] = pd.to_numeric(df[c], errors='coerce')
            df = df.set_index('日期')
            df = df[~df.index.duplicated(keep='last')]
            dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    # 合并到统一日期索引
    macro = pd.concat(dfs, axis=1, join='outer')
    macro = macro.sort_index()
    return macro


def _load_fundamentals(stock_code: str) -> pd.DataFrame:
    """加载单股财务季报, 返回日期索引 DataFrame, 字段加前缀 fin_."""
    fpath = os.path.join(FUND_DIR, f'{stock_code}.csv')
    if not os.path.exists(fpath):
        return pd.DataFrame()
    df = pd.read_csv(fpath)
    fin_cols = ['REPORT_DATE', 'EPSJB', 'BPS', 'TOTALOPERATEREVE',
                'PARENTNETPROFIT', 'ROE_DILUTED', 'TOTALOPERATEREVETETZ']
    available = [c for c in fin_cols if c in df.columns]
    df = df[available].copy()
    df['REPORT_DATE'] = pd.to_datetime(df['REPORT_DATE'], errors='coerce')
    df = df.dropna(subset=['REPORT_DATE']).sort_values('REPORT_DATE')
    # 修复未来函数：假设季报在期末后45天发布
    df['REPORT_DATE'] = df['REPORT_DATE'] + pd.Timedelta(days=45)
    rename_map = {c: f'fin_{c.lower()}' for c in available if c != 'REPORT_DATE'}
    df = df.rename(columns={**rename_map, 'REPORT_DATE': '日期'})
    for c in df.columns:
        if c != '日期':
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.set_index('日期')
    df = df[~df.index.duplicated(keep='last')]
    return df


def _build_stock_df(stock_code: str, index_df: pd.DataFrame,
                    macro_df: pd.DataFrame, industry_row: pd.Series = None) -> pd.DataFrame:
    """
    为单只股票构建完整特征 DataFrame.
    返回 DatetimeIndex, 列为所有特征
    """
    qfq_path = os.path.join(QFQ_DIR, f'{stock_code}.csv')
    if not os.path.exists(qfq_path):
        return pd.DataFrame()

    # ── 1. 股票日线 ──
    stock = pd.read_csv(qfq_path, parse_dates=['日期'], dtype={'股票代码': str})
    stock['日期'] = pd.to_datetime(stock['日期'], errors='coerce')
    stock = stock.dropna(subset=['日期']).sort_values('日期').set_index('日期')
    stock = stock[~stock.index.duplicated(keep='last')]
    # 保留目标列
    keep_cols = ['开盘', '收盘', '最高', '最低', '成交量', '成交额']
    for opt_col in ['振幅', '涨跌幅']:
        if opt_col in stock.columns:
            keep_cols.append(opt_col)
    stock = stock[[c for c in keep_cols if c in stock.columns]]
    rename_map = {
        '开盘': 'stk_open', '收盘': 'stk_close', '最高': 'stk_high',
        '最低': 'stk_low', '成交量': 'stk_volume', '成交额': 'stk_amount',
        '振幅': 'stk_amplitude', '涨跌幅': 'stk_change_pct'
    }
    stock = stock.rename(columns=rename_map)
    for c in stock.columns:
        stock[c] = pd.to_numeric(stock[c], errors='coerce')

    # 将绝大部分绝对数值转化为收益率或变化率（平稳化）
    cols_to_pct = ['stk_open', 'stk_close', 'stk_high', 'stk_low', 'stk_volume', 'stk_amount']
    for c in cols_to_pct:
        if c in stock.columns:
            stock[c] = stock[c].pct_change()
            
    # 修复因上一日为 0 导致 pct_change 出现 inf 的情况
    stock = stock.replace([np.inf, -np.inf], 0.0)

    # ── 2. 合并指数特征 ──
    df = stock.join(index_df, how='left')

    # ── 3. 合并财务特征 (季→日 ffill) ──
    fin_df = _load_fundamentals(stock_code)
    if not fin_df.empty:
        # 重建日期索引: 先 reindex 到 stock 日期, 再前向填充
        fin_reindexed = fin_df.reindex(df.index.union(fin_df.index)).sort_index()
        fin_reindexed = fin_reindexed.fillna(method='ffill')
        fin_reindexed = fin_reindexed.reindex(df.index)
        df = df.join(fin_reindexed, how='left')

    # ── 4. 合并宏观特征 (月/季→日 ffill) ──
    if not macro_df.empty:
        macro_reindexed = macro_df.reindex(df.index.union(macro_df.index)).sort_index()
        macro_reindexed = macro_reindexed.fillna(method='ffill')
        macro_reindexed = macro_reindexed.reindex(df.index)
        df = df.join(macro_reindexed, how='left')

    # ── 5. 拼接静态行业 One-Hot ──
    if industry_row is not None:
        for col_name, val in industry_row.items():
            df[col_name] = val

    # ── 6. 丢弃任何全为 NaN 的行 ──
    df = df.dropna(how='all')

    return df


# ─────────────────────────────────────────────
# Dataset 类
# ─────────────────────────────────────────────

class HS300Dataset(Dataset):
    """
    滑窗数据集.
    - X: (lookback, n_features)  归一化特征
    - y: (horizon,)               归一化后的未来15日收盘价
    """

    def __init__(self, samples: list):
        """
        samples: list of (X_array, y_array) numpy arrays
        """
        self.X = [torch.tensor(x, dtype=torch.float32) for x, _ in samples]
        self.y = [torch.tensor(y, dtype=torch.float32) for _, y in samples]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────

def build_dataloaders(
    data_root: str = DATA_ROOT,
    lookback: int = 30,     # 改为短窗口 30
    horizon: int = 15,      # 预测范围必须看远至 15 天以支撑区间累计目标
    batch_size: int = 64,
    num_workers: int = 0,
    verbose: bool = True
):
    """
    构建训练集和评估集 DataLoader.

    Returns:
        train_loader, test_loader, feature_cols (list of str)
    """
    global DATA_ROOT, STOCK_INFO_PATH, QFQ_DIR, INDEX_PATH, FUND_DIR, MACRO_DIR
    DATA_ROOT = data_root
    STOCK_INFO_PATH = os.path.join(data_root, 'stock_info', 'all_stocks.csv')
    QFQ_DIR = os.path.join(data_root, 'stock_history_qfq')
    INDEX_PATH = os.path.join(data_root, 'stock_index', 'sh000300.csv')
    FUND_DIR = os.path.join(data_root, 'stock_fundamentals')
    MACRO_DIR = os.path.join(data_root, 'macro_economy', 'china')

    # 1. 加载 HS300 股票代码及行业特征
    hs300_codes, industry_df = _load_hs300_info()
    if verbose:
        print(f"[DataLoader] HS300 成分股数量: {len(hs300_codes)}")

    # 2. 加载公共特征
    index_df = _load_index_features()
    macro_df = _load_macro_features()

    # 将包含在 macro/index 里的 inf 替换为 0.0
    index_df = index_df.replace([np.inf, -np.inf], 0.0)
    macro_df = macro_df.replace([np.inf, -np.inf], 0.0)

    if verbose:
        print(f"[DataLoader] 宏观特征列: {macro_df.columns.tolist()}")

    # 3. 整理各股票数据, 切分训练/测试窗口
    train_samples, test_samples = [], []
    feature_cols = None
    scaler = StandardScaler()

    all_train_data = []  # 用于 fit dummy scaler

    stock_dfs = {}
    for code in hs300_codes:
        ind_row = industry_df.loc[code] if code in industry_df.index else None
        df = _build_stock_df(code, index_df, macro_df, industry_row=ind_row)
        if df.empty or len(df) < lookback + 15 + 10:
            continue

        # 确定特征列 (排除非数字列)
        if feature_cols is None:
            feature_cols = df.select_dtypes(include='number').columns.tolist()
            # 目标列是 stk_close, 也在特征中 (模型看到过去的 close, 预测未来的 close)

        # 填充剩余 NaN (用 0 填充宏观/财务的首期缺失)
        df_num = df[feature_cols].fillna(0.0)

        stock_dfs[code] = df_num

        # 训练集部分用于 fit scaler
        train_part = df_num[df_num.index <= TRAIN_END]
        if not train_part.empty:
            all_train_data.append(train_part.values)

    if not all_train_data:
        raise RuntimeError("未找到任何符合条件的训练数据!")

    # 4. 废弃全局 Scaler，改用局部 Instance Normalization
    # 依然返回一个 dummy scaler 保持接口兼容
    scaler = StandardScaler()
    if all_train_data:
        scaler.fit(np.vstack(all_train_data))
    if verbose:
        print(f"[DataLoader] 特征维度: {len(feature_cols)}, 使用局部 Instance Normalization.")

    # 5. 为每只股票生成滑窗样本
    close_idx = feature_cols.index('stk_close')

    for code, df_num in stock_dfs.items():
        # 不使用全局 normalize，而是直接使用原始的 pct_change 数据
        raw_vals = df_num.values
        idx_vals = df_num.index

        for i in range(lookback, len(raw_vals) - 15):
            window_end_date = idx_vals[i - 1]
            label_start_date = idx_vals[i]

            X_raw = raw_vals[i - lookback: i]    # (lookback, n_features)
            
            # 计算未来 3, 5, 10, 15 天的累计收益率
            future_daily_rets = raw_vals[i: i + 15, close_idx]
            if len(future_daily_rets) < 15:
                continue
            
            y_3 = np.prod(1.0 + future_daily_rets[:3]) - 1.0
            y_5 = np.prod(1.0 + future_daily_rets[:5]) - 1.0
            y_10 = np.prod(1.0 + future_daily_rets[:10]) - 1.0
            y_15 = np.prod(1.0 + future_daily_rets[:15]) - 1.0
            y = np.array([y_3, y_5, y_10, y_15], dtype=np.float32)

            # Instance Normalization (X)
            eps = 1e-8
            X_mean = np.mean(X_raw, axis=0, keepdims=True)
            X_std = np.std(X_raw, axis=0, keepdims=True)
            X = (X_raw - X_mean) / (X_std + eps)

            # 剔除存在 inf 或 nan 的异常窗口
            if np.isnan(X).any() or np.isnan(y).any() or np.isinf(X).any() or np.isinf(y).any():
                continue

            sample = (X, y)

            if label_start_date <= pd.Timestamp(TRAIN_END):
                train_samples.append(sample)
            elif label_start_date >= pd.Timestamp(TEST_START):
                test_samples.append(sample)

    if verbose:
        print(f"[DataLoader] 训练样本数: {len(train_samples)}, 评估样本数: {len(test_samples)}")

    train_dataset = HS300Dataset(train_samples)
    test_dataset = HS300Dataset(test_samples)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, test_loader, feature_cols, scaler


if __name__ == '__main__':
    train_loader, test_loader, feature_cols, scaler = build_dataloaders(verbose=True)
    X_sample, y_sample = next(iter(train_loader))
    print(f"X shape: {X_sample.shape}, y shape: {y_sample.shape}")
    print(f"特征列: {feature_cols}")
    print(f"示例: {X_sample[0, 0]}")
