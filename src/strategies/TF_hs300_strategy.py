import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
from datetime import datetime

# 确保项目根目录和 src 目录在 sys.path 中
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src_path = os.path.join(project_root, 'src')
for p in [project_root, src_path]:
    if p not in sys.path:
        sys.path.insert(0, p)

from backtest.engine import BacktestEngine
from backtest.data_loader import load_all_stocks
from strategies.TF_hs300.model import TransformerForecast

# 导入复用的特征提取基础函数 (保持与训练时的数据清洗管线强一致)
from strategies.TF_hs300.data_loader import _load_macro_features, _load_index_features, _load_fundamentals, _load_hs300_info

# 路径常量
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), 'TF_hs300', 'checkpoints')
DATA_ROOT = os.path.join(project_root, 'data')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def initialize(context):
    print("Initializing Transformer HS300 Multi-Horizon Strategy...")
    ckpt_path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    hp = ckpt['hparams']
    
    # 1. 载入模型架构
    context.model = TransformerForecast(
        n_features=ckpt['n_features'],
        d_model=hp['d_model'],
        num_heads=hp['num_heads'],
        num_layers=hp['num_layers'],
        d_ff=hp['d_ff'],
        dropout=0.0,
        horizon=hp['horizon'],  # 这里的 horizon 作为维度将是 4 [3,5,10,15天]
        lookback=hp['lookback']
    ).to(DEVICE)
    context.model.load_state_dict(ckpt['model_state_dict'])
    context.model.eval()
    
    # 2. 读取网络要求特征列信息
    context.feature_cols = ckpt['feature_cols']
    context.lookback = hp['lookback']
    
    # 3. 数据管线预处理：读取静态信息与 One-hot 行业编码
    hs300_codes, context.industry_df = _load_hs300_info()
    
    context.valid_pool = []
    for code in hs300_codes:
        if os.path.exists(os.path.join(DATA_ROOT, 'stock_history_qfq', f"{code}.csv")):
            context.valid_pool.append(code)
    print(f"Valid HS300 stocks for backtesting: {len(context.valid_pool)}")

    # 4. 数据管线预处理：读取并处理宏观指标与大盘指标（避免每日重复读取）
    idx_df = _load_index_features()
    macro_df = _load_macro_features()
    context.idx_df = idx_df.replace([np.inf, -np.inf], 0.0)
    context.macro_df = macro_df.replace([np.inf, -np.inf], 0.0)
    
    # 5. 提前缓存每只股票的财务报表（内部自带了解决穿越的报告期延后处理）
    print("Loading fundamental cache... (This might take a few seconds)")
    context.fund_cache = {code: _load_fundamentals(code) for code in context.valid_pool}

    # 6. 配置回测参数
    context.params["top_n"] = 20
    context.params["rebalance_period"] = 5
    context.params["day_count"] = 0

    # 7. 开辟每日预测日志记录文件
    context.params["log_file"] = os.path.join(os.path.dirname(__file__), 'TF_hs300', 'prediction_logs.csv')
    with open(context.params["log_file"], 'w', encoding='utf-8') as f:
        f.write("date,code,current_price,pred_ret_3d,pred_ret_5d,pred_ret_15d,composite_score\n")


def handle_data(context, data):
    # 根据周期判断是否需要调仓
    if context.params["day_count"] % context.params["rebalance_period"] != 0:
        context.params["day_count"] += 1
        return

    print(f"[{context.current_date}] Running generic model predictions...")
    
    current_date = context.current_date
    feature_cols = context.feature_cols
    
    X_batch = []
    codes_batch = []
    last_prices = []
    
    for code in context.valid_pool:
        # 回测引擎获取截断到当日的历史复权行情
        stv = context._engine._get_history_df(code, current_date)
        if len(stv) < context.lookback + 5:
            continue
        
        # 只保留所需回溯期+5天的数据量（留给 pct_change 缓冲）
        stock_df = stv.tail(context.lookback + 5).copy()
        stock_df = stock_df.rename(columns={
            'open': 'stk_open', 'close': 'stk_close', 'high': 'stk_high',
            'low': 'stk_low', 'volume': 'stk_volume', 'amount': 'stk_amount',
            'amplitude': 'stk_amplitude', 'pct_chg': 'stk_change_pct'
        })
        
        # 实时计算当前滑动窗口的百分比收益率
        cols_to_pct = ['stk_open', 'stk_close', 'stk_high', 'stk_low', 'stk_volume', 'stk_amount']
        for c in cols_to_pct:
            if c in stock_df.columns:
                stock_df[c] = stock_df[c].pct_change()
                
        stock_df = stock_df.replace([np.inf, -np.inf], 0.0)
        
        # 拼接指数、财务、宏观数据等
        df = stock_df.join(context.idx_df, how='left')
        
        fin_df = context.fund_cache.get(code, pd.DataFrame())
        if not fin_df.empty:
            fin_reindexed = fin_df.reindex(df.index.union(fin_df.index)).sort_index().fillna(method='ffill')
            df = df.join(fin_reindexed.reindex(df.index), how='left')
        
        if not context.macro_df.empty:
            macro_reindexed = context.macro_df.reindex(df.index.union(context.macro_df.index)).sort_index().fillna(method='ffill')
            df = df.join(macro_reindexed.reindex(df.index), how='left')
            
        # 并入横向的静态特征：行业 One-Hot
        ind_row = context.industry_df.loc[code] if code in context.industry_df.index else None
        if ind_row is not None:
             for col_name, val in ind_row.items():
                 df[col_name] = val
                 
        # 填充缺失，严格按照训练时的列顺序
        df = df.reindex(columns=feature_cols).fillna(0.0)
        
        # 截取最终指定的 Lookback 窗口，准备输入网络
        X_raw = df.values[-context.lookback:]
        if len(X_raw) < context.lookback:
            continue
            
        # Instance Normalization (基于时间维度的个股截面极简化标准化)
        eps = 1e-8
        X_mean = np.mean(X_raw, axis=0, keepdims=True)
        X_std = np.std(X_raw, axis=0, keepdims=True)
        X = (X_raw - X_mean) / (X_std + eps)
        
        # 防止计算异常
        if np.isnan(X).any() or np.isinf(X).any():
            continue
            
        X_batch.append(X)
        codes_batch.append(code)
        # 取当天最真实的收盘价
        last_prices.append(stv['close'].iloc[-1])

    if not X_batch:
        context.params["day_count"] += 1
        return

    # 推理阶段
    X_tensor = torch.tensor(np.stack(X_batch), dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        # 模型输出维度: N 股 x 4 强弱预测 [ret_3, ret_5, ret_10, ret_15]
        preds = context.model(X_tensor).cpu().numpy()
    
    scores = []
    log_records = []

    for i, code in enumerate(codes_batch):
        pred = preds[i]
        # 基于衰减预设，用同批权重计算选股复合得分: 0.5(3d) + 0.3(5d) + 0.15(10d) + 0.05(15d)
        score = 0.5 * pred[0] + 0.3 * pred[1] + 0.15 * pred[2] + 0.05 * pred[3]
        
        # 日志追加条目
        log_records.append(f"{current_date},{code},{last_prices[i]:.3f},{pred[0]:.4f},{pred[1]:.4f},{pred[3]:.4f},{score:.4f}\n")
        
        # 只保留稍微有一点收益希望的模型选单
        if score > 0.005:  
            scores.append((code, score, pred))

    # 追加写入预测日志 (仅起研究用途)
    if log_records:
        with open(context.params["log_file"], 'a', encoding='utf-8') as f:
            f.writelines(log_records)

    # 按复合得分降序排序选取 Top-N
    scores.sort(key=lambda x: x[1], reverse=True)
    
    selected = []
    score_info = {}
    for item in scores[:context.params["top_n"]]:
        code = item[0]
        score_info[code] = {'score': item[1], 'pred': item[2]}
        selected.append(code)
        
    current_positions = list(context.portfolio.positions.keys())
    
    # ===== 交易执行 =====
    # 卖出未进入最新 Top-N 的已有避险仓位
    for code in current_positions:
        if code not in selected:
            context._engine.order_target(code, 0, reason="模型动量综合打分降低至阈值下")
            
    if not selected:
        context.params["day_count"] += 1
        return
        
    # 对所有新入选 Top 排名的仓位执行等权重买入
    target_val = (context.portfolio.total_value * 0.95) / len(selected)
    for code in selected:
        pred_5d_ret = score_info[code]['pred'][1] * 100
        score_val = score_info[code]['score']
        reason_str = f"Transformer入选 (预估5天累计收益: {pred_5d_ret:.2f}%, 总决断分: {score_val:.4f})"
        # 回测系统的调仓机制（已内置处理计算价格跳跌或涨停）
        context._engine.order_target_value(code, target_val, reason=reason_str)

    context.params["day_count"] += 1

if __name__ == "__main__":
    engine = BacktestEngine(
        start_date="2024-01-01",
        end_date="2024-02-01",
        init_cash=1000000.0,
        benchmark="sh000300",
    )
    engine.set_strategy(initialize, handle_data)
    print("Starting Main Backtest Process...")
    result = engine.run()
    
    if "error" in result:
        print(f"Backtest Failed Process Aborted: {result['error']}")
    else:
        m = result["metrics"]
        print("\n=== Backtest Success Summary (Transformer HS300 Multi-Horizon) ===")
        print(f"Time Period: {result['config']['start_date']} to {result['config']['end_date']}")
        print(f"Total Strategy Return: {m['total_return']:.2f}% (Benchmark: {m['benchmark_total_return']:.2f}%)")
        print(f"Max Drawdown: {m['max_drawdown']:.2f}%")
        print(f"Sharpe Ratio: {m['sharpe']:.2f}")
        print(f"Completed Trades Limit: {len(result['trades'])}")
