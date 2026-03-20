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
from backtest.data_loader import get_stock_pool, load_all_stocks
from strategies.TF_hs300.model import TransformerForecast

# 路径常量
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), 'TF_hs300', 'checkpoints')
DATA_ROOT = os.path.join(project_root, 'data')
MACRO_DIR = os.path.join(DATA_ROOT, 'macro_economy', 'china')
FUND_DIR = os.path.join(DATA_ROOT, 'stock_fundamentals')
INDEX_PATH = os.path.join(DATA_ROOT, 'stock_index', 'sh000300.csv')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def initialize(context):
    print("Initializing Transformer HS300 Strategy...")
    ckpt_path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    hp = ckpt['hparams']
    context.model = TransformerForecast(
        n_features=ckpt['n_features'],
        d_model=hp['d_model'],
        num_heads=hp['num_heads'],
        num_layers=hp['num_layers'],
        d_ff=hp['d_ff'],
        dropout=0.0,
        horizon=hp['horizon'],
        lookback=hp['lookback']
    ).to(DEVICE)
    context.model.load_state_dict(ckpt['model_state_dict'])
    context.model.eval()
    
    with open(os.path.join(CHECKPOINT_DIR, 'scaler.pkl'), 'rb') as f:
        context.scaler = pickle.load(f)
    with open(os.path.join(CHECKPOINT_DIR, 'feature_cols.pkl'), 'rb') as f:
        context.feature_cols = pickle.load(f)
    
    context.lookback = hp['lookback']
    context.horizon = hp['horizon']
    
    all_info = load_all_stocks()
    # 确保兼容不同列名: 有的是 'code', 有的是 '股票代码'
    code_col = 'code' if 'code' in all_info.columns else '股票代码'
    context.hs300_pool = all_info[all_info['is_hs300'] == 1][code_col].apply(lambda x: str(x).zfill(6)).tolist()
    context.valid_pool = []
    for code in context.hs300_pool:
        if os.path.exists(os.path.join(DATA_ROOT, 'stock_history_qfq', f"{code}.csv")):
            context.valid_pool.append(code)
    print(f"Valid HS300 stocks: {len(context.valid_pool)}")

    idx_df = pd.read_csv(INDEX_PATH, parse_dates=['日期'])
    idx_df = idx_df.rename(columns={
        '日期': 'date', '开盘': 'idx_open', '最高': 'idx_high',
        '最低': 'idx_low', '收盘': 'idx_close', '成交量': 'idx_volume'
    }).set_index('date')
    context.idx_df = idx_df

    from strategies.TF_hs300.data_loader import _load_macro_features
    context.macro_df = _load_macro_features()
    
    from strategies.TF_hs300.data_loader import _load_fundamentals
    context.fund_cache = {code: _load_fundamentals(code) for code in context.valid_pool}

    context.params["top_n"] = 20
    context.params["rebalance_period"] = 5
    context.params["day_count"] = 0

    # 记录每天预测结果的日志文件
    context.params["log_file"] = os.path.join(os.path.dirname(__file__), 'TF_hs300', 'prediction_logs.csv')
    with open(context.params["log_file"], 'w', encoding='utf-8') as f:
        f.write("date,code,current_price,pred_price_15d,expected_return_15d,trend_slope,composite_score\n")

def handle_data(context, data):
    if context.params["day_count"] % context.params["rebalance_period"] != 0:
        context.params["day_count"] += 1
        return

    print(f"[{context.current_date}] Running model predictions...")
    
    scores = []
    feature_cols = context.feature_cols
    close_idx = feature_cols.index('stk_close')
    current_date = context.current_date
    
    X_batch = []
    codes_batch = []
    
    for code in context.valid_pool:
        stv = context._engine._get_history_df(code, current_date)
        if len(stv) < context.lookback:
            continue
        
        stock_df = stv.tail(context.lookback).copy()
        stock_df = stock_df.rename(columns={
            'open': 'stk_open', 'close': 'stk_close', 'high': 'stk_high',
            'low': 'stk_low', 'volume': 'stk_volume', 'amount': 'stk_amount',
            'amplitude': 'stk_amplitude', 'pct_chg': 'stk_change_pct'
        })
        
        df = stock_df.join(context.idx_df, how='left')
        
        fin_df = context.fund_cache.get(code, pd.DataFrame())
        if not fin_df.empty:
            fin_reindexed = fin_df.reindex(df.index.union(fin_df.index)).sort_index().fillna(method='ffill')
            df = df.join(fin_reindexed.reindex(df.index), how='left')
        
        if not context.macro_df.empty:
            macro_reindexed = context.macro_df.reindex(df.index.union(context.macro_df.index)).sort_index().fillna(method='ffill')
            df = df.join(macro_reindexed.reindex(df.index), how='left')
            
        df = df.reindex(columns=feature_cols).fillna(0.0)
        X_array = context.scaler.transform(df.values)
        X_batch.append(X_array)
        codes_batch.append(code)
        
    if not X_batch:
        context.params["day_count"] += 1
        return

    X_tensor = torch.tensor(np.stack(X_batch), dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        preds_scaled = context.model(X_tensor).cpu().numpy()
    
    def inv_close(scaled_vals):
        n_features = context.scaler.scale_.shape[0]
        dummy = np.zeros((scaled_vals.reshape(-1).shape[0], n_features))
        dummy[:, close_idx] = scaled_vals.reshape(-1)
        inv = context.scaler.inverse_transform(dummy)
        return inv[:, close_idx].reshape(scaled_vals.shape)

    preds_real = inv_close(preds_scaled)
    last_closes = np.array([X[-1, close_idx] for X in X_batch]) 
    last_closes_real = inv_close(last_closes.reshape(-1, 1)).ravel()

    log_records = []

    for i, code in enumerate(codes_batch):
        p_seq = preds_real[i]
        last_p = last_closes_real[i]
        ret_15 = (p_seq[-1] - last_p) / last_p
        x = np.arange(len(p_seq))
        slope = np.polyfit(x, p_seq, 1)[0] / last_p
        score = 0.7 * ret_15 + 0.3 * slope
        
        # 收集日志条目
        log_records.append(f"{current_date},{code},{last_p:.3f},{p_seq[-1]:.3f},{ret_15:.4f},{slope:.4f},{score:.4f}\n")
        
        if ret_15 > 0.01:
            scores.append((code, score, ret_15))

    # 追加写入文件
    if log_records:
        with open(context.params["log_file"], 'a', encoding='utf-8') as f:
            f.writelines(log_records)

    scores.sort(key=lambda x: x[1], reverse=True)
    
    # 构建selected列表，同时建立一个字典保存得分信息以便写入原因
    selected = []
    score_info = {}
    for item in scores[:context.params["top_n"]]:
        code = item[0]
        score_info[code] = {'score': item[1], 'ret_15': item[2]} # tuple now needs 3 elements
        selected.append(code)
        
    current_positions = list(context.portfolio.positions.keys())
    
    for code in current_positions:
        if code not in selected:
            context._engine.order_target(code, 0, reason="Transformer预测趋势走弱")
            
    if not selected:
        context.params["day_count"] += 1
        return
        
    target_val = (context.portfolio.total_value * 0.95) / len(selected)
    for code in selected:
        ret_val = score_info[code]['ret_15'] * 100
        score_val = score_info[code]['score']
        reason_str = f"Transformer Top-N 选中 (预期收益: {ret_val:.2f}%, 综合得分: {score_val:.4f})"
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
    print("Starting Backtest...")
    result = engine.run()
    if "error" in result:
        print(f"Backtest Failed: {result['error']}")
    else:
        m = result["metrics"]
        print("\n=== Backtest Success (Transformer HS300) ===")
        print(f"Period: {result['config']['start_date']} ~ {result['config']['end_date']}")
        print(f"Return: {m['total_return']:.2f}% (Bench: {m['benchmark_total_return']:.2f}%)")
        print(f"MaxDrawdown: {m['max_drawdown']:.2f}%")
        print(f"Sharpe: {m['sharpe']:.2f}")
        print(f"Trades: {len(result['trades'])}")
