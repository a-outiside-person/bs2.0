"""
双均线策略 (Double Moving Average Crossover)
- MA5 上穿 MA20 → 买入
- MA5 下穿 MA20 → 卖出
- 标的: 000001 (平安银行)
"""
import sys
import os

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.backtest.engine import BacktestEngine
from src.backtest.api import _set_engine


# ---- 策略参数 ----
STOCK = "000001"
SHORT_MA = 5
LONG_MA = 20


def initialize(context):
    """策略初始化"""
    context.params["stock"] = STOCK
    context.params["short_ma"] = SHORT_MA
    context.params["long_ma"] = LONG_MA
    print(f"策略初始化: 双均线 MA{SHORT_MA}/MA{LONG_MA}, 标的={STOCK}")


def handle_data(context, data):
    """每日调用"""
    stock = context.params["stock"]
    short_n = context.params["short_ma"]
    long_n = context.params["long_ma"]

    # 确保引擎预加载了该股票
    engine = context._engine
    engine._preload_stock(stock)

    # 获取当日行情
    bar = engine._get_bar(stock, context.current_date)
    if not bar or bar["volume"] == 0:
        return  # 停牌跳过

    # 更新 data proxy 里的当前数据
    current_data = data._current_data
    current_data[stock] = bar
    history_cache = data._history_cache
    history_cache[stock] = engine._get_history_df(stock, context.current_date)

    # 获取均线
    closes = data.history(stock, long_n + 1, "close")
    if len(closes) < long_n:
        return

    import numpy as np
    short_ma = np.mean(closes[-short_n:])
    long_ma = np.mean(closes[-long_n:])
    prev_closes = closes[:-1]
    if len(prev_closes) < long_n:
        return
    prev_short_ma = np.mean(prev_closes[-short_n:])
    prev_long_ma = np.mean(prev_closes[-long_n:])

    # 金叉: 买入
    if prev_short_ma <= prev_long_ma and short_ma > long_ma:
        if stock not in context.portfolio.positions:
            # 用80%资金买入
            cash = context.portfolio.cash * 0.8
            engine.order_value(stock, cash, f"金叉买入 MA{short_n}={short_ma:.2f} > MA{long_n}={long_ma:.2f}")

    # 死叉: 卖出
    elif prev_short_ma >= prev_long_ma and short_ma < long_ma:
        if stock in context.portfolio.positions:
            pos = context.portfolio.positions[stock]
            engine.order(stock, -pos.amount, f"死叉卖出 MA{short_n}={short_ma:.2f} < MA{long_n}={long_ma:.2f}")


# ---- 直接运行验证 ----
if __name__ == "__main__":
    engine = BacktestEngine(
        start_date="2025-08-01",
        end_date="2026-02-01",
        init_cash=100000,
        benchmark="sh000300",
    )
    _set_engine(engine)
    engine.set_strategy(initialize, handle_data)

    print("=" * 60)
    print("开始回测: 双均线策略")
    print("=" * 60)

    result = engine.run()

    if "error" in result:
        print(f"回测失败: {result['error']}")
    else:
        m = result["metrics"]
        print(f"\n{'=' * 60}")
        print(f"回测完成!")
        print(f"{'=' * 60}")
        print(f"策略收益:       {m['total_return']}%")
        print(f"策略年化收益:   {m['annual_return']}%")
        print(f"基准收益:       {m['benchmark_total_return']}%")
        print(f"基准年化收益:   {m['benchmark_annual_return']}%")
        print(f"Alpha:          {m['alpha']}")
        print(f"Beta:           {m['beta']}")
        print(f"Sharpe:         {m['sharpe']}")
        print(f"Sortino:        {m['sortino']}")
        print(f"信息比率:       {m['information_ratio']}")
        print(f"最大回撤:       {m['max_drawdown']}%")
        print(f"胜率:           {m['win_rate']}%")
        print(f"盈亏比:         {m['profit_loss_ratio']}")
        print(f"日均仓位:       {m['avg_position']}%")
        print(f"交易次数:       {m['total_trades']}")
        print(f"回测天数:       {m['n_days']}")
