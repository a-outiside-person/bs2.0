"""
绩效指标计算模块
对标聚宽回测报告中的所有指标
"""
import numpy as np
import pandas as pd


def calc_metrics(
    daily_values: list,
    daily_dates: list,
    benchmark_values: list,
    init_cash: float,
    trades: list,
    daily_positions_ratio: list,
) -> dict:
    """
    计算完整绩效指标

    Parameters
    ----------
    daily_values : 每日账户总资产
    daily_dates : 每日日期
    benchmark_values : 基准指数每日收盘价
    init_cash : 初始资金
    trades : 交易记录列表
    daily_positions_ratio : 每日仓位比例

    Returns
    -------
    dict : 所有绩效指标
    """
    values = np.array(daily_values, dtype=float)
    bench = np.array(benchmark_values, dtype=float)

    if len(values) < 2 or len(bench) < 2:
        return _empty_metrics()

    # ---- 收益率序列 ----
    strategy_returns = np.diff(values) / values[:-1]
    benchmark_returns = np.diff(bench) / bench[:-1]

    # ---- 策略总收益 & 年化 ----
    total_return = (values[-1] - values[0]) / values[0]
    n_days = len(values)
    n_years = n_days / 252
    annual_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1

    # ---- 基准总收益 & 年化 ----
    bench_total_return = (bench[-1] - bench[0]) / bench[0]
    bench_annual_return = (1 + bench_total_return) ** (1 / max(n_years, 0.01)) - 1

    # ---- Alpha / Beta ----
    risk_free_daily = 0.03 / 252
    beta, alpha_val = _calc_alpha_beta(strategy_returns, benchmark_returns, risk_free_daily, n_years)

    # ---- Sharpe ----
    sharpe = _calc_sharpe(strategy_returns, risk_free_daily)

    # ---- Sortino ----
    sortino = _calc_sortino(strategy_returns, risk_free_daily)

    # ---- Information Ratio ----
    info_ratio = _calc_information_ratio(strategy_returns, benchmark_returns)

    # ---- 最大回撤 ----
    max_dd, max_dd_start, max_dd_end = _calc_max_drawdown(values)

    # ---- 胜率 & 盈亏比 ----
    win_rate, profit_loss_ratio = _calc_win_rate(trades)

    # ---- 日均仓位 ----
    avg_position = np.mean(daily_positions_ratio) if daily_positions_ratio else 0.0

    # ---- 换手率 ----
    turnover = _calc_turnover(trades, values, n_days)

    # ---- 波动率 ----
    volatility = np.std(strategy_returns) * np.sqrt(252) if len(strategy_returns) > 0 else 0.0
    bench_volatility = np.std(benchmark_returns) * np.sqrt(252) if len(benchmark_returns) > 0 else 0.0

    # ---- 回撤日期 ----
    dd_start_date = str(daily_dates[max_dd_start]) if max_dd_start < len(daily_dates) else ""
    dd_end_date = str(daily_dates[max_dd_end]) if max_dd_end < len(daily_dates) else ""

    return {
        "total_return": round(total_return * 100, 2),
        "annual_return": round(annual_return * 100, 2),
        "benchmark_total_return": round(bench_total_return * 100, 2),
        "benchmark_annual_return": round(bench_annual_return * 100, 2),
        "alpha": round(alpha_val, 3),
        "beta": round(beta, 3),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "information_ratio": round(info_ratio, 3),
        "max_drawdown": round(max_dd * 100, 2),
        "max_dd_start_date": dd_start_date,
        "max_dd_end_date": dd_end_date,
        "volatility": round(volatility * 100, 2),
        "benchmark_volatility": round(bench_volatility * 100, 2),
        "win_rate": round(win_rate * 100, 2),
        "profit_loss_ratio": round(profit_loss_ratio, 3),
        "avg_position": round(avg_position * 100, 2),
        "turnover": round(turnover, 3),
        "total_trades": len(trades),
        "n_days": n_days,
    }


def _empty_metrics() -> dict:
    return {k: 0.0 for k in [
        "total_return", "annual_return", "benchmark_total_return", "benchmark_annual_return",
        "alpha", "beta", "sharpe", "sortino", "information_ratio", "max_drawdown",
        "volatility", "benchmark_volatility", "win_rate", "profit_loss_ratio",
        "avg_position", "turnover", "total_trades", "n_days",
        "max_dd_start_date", "max_dd_end_date",
    ]}


def _calc_alpha_beta(strat_ret, bench_ret, rf_daily, n_years):
    """Jensen's Alpha & Beta"""
    if len(strat_ret) < 2 or len(bench_ret) < 2:
        return 0.0, 0.0
    min_len = min(len(strat_ret), len(bench_ret))
    sr = strat_ret[:min_len]
    br = bench_ret[:min_len]
    cov_matrix = np.cov(sr, br)
    beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] != 0 else 0.0
    # 年化后的 alpha
    strat_ann = np.mean(sr) * 252
    bench_ann = np.mean(br) * 252
    rf_ann = rf_daily * 252
    alpha = strat_ann - (rf_ann + beta * (bench_ann - rf_ann))
    return beta, alpha


def _calc_sharpe(returns, rf_daily):
    """年化夏普比率"""
    if len(returns) < 2:
        return 0.0
    excess = returns - rf_daily
    std = np.std(excess)
    if std == 0:
        return 0.0
    return (np.mean(excess) / std) * np.sqrt(252)


def _calc_sortino(returns, rf_daily):
    """年化索提诺比率"""
    if len(returns) < 2:
        return 0.0
    excess = returns - rf_daily
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    downside_std = np.std(downside)
    if downside_std == 0:
        return 0.0
    return (np.mean(excess) / downside_std) * np.sqrt(252)


def _calc_information_ratio(strat_ret, bench_ret):
    """信息比率"""
    min_len = min(len(strat_ret), len(bench_ret))
    if min_len < 2:
        return 0.0
    active = strat_ret[:min_len] - bench_ret[:min_len]
    te = np.std(active)
    if te == 0:
        return 0.0
    return (np.mean(active) / te) * np.sqrt(252)


def _calc_max_drawdown(values):
    """最大回撤及其起止位置"""
    peak = values[0]
    max_dd = 0.0
    peak_idx = 0
    dd_start = 0
    dd_end = 0
    for i in range(1, len(values)):
        if values[i] > peak:
            peak = values[i]
            peak_idx = i
        dd = (peak - values[i]) / peak
        if dd > max_dd:
            max_dd = dd
            dd_start = peak_idx
            dd_end = i
    return max_dd, dd_start, dd_end


def _calc_win_rate(trades):
    """胜率 & 盈亏比 — 基于配对交易"""
    if not trades:
        return 0.0, 0.0

    # 简化：基于每笔卖出交易的盈亏
    sells = [t for t in trades if t.action == "SELL"]
    buys = [t for t in trades if t.action == "BUY"]

    if not sells:
        return 0.0, 0.0

    # 用FIFO方式匹配买卖
    buy_queue = {}  # code -> [(price, amount), ...]
    profits = []

    for t in trades:
        if t.action == "BUY":
            if t.code not in buy_queue:
                buy_queue[t.code] = []
            buy_queue[t.code].append((t.price, t.amount))
        elif t.action == "SELL":
            if t.code not in buy_queue or not buy_queue[t.code]:
                continue
            remaining = t.amount
            total_buy_cost = 0.0
            while remaining > 0 and buy_queue.get(t.code):
                bp, ba = buy_queue[t.code][0]
                matched = min(remaining, ba)
                total_buy_cost += bp * matched
                remaining -= matched
                if matched >= ba:
                    buy_queue[t.code].pop(0)
                else:
                    buy_queue[t.code][0] = (bp, ba - matched)
            sell_revenue = t.price * (t.amount - remaining)
            pnl = sell_revenue - total_buy_cost
            profits.append(pnl)

    if not profits:
        return 0.0, 0.0

    wins = [p for p in profits if p > 0]
    losses = [p for p in profits if p < 0]

    win_rate = len(wins) / len(profits) if profits else 0.0
    avg_win = np.mean(wins) if wins else 0.0
    avg_loss = abs(np.mean(losses)) if losses else 0.0001
    profit_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 0.0

    return win_rate, profit_loss_ratio


def _calc_turnover(trades, values, n_days):
    """换手率 = 总交易额 / 平均资产 / 交易天数 (简化)"""
    if not trades or n_days == 0:
        return 0.0
    total_traded = sum(t.value for t in trades)
    avg_value = np.mean(values)
    if avg_value == 0:
        return 0.0
    return total_traded / avg_value / n_days * 252
