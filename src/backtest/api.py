"""
聚宽风格策略 API
策略中通过 from src.backtest.api import * 使用
"""

# 全局引擎引用 (在引擎运行时设置)
_engine = None


def _set_engine(engine):
    global _engine
    _engine = engine


def order(code: str, amount: int) -> bool:
    """按股数下单 (正数买入, 负数卖出)"""
    if _engine is None:
        raise RuntimeError("回测引擎未初始化")
    return _engine.order(code, amount)


def order_value(code: str, value: float) -> bool:
    """按金额下单"""
    if _engine is None:
        raise RuntimeError("回测引擎未初始化")
    return _engine.order_value(code, value)


def order_target(code: str, amount: int) -> bool:
    """调仓到目标股数"""
    if _engine is None:
        raise RuntimeError("回测引擎未初始化")
    return _engine.order_target(code, amount)


def order_target_value(code: str, value: float) -> bool:
    """调仓到目标金额"""
    if _engine is None:
        raise RuntimeError("回测引擎未初始化")
    return _engine.order_target_value(code, value)


def get_price(code: str, count: int = 10, end_date=None, field: str = "close") -> list:
    """获取历史行情数据"""
    if _engine is None:
        raise RuntimeError("回测引擎未初始化")
    date = end_date or _engine.context.current_date
    _engine._preload_stock(code)
    df = _engine._get_history_df(code, date)
    if df.empty or field not in df.columns:
        return []
    return df[field].tail(count).tolist()


def set_benchmark(code: str):
    """设置基准指数 (在 initialize 中调用)"""
    if _engine is None:
        raise RuntimeError("回测引擎未初始化")
    _engine.benchmark = code


def log(msg: str):
    """日志输出"""
    if _engine and _engine.context.current_date:
        date_str = str(_engine.context.current_date.date()) if hasattr(_engine.context.current_date, "date") else str(_engine.context.current_date)
        print(f"[{date_str}] {msg}")
    else:
        print(msg)
