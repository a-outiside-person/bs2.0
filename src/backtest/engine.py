"""
回测核心引擎
逐日驱动策略，管理数据流、账户、分红
"""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Callable, Dict, Optional

from typing import Callable, Dict, Optional

from .data_loader import load_stock_data, load_stock_data_raw, load_index_data, load_dividend_data, get_trading_dates
from .account import Account, Position, SlippageModel, CommissionModel
from .metrics import calc_metrics


class DataProxy:
    """
    策略通过 data[code] 获取当前行情
    支持类似 data[code].close / data[code].open 的访问
    """
    def __init__(self, engine=None):
        self._engine = engine
        self._current_data: Dict[str, dict] = {}
        self._history_cache: Dict[str, pd.DataFrame] = {}

    def update(self, current_data: dict, history_cache: dict):
        self._current_data = current_data
        self._history_cache = history_cache

    def __getitem__(self, code: str):
        if not self._engine or not self._engine.context.current_date:
            return _BarData({})
            
        # 策略只能看到当前交易日之前的数据
        current_ts = pd.Timestamp(self._engine.context.current_date)
        df = self._engine._get_history_df(code, self._engine.context.current_date)
        if df.empty:
            return _BarData({})
            
        # 获取小于当前日期的最后一条记录
        past_df = df[df.index < current_ts]
        if past_df.empty:
            return _BarData({})
            
        row = past_df.iloc[-1]
        return _BarData({
            "open": float(row.get("open", 0)),
            "close": float(row.get("close", 0)),
            "high": float(row.get("high", 0)),
            "low": float(row.get("low", 0)),
            "volume": float(row.get("volume", 0)),
            "amount": float(row.get("amount", 0)),
            "pct_chg": float(row.get("pct_chg", 0)),
        })

    def current(self, code: str) -> dict:
        return self.__getitem__(code)._bar

    def history(self, code: str, count: int, field: str = "close") -> list:
        """获取历史数据 (不包含当前交易日)"""
        if not self._engine or not self._engine.context.current_date:
            return []
            
        current_ts = pd.Timestamp(self._engine.context.current_date)
        df = self._engine._get_history_df(code, self._engine.context.current_date)
        if df.empty:
            return []
            
        # 只取当前日期之前的
        past_df = df[df.index < current_ts]
        if field in past_df.columns:
            return past_df[field].tail(count).tolist()
        return []


class _BarData:
    """单条行情数据"""
    def __init__(self, bar: dict):
        self._bar = bar

    def __getattr__(self, name):
        if name.startswith("_"):
            return super().__getattribute__(name)
        return self._bar.get(name, 0.0)

    @property
    def is_valid(self):
        return bool(self._bar)


class Context:
    """策略上下文, 类似聚宽的 context"""
    def __init__(self, account: Account):
        self._account = account
        self.current_date: Optional[datetime] = None
        self.params: dict = {}   # 用户自定义参数
        self._engine = None

    @property
    def portfolio(self):
        return _Portfolio(self._account)

    @property
    def subportfolios(self):
        return [self.portfolio]


class _Portfolio:
    """组合视图"""
    def __init__(self, account: Account):
        self._account = account

    @property
    def cash(self):
        return self._account.cash

    @property
    def total_value(self):
        return self._account.total_value

    @property
    def positions_value(self):
        return self._account.total_position_value

    @property
    def positions(self):
        return self._account.positions

    @property
    def returns(self):
        if self._account.init_cash == 0:
            return 0.0
        return (self._account.total_value - self._account.init_cash) / self._account.init_cash


class BacktestEngine:
    """
    回测引擎主类

    用法:
        engine = BacktestEngine(
            start_date="2024-01-01",
            end_date="2025-01-01",
            init_cash=100000,
            benchmark="sh000300",
        )
        engine.set_strategy(initialize_fn, handle_data_fn)
        result = engine.run()
    """

    def __init__(
        self,
        start_date: str,
        end_date: str,
        init_cash: float = 100000.0,
        benchmark: str = "sh000300",
        slippage: float = 0.002,
        commission_rate: float = 0.0003,
        min_commission: float = 5.0,
        stamp_tax_rate: float = 0.0005,
        transfer_fee_rate: float = 0.00002,
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.init_cash = init_cash
        self.benchmark = benchmark

        # 初始化手续费和滑点模型
        comm_model = CommissionModel(
            commission_rate=commission_rate, 
            commission_min=min_commission,
            stamp_tax_rate=stamp_tax_rate,
            transfer_fee_rate=transfer_fee_rate
        )
        slip_model = SlippageModel(slip_rate=slippage)
        
        self.account = Account(init_cash=init_cash, commission_model=comm_model, slippage_model=slip_model)
        self.context = Context(self.account)
        self.context._engine = self
        self.data = DataProxy(self)

        self._initialize_fn: Optional[Callable] = None
        self._handle_data_fn: Optional[Callable] = None

        # 已加载的股票数据缓存
        self._stock_cache_qfq: Dict[str, pd.DataFrame] = {}
        self._stock_cache_raw: Dict[str, pd.DataFrame] = {}
        self._dividend_cache: Dict[str, pd.DataFrame] = {}

    def set_strategy(self, initialize_fn: Callable, handle_data_fn: Callable):
        """设置策略函数"""
        self._initialize_fn = initialize_fn
        self._handle_data_fn = handle_data_fn

    def _preload_stock(self, code: str):
        """预加载股票数据 (QFQ 和 Raw), 包含回测开始前的一段历史数据以便计算指标"""
        # 为了支持均线、Transformer 等 Lookback 指标，前向加载一段历史
        start_dt = pd.to_datetime(self.start_date) - pd.Timedelta(days=300)
        start_str = start_dt.strftime('%Y-%m-%d')

        # 加载 QFQ 数据（给策略发信号使用）
        if code not in self._stock_cache_qfq:
            df_qfq = load_stock_data(code, start_str, self.end_date)
            if not df_qfq.empty:
                df_qfq = df_qfq.set_index("date")
                self._stock_cache_qfq[code] = df_qfq
            else:
                self._stock_cache_qfq[code] = pd.DataFrame()

        # 加载 Raw 数据（给引擎真实成交使用）
        if code not in self._stock_cache_raw:
            df_raw = load_stock_data_raw(code, start_str, self.end_date)
            if not df_raw.empty:
                df_raw = df_raw.set_index("date")
                self._stock_cache_raw[code] = df_raw
            else:
                self._stock_cache_raw[code] = pd.DataFrame()

    def _get_bar(self, code: str, date, use_raw: bool = False) -> dict:
        """获取某只股票某日的行情"""
        self._preload_stock(code)
        cache = self._stock_cache_raw if use_raw else self._stock_cache_qfq
        df = cache.get(code, pd.DataFrame())
        if df.empty:
            return {}
        ts = pd.Timestamp(date)
        if ts in df.index:
            row = df.loc[ts]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return {
                "open": float(row.get("open", 0)),
                "close": float(row.get("close", 0)),
                "high": float(row.get("high", 0)),
                "low": float(row.get("low", 0)),
                "volume": float(row.get("volume", 0)),
                "amount": float(row.get("amount", 0)),
                "pct_chg": float(row.get("pct_chg", 0)),
            }
        return {}

    def _get_history_df(self, code: str, date) -> pd.DataFrame:
        """获取截至 date 的历史数据 (返回 QFQ)"""
        self._preload_stock(code)
        df = self._stock_cache_qfq.get(code, pd.DataFrame())
        if df.empty:
            return df
        return df.loc[:pd.Timestamp(date)]

    def _process_dividends(self, date):
        """处理分红与送转股 (基于真实的账户持仓数量结算)"""
        date_ts = pd.Timestamp(date)
        for code in list(self.account.positions.keys()):
            if code not in self._dividend_cache:
                self._dividend_cache[code] = load_dividend_data(code)

            div_df = self._dividend_cache[code]
            if div_df.empty:
                continue

            # 找到除权除息日为当天的记录
            if "ex_date" not in div_df.columns:
                continue
            match = div_df[div_df["ex_date"] == date_ts]
            if match.empty:
                continue

            pos = self.account.positions[code]
            for _, row in match.iterrows():
                # 计算送红股、转增股 (每10股送/转X股)
                bonus = float(row.get("bonus_shares", 0)) if pd.notna(row.get("bonus_shares")) else 0.0
                convert = float(row.get("convert_shares", 0)) if pd.notna(row.get("convert_shares")) else 0.0
                total_shares_per_10 = bonus + convert
                
                if total_shares_per_10 > 0:
                    new_shares = int((pos.amount / 10.0) * total_shares_per_10)
                    pos.amount += new_shares
                    # 数量增加，平均成本等比降低
                    pos.avg_cost = pos.avg_cost * (pos.amount - new_shares) / pos.amount

                # 现金分红 (每10股派息 X 元)
                dividend = float(row.get("dividend", 0)) if pd.notna(row.get("dividend")) else 0.0
                if dividend > 0:
                    dividend_per_share = dividend / 10.0
                    cash_dividend = dividend_per_share * pos.amount # 原有股数的红利，真实情况可能有扣税，这里简化为税前
                    self.account.cash += cash_dividend

    # ---- 策略 API: 暴露给策略调用 (真实交易用 Raw 数据) ----
    def order(self, code: str, amount: int, reason: str = "") -> bool:
        """按股数下单 (正数买入, 负数卖出)"""
        date_str = str(self.context.current_date.date()) if self.context.current_date else ""
        bar = self._get_bar(code, self.context.current_date, use_raw=True)
        if not bar or bar["volume"] == 0:
            print(f"[{date_str}] {code} 停牌，无法交易")
            return False
            
        # 涨跌停限制
        pct_chg = bar.get("pct_chg", 0)
        if amount > 0 and pct_chg >= 9.8: # 简单判断涨停
            print(f"[{date_str}] {code} 涨停 ({pct_chg}%)，无法买入")
            return False
        if amount < 0 and pct_chg <= -9.8: # 简单判断跌停
            print(f"[{date_str}] {code} 跌停 ({pct_chg}%)，无法卖出")
            return False

        price = bar["open"]  # 使用今日开盘价成交 (方案 A)
        if amount > 0:
            return self.account.buy(code, price, amount, date_str, reason)
        elif amount < 0:
            return self.account.sell(code, price, abs(amount), date_str, reason)
        return False

    def order_value(self, code: str, value: float, reason: str = "") -> bool:
        """按金额下单"""
        bar = self._get_bar(code, self.context.current_date, use_raw=True)
        if not bar or bar["close"] == 0 or bar["volume"] == 0:
            return False
        amount = int(value / bar["close"])
        return self.order(code, amount, reason)

    def order_target(self, code: str, target_amount: int, reason: str = "") -> bool:
        """调仓到目标股数"""
        current = 0
        if code in self.account.positions:
            current = self.account.positions[code].amount
        diff = target_amount - current
        if diff == 0:
            return True
        return self.order(code, diff, reason)

    def order_target_value(self, code: str, target_value: float, reason: str = "") -> bool:
        """调仓到目标金额"""
        bar = self._get_bar(code, self.context.current_date, use_raw=True)
        if not bar or bar["close"] == 0 or bar["volume"] == 0:
            return False
        target_amount = int(target_value / bar["close"])
        return self.order_target(code, target_amount, reason)

    def run(self) -> dict:
        """运行回测"""
        # 1. 获取交易日历
        trading_dates = get_trading_dates(self.start_date, self.end_date)
        if not trading_dates:
            return {"error": "无法获取交易日历，请检查日期范围和指数数据"}

        # 2. 加载基准指数
        bench_df = load_index_data(self.benchmark, self.start_date, self.end_date)
        if bench_df.empty:
            return {"error": f"无法加载基准指数 {self.benchmark}"}
        bench_df = bench_df.set_index("date")

        # 3. 初始化策略
        if self._initialize_fn:
            self._initialize_fn(self.context)

        # 4. 逐日回测
        daily_values = []
        daily_dates = []
        benchmark_values = []
        daily_position_ratio = []

        for date in trading_dates:
            self.context.current_date = date

            # 4a. 处理分红 (在策略执行前，确保策略看到除权后的资产)
            self._process_dividends(date)

            # 4d. 调用策略
            if self._handle_data_fn:
                try:
                    self._handle_data_fn(self.context, self.data)
                except Exception as e:
                    import traceback
                    print(f"[{date}] 策略执行异常:\n{traceback.format_exc()}")

            # 4e. 更新持仓价格 (收盘后，用真实的 Raw 收盘价计算持仓市值)
            price_dict = {}
            for code in list(self.account.positions.keys()):
                bar_raw = self._get_bar(code, date, use_raw=True)
                if bar_raw:
                    price_dict[code] = bar_raw["close"]
            self.account.update_prices(price_dict)

            # 4f. 记录每日数据
            date_str = str(date.date()) if hasattr(date, "date") else str(date)
            self.account.record_daily(date_str)

            daily_values.append(self.account.total_value)
            daily_dates.append(date_str)
            daily_position_ratio.append(self.account.position_ratio)

            # 基准
            ts = pd.Timestamp(date)
            if ts in bench_df.index:
                benchmark_values.append(float(bench_df.loc[ts, "close"]))
            elif benchmark_values:
                benchmark_values.append(benchmark_values[-1])
            else:
                benchmark_values.append(0)

        # 5. 计算指标
        metrics = calc_metrics(
            daily_values=daily_values,
            daily_dates=daily_dates,
            benchmark_values=benchmark_values,
            init_cash=self.init_cash,
            trades=self.account.trades,
            daily_positions_ratio=daily_position_ratio,
        )

        # 6. 构建结果
        # 归一化收益曲线 (策略 & 基准 都从 1 开始)
        strategy_curve = [v / daily_values[0] if daily_values[0] > 0 else 1.0 for v in daily_values]
        bench_curve = [v / benchmark_values[0] if benchmark_values[0] > 0 else 1.0 for v in benchmark_values]

        result = {
            "metrics": metrics,
            "strategy_curve": strategy_curve,
            "benchmark_curve": bench_curve,
            "dates": daily_dates,
            "daily_values": daily_values,
            "daily_position_ratio": daily_position_ratio,
            "trades": [
                {
                    "date": t.date,
                    "code": t.code,
                    "action": t.action,
                    "price": round(t.price, 4),
                    "amount": t.amount,
                    "value": round(t.value, 2),
                    "commission": round(t.commission, 2),
                    "reason": t.reason,
                }
                for t in self.account.trades
            ],
            "daily_records": self.account.daily_records,
            "config": {
                "start_date": self.start_date,
                "end_date": self.end_date,
                "init_cash": self.init_cash,
                "benchmark": self.benchmark,
            },
        }

        return result
