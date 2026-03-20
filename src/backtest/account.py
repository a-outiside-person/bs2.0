"""
账户与持仓管理
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import math


@dataclass
class Position:
    """单只股票持仓"""
    code: str
    amount: int = 0          # 持仓股数
    avg_cost: float = 0.0    # 平均成本价
    current_price: float = 0.0  # 当前价格

    @property
    def market_value(self) -> float:
        """持仓市值"""
        return self.amount * self.current_price

    @property
    def profit(self) -> float:
        """浮动盈亏"""
        return self.amount * (self.current_price - self.avg_cost)

    @property
    def profit_pct(self) -> float:
        """浮动盈亏百分比"""
        if self.avg_cost == 0:
            return 0.0
        return (self.current_price - self.avg_cost) / self.avg_cost


class CommissionModel:
    """手续费模型"""
    def __init__(
        self,
        commission_rate: float = 0.00025,   # 佣金费率 0.025%
        commission_min: float = 5.0,        # 最低佣金 5 元
        stamp_tax_rate: float = 0.0005,     # 印花税 0.05% (仅卖出)
        transfer_fee_rate: float = 0.00001, # 过户费 0.001%
    ):
        self.commission_rate = commission_rate
        self.commission_min = commission_min
        self.stamp_tax_rate = stamp_tax_rate
        self.transfer_fee_rate = transfer_fee_rate

    def calc_buy_cost(self, amount: int, price: float) -> float:
        """计算买入手续费"""
        value = amount * price
        commission = max(value * self.commission_rate, self.commission_min)
        transfer = value * self.transfer_fee_rate
        return commission + transfer

    def calc_sell_cost(self, amount: int, price: float) -> float:
        """计算卖出手续费"""
        value = amount * price
        commission = max(value * self.commission_rate, self.commission_min)
        stamp_tax = value * self.stamp_tax_rate
        transfer = value * self.transfer_fee_rate
        return commission + stamp_tax + transfer


class SlippageModel:
    """滑点模型"""
    def __init__(self, slip_rate: float = 0.002):
        self.slip_rate = slip_rate

    def calc_buy_price(self, price: float) -> float:
        """买入时向上滑点"""
        return price * (1 + self.slip_rate)

    def calc_sell_price(self, price: float) -> float:
        """卖出时向下滑点"""
        return price * (1 - self.slip_rate)


@dataclass
class TradeRecord:
    """交易记录"""
    date: str
    code: str
    action: str       # "BUY" / "SELL"
    price: float
    amount: int
    value: float
    commission: float
    reason: str = ""


class Account:
    """
    交易账户
    管理现金、持仓、交易记录
    """

    def __init__(self, init_cash: float = 100000.0, commission_model: Optional[CommissionModel] = None, slippage_model: Optional[SlippageModel] = None):
        self.init_cash: float = init_cash
        self.cash: float = init_cash
        self.positions: Dict[str, Position] = {}
        self.trades: List[TradeRecord] = []
        self.commission_model = commission_model or CommissionModel()
        self.slippage_model = slippage_model or SlippageModel()

        # 每日记录
        self.daily_records: List[dict] = []

    @property
    def total_position_value(self) -> float:
        """总持仓市值"""
        return sum(p.market_value for p in self.positions.values())

    @property
    def total_value(self) -> float:
        """总资产 = 现金 + 持仓市值"""
        return self.cash + self.total_position_value

    @property
    def position_ratio(self) -> float:
        """仓位比例"""
        tv = self.total_value
        if tv == 0:
            return 0.0
        return self.total_position_value / tv

    def buy(self, code: str, price: float, amount: int, date: str, reason: str = "") -> bool:
        """
        买入操作
        amount 必须为 100 的整数倍 (1手 = 100股)
        返回是否成功
        """
        if amount <= 0 or price <= 0:
            return False

        # 向下取整到100的倍数
        amount = (amount // 100) * 100
        if amount == 0:
            return False

        # 应用买入滑点
        exec_price = self.slippage_model.calc_buy_price(price)
        cost = amount * exec_price
        commission = self.commission_model.calc_buy_cost(amount, exec_price)
        total_cost = cost + commission

        if total_cost > self.cash:
            # 资金不足，尽可能买入
            max_amount = math.floor(self.cash / (exec_price * (1 + self.commission_model.commission_rate + self.commission_model.transfer_fee_rate)))
            amount = (max_amount // 100) * 100
            if amount <= 0:
                return False
            cost = amount * exec_price
            commission = self.commission_model.calc_buy_cost(amount, exec_price)
            total_cost = cost + commission

        self.cash -= total_cost

        # 更新持仓
        if code in self.positions:
            pos = self.positions[code]
            total_amount = pos.amount + amount
            pos.avg_cost = (pos.avg_cost * pos.amount + exec_price * amount) / total_amount
            pos.amount = total_amount
            pos.current_price = price # 市值计算依然用收盘价
        else:
            self.positions[code] = Position(
                code=code, amount=amount, avg_cost=exec_price, current_price=price
            )

        # 记录交易
        self.trades.append(TradeRecord(
            date=date, code=code, action="BUY", price=float(round(exec_price, 4)),
            amount=amount, value=float(round(cost, 2)), commission=float(round(commission, 2)), reason=reason,
        ))
        return True

    def sell(self, code: str, price: float, amount: int, date: str, reason: str = "") -> bool:
        """
        卖出操作
        返回是否成功
        """
        if amount <= 0 or price <= 0:
            return False
        if code not in self.positions:
            return False

        pos = self.positions[code]
        amount = min(amount, pos.amount)
        if amount <= 0:
            return False

        # 应用卖出滑点
        exec_price = self.slippage_model.calc_sell_price(price)
        revenue = amount * exec_price
        commission = self.commission_model.calc_sell_cost(amount, exec_price)
        net_revenue = revenue - commission

        self.cash += net_revenue

        # 更新持仓
        pos.amount -= amount
        pos.current_price = price # 市值计算依然用收盘价
        if pos.amount == 0:
            del self.positions[code]

        # 记录交易
        self.trades.append(TradeRecord(
            date=date, code=code, action="SELL", price=float(round(exec_price, 4)),
            amount=amount, value=float(round(revenue, 2)), commission=float(round(commission, 2)), reason=reason,
        ))
        return True

    def update_prices(self, price_dict: dict):
        """更新所有持仓的当前价格"""
        for code, pos in self.positions.items():
            if code in price_dict and price_dict[code] > 0:
                pos.current_price = price_dict[code]

    def record_daily(self, date: str):
        """记录每日快照"""
        positions_snapshot = {}
        for code, pos in self.positions.items():
            positions_snapshot[code] = {
                "amount": pos.amount,
                "avg_cost": round(pos.avg_cost, 4),
                "current_price": round(pos.current_price, 4),
                "market_value": round(pos.market_value, 2),
                "profit": round(pos.profit, 2),
            }

        self.daily_records.append({
            "date": date,
            "cash": round(self.cash, 2),
            "total_value": round(self.total_value, 2),
            "position_value": round(self.total_position_value, 2),
            "position_ratio": round(self.position_ratio, 4),
            "positions": positions_snapshot,
        })
