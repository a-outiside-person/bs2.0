import random
import sys
import os

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.backtest.data_loader import get_stock_pool
from src.backtest.engine import BacktestEngine

def initialize(context):
    # 获取不含 ST 且本地有数据的股票池
    context.pool = get_stock_pool(include_st=False, check_exists=True)
    # 设定每期持股数
    context.num_stocks = 20
    # 策略参数
    context.params["rebalance_period"] = 20  # 每20个交易日调仓一次
    context.params["day_count"] = 0
    print(f"初始化猴子投食策略，股票池大小: {len(context.pool)}")

def handle_data(context, data):
    # 调仓频率控制
    if context.params["day_count"] % context.params["rebalance_period"] == 0:
        # 1. 获取当前持仓
        current_positions = list(context.portfolio.positions.keys())
        
        # 2. 随机选取目标股票
        pool = context.pool
        if not pool:
            return
            
        num_to_select = min(len(pool), context.num_stocks)
        selected = random.sample(pool, num_to_select)
        
        # 3. 卖出不在 selected 中的持仓
        for code in current_positions:
            if code not in selected:
                context._engine.order_target(code, 0, reason="调仓卖出")
        
        # 4. 买入新选中的股票 (等权重)
        # 先计算当前总资产，假设全部资金用于买入
        total_val = context.portfolio.total_value
        target_val_per_stock = (total_val * 0.95) / num_to_select # 预留 5% 现金及手续费
        
        for code in selected:
            context._engine.order_target_value(code, target_val_per_stock, reason="随机买入/调仓")
                
    context.params["day_count"] += 1

if __name__ == "__main__":
    # 本地跑一个 2024 年的回测验证
    engine = BacktestEngine(
        start_date="2024-01-01",
        end_date="2024-12-31",
        init_cash=1000000.0,
        benchmark="sh000300", # 沪深300
    )
    engine.set_strategy(initialize, handle_data)
    
    print("开始回测...")
    result = engine.run()
    
    if "error" in result:
        print(f"回测失败: {result['error']}")
    else:
        m = result["metrics"]
        print("\n=== 回测结果 ===")
        print(f"起止日期: {result['config']['start_date']} ~ {result['config']['end_date']}")
        print(f"策略收益: {m['total_return']}%")
        print(f"基准收益: {m['benchmark_total_return']}%")
        print(f"最大回撤: {m['max_drawdown']}%")
        print(f"Sharpe: {m['sharpe']}")
        print(f"交易次数: {len(result['trades'])}")
