
import sys
import os
sys.path.insert(0, os.getcwd())

from src.backtest.engine import BacktestEngine
from src.backtest.strategies.double_ma import initialize, handle_data

engine = BacktestEngine(
    start_date="2016-02-01",
    end_date="2026-02-01",
    init_cash=100000,
    benchmark="sh000300",
)
engine.set_strategy(initialize, handle_data)
result = engine.run()

if "error" in result:
    print(f"Error: {result['error']}")
else:
    print(f"Total dates in result: {len(result['dates'])}")
    print(f"Total daily records: {len(result['daily_records'])}")
    print(f"First date: {result['dates'][0]}")
    print(f"Last date: {result['dates'][-1]}")
    print(f"Metrics n_days: {result['metrics']['n_days']}")
