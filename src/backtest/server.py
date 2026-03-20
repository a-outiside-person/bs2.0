"""
回测系统 Web 服务
Flask 后端，提供回测 API 和前端页面
"""
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from flask import Flask, render_template, request, jsonify
from src.backtest.engine import BacktestEngine
from src.backtest.api import _set_engine

app = Flask(__name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "static"),
)

# ---- 可用策略注册表 ----
STRATEGIES = {}


def _register_strategies():
    """注册内置策略"""
    from src.strategies.double_ma import initialize as dma_init, handle_data as dma_handle
    STRATEGIES["double_ma"] = {
        "name": "双均线策略",
        "desc": "MA5/MA20 均线交叉, 标的: 000001 (平安银行)",
        "initialize": dma_init,
        "handle_data": dma_handle,
    }

    from src.strategies.monkey_darts import initialize as monkey_init, handle_data as monkey_handle
    STRATEGIES["monkey_darts"] = {
        "name": "猴子掷飞镖策略",
        "desc": "随机从全市场(剔除ST/停牌)选取 20 只股票, 等权重持仓, 每 20 交易日调仓一次。",
        "initialize": monkey_init,
        "handle_data": monkey_handle,
    }

    from src.strategies.TF_hs300_strategy import initialize as tf_init, handle_data as tf_handle
    STRATEGIES["tf_hs300"] = {
        "name": "Transformer 沪深300选股策略",
        "desc": "基于 Transformer 模型预测未来 15 天收盘价，综合预期涨幅和趋势稳定性打分，选取 Top 20 个股。",
        "initialize": tf_init,
        "handle_data": tf_handle,
    }

_register_strategies()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/strategies")
def get_strategies():
    result = []
    for key, val in STRATEGIES.items():
        result.append({"key": key, "name": val["name"], "desc": val["desc"]})
    return jsonify(result)


@app.route("/api/backtest", methods=["POST"])
def run_backtest():
    data = request.json or {}
    strategy_key = data.get("strategy", "double_ma")
    start_date = data.get("start_date", "2025-08-01")
    end_date = data.get("end_date", "2026-02-01")
    init_cash = float(data.get("init_cash", 100000))
    benchmark = data.get("benchmark", "sh000300")
    
    # 新增参数
    slippage = float(data.get("slippage", 0.002))
    commission_rate = float(data.get("commission_rate", 0.0003))
    min_commission = float(data.get("min_commission", 5.0))
    stamp_tax_rate = float(data.get("stamp_tax_rate", 0.0005))
    transfer_fee_rate = float(data.get("transfer_fee_rate", 0.00002))

    if strategy_key not in STRATEGIES:
        return jsonify({"error": f"未知策略: {strategy_key}"}), 400

    strat = STRATEGIES[strategy_key]

    engine = BacktestEngine(
        start_date=start_date,
        end_date=end_date,
        init_cash=init_cash,
        benchmark=benchmark,
        slippage=slippage,
        commission_rate=commission_rate,
        min_commission=min_commission,
        stamp_tax_rate=stamp_tax_rate,
        transfer_fee_rate=transfer_fee_rate,
    )
    _set_engine(engine)
    engine.set_strategy(strat["initialize"], strat["handle_data"])

    result = engine.run()

    return jsonify(result)


@app.route("/api/benchmarks")
def get_benchmarks():
    benchmarks = [
        {"key": "sh000300", "name": "沪深300"},
        {"key": "sz399001", "name": "深证成指"},
        {"key": "sh000905", "name": "中证500"},
        {"key": "sh000852", "name": "中证1000"},
        {"key": "sh000001", "name": "上证指数"},
    ]
    return jsonify(benchmarks)


if __name__ == "__main__":
    print("=" * 50)
    print("  回测系统 Web 服务启动中...")
    print("  访问: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host="0.0.0.0", port=5000)
