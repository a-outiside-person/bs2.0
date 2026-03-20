# 本地回测系统 (src.backtest) 技术文档

本模块实现了一个类似聚宽 (JoinQuant) 风格的本地股票回测引擎。它支持逐日回测逻辑、分红送转自动处理、真实交易税费/滑点模拟，并提供完整的量化指标分析和 Web 可视化支持。

---

## 1. 模块架构概览

回测系统的核心逻辑分为四个层次：
1.  **数据层 (`data_loader.py`)**: 负责从本地 CSV 加载行情、指数及分红数据。
2.  **账户层 (`account.py`)**: 模拟真实券商账户，管理资金、持仓和交易成本。
3.  **核心引擎 (`engine.py`)**: 驱动回测循环，处理除权除息及策略调度。
4.  **接口层 (`api.py`)**: 为策略提供简洁的调用接口。

---

## 2. 文件详细说明

### 2.1 `account.py` (账户与持仓管理)
该文件定义了账户的基本数据结构和交易逻辑。

#### `Position` 类 (持仓对象)
*   **变量**:
    *   `code`: 股票代码。
    *   `amount`: 当前持仓数量。
    *   `avg_cost`: 平均买入成本价。
    *   `current_price`: 最新收盘价。
*   **方法**:
    *   `market_value`: 获取当前市值。
    *   `profit`: 获取浮动盈亏。
    *   `profit_pct`: 获取收益率百分比。

#### `CommissionModel` 类 (手续费模型)
*   **变量**:
    *   `commission_rate`: 佣金率（默认 0.00025）。
    *   `commission_min`: 单笔最低佣金（默认 5 元）。
    *   `stamp_tax_rate`: 印花税（默认 0.0005，仅卖出时收取）。
    *   `transfer_fee_rate`: 过户费（默认 0.00001）。
*   **方法**:
    *   `calc_buy_cost(amount, price)`: 计算买入成本（佣金 + 过户费）。
    *   `calc_sell_cost(amount, price)`: 计算卖出成本（佣金 + 印花税 + 过户费）。

#### `Account` 类 (核心账户)
*   **变量**:
    *   `cash`: 当前剩余现金。
    *   `positions`: 代码到 `Position` 对象的映射字典。
    *   `trades`: 历史交易记录列表（`TradeRecord`）。
    *   `daily_records`: 每日资产快照（用于计算净值曲线）。
*   **方法**:
    *   `total_value`: 总资产（现金 + 持仓市值）。
    *   `position_ratio`: 仓位比例。
    *   `buy/sell(...)`: 执行交易，自动扣除税费并处理 100 股整数限制。
    *   `update_prices(price_dict)`: 同步当日收盘价。

---

### 2.2 `engine.py` (回测核心引擎)
驱动策略逐日运行的主类。

#### `BacktestEngine` 类
*   **变量**:
    *   `context`: 策略运行上下文，存储自定义参数和组合信息。
    *   `data`: `DataProxy` 实例，提供给策略的行情接口。
    *   `_stock_cache_qfq`: 前复权行情缓存（用于选股信号）。
    *   `_stock_cache_raw`: 不复权行情缓存（用于真实价格成交）。
*   **核心方法**:
    *   `run()`: 启动回测。流程：数据预取 -> 策略初始化 -> 按交易日循环（分红结算 -> 策略执行 -> 价格更新 -> 快照记录） -> 绩效计算。
    *   `_process_dividends(date)`: 在除权日自动为账户派发现金红利或红股。
    *   `order/order_target(...)`: 内部成交逻辑，支持涨跌停无法成交的判断。

#### `DataProxy` 类
*   **方法**:
    *   `history(code, count, field)`: 获取历史序列数据。
    *   `__getitem__(code)`: 获取当日行情快照。

---

### 2.3 `api.py` (策略 API)
定义了策略中可直接调用的全局函数，增强其与商业平台的兼容性。

*   **核心函数**:
    *   `order(code, amount)`: 按股数下单。
    *   `order_value(code, value)`: 按金额下单。
    *   `order_target(code, amount)`: 调仓至目标数量。
    *   `get_price(code, count, end_date, field)`: 获取历史数据。
    *   `log(msg)`: 打印带回测时间戳的日志。

---

### 2.4 `data_loader.py` (数据加载层)
处理底层文件 IO 及数据标准化。

*   **函数**:
    *   `load_stock_data(...)`: 加载前复权行情（策略使用）。
    *   `load_stock_data_raw(...)`: 加载不复权行情（回测成交使用）。
    *   `load_dividend_data(code)`: 读取送转分红 CSV。
    *   `get_trading_dates(...)`: 从基准数据中推导交易日历。
    *   `get_stock_pool(...)`: 提供可交易股票的动态筛选。

---

### 2.5 `metrics.py` (绩效分析)
量化回测表现的数学模块。

*   **主要指标**:
    *   `total_return`: 累计收益率。
    *   `annual_return`: 年化收益率。
    *   `max_drawdown`: 最大回撤。
    *   `sharpe`: 夏普比率。
    *   `alpha/beta`: 阿尔法/贝塔系数。
    *   `win_rate`: 胜率（基于配对交易）。
    *   `turnover`: 年化换手率。

---

### 2.6 `server.py` (可视化服务)
提供 Web API 供前端网页运行回测并获取图表数据。

*   **路由**:
    *   `/api/strategies`: 返回已注册策略列表。
    *   `/api/backtest`: 接收回测参数并同步执行，返回 JSON 结果。

---

## 3. 每日回测循环详细流程

回测引擎的 `run()` 方法中采用逐日驱动模式，模拟真实的交易日运行。每个交易日的执行顺序如下：

1.  **分红结算 (`_process_dividends`)**:
    *   在策略逻辑执行前，检查当前日期是否为某持仓股票的“除权除息日”。
    *   如果是，自动进行现金分红（增加现金）和送转股（增加股数并调低平均成本），确保策略在开盘前看到的是调整后的最新资产状态。
2.  **调用策略接口 (`_handle_data_fn`)**:
    *   触发用户定义的 `handle_data(context, data)` 函数。
    *   策略通过 `data.history` 获取前复权序列，通过 `order/order_target` 向引擎下达买卖指令。
3.  **交易撮合与执行**:
    *   引擎接收到指令后，获取目标股票当日的 **不复权 (Raw)** 开盘价。
    *   检查是否存在涨停无法买入或跌停无法卖出的情况。
    *   应用 **滑点模型 (`SlippageModel`)** 计算最终成交价，计算包含 **佣金、过户费、印花税** 在内的交易成本。
    *   更新账户中的现金余额和各股票的持仓明细。
4.  **收盘市值更新 (`update_prices`)**:
    *   使用当日的 **不复权 (Raw)** 收盘价，刷新账户中所有存量持仓的当前估值。
5.  **记录每日快照 (`record_daily`)**:
    *   将收盘后的总资产（现金 + 持仓市值）、各股盈亏、仓位比例等数据持久化到 `daily_records` 序列中。
6.  **收集分析数据**:
    *   将每日净值与基准（沪深300等）进行对照，并推入收益序列，供最终绩效统计分析。
