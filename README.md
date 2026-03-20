# A股数据采集系统 技术文档

## 项目概述

本项目通过 [akshare](https://github.com/akfamily/akshare) 和 [baostock](http://baostock.com/) 库获取中国A股市场所有股票的基本信息和近 **20年前复权/不复权日线历史数据**，以及基本面数据、宏观经济数据、股吧评论数据等，保存为 CSV 文件供后续量化分析使用。

## 目录结构

```text
bs2.0/
├── data/                       # 存放所有爬取生成的数据文件
│   ├── stock_info/             # 存放基础字典: all_stocks.csv
│   ├── stock_history/          # akshare获取的复权日线行情数据
│   ├── stock_history_raw/      # baostock获取的不复权历史数据
│   ├── stock_dividends/        # 分红详情数据
│   ├── stock_fundamentals/     # 年报/基本面数据
│   ├── macro_economy/          # 宏观经济数据
│   └── guba_comments/          # 情感数据，如股吧评论保存
├── src/                        # 爬虫源码存放目录
│   ├── config.py               # 全局统一配置文件 (统一管理数据路径及API参数)
│   ├── fetch_info.py           # 下载股票列表
│   ├── fetch_hist_qfq.py       # 获取前复权历史数据
│   ├── fetch_hist_raw.py       # 获取不复权历史数据
│   ├── fetch_dividends.py      # 获取分红数据
│   ├── fetch_fundamentals.py   # 获取基本面数据
│   ├── fetch_macro.py          # 获取宏观经济数据
│   └── fetch_comments.py       # 获取股吧评论
├── tests/                      # 测试类脚本
├── README.md                   # 本文档
└── requirements.txt            # 项目依赖列表
```

## 环境依赖

- 推荐使用 conda 环境运行 (如 `gpu_torch` )
```bash
pip install -r requirements.txt
```

核心依赖包：
- **Python**: >= 3.10
- **akshare**: >= 1.10
- **baostock**: >= 0.8.8
- **pandas**: >= 1.5
- **beautifulsoup4**, **requests**, **tqdm**

## 使用方法

> **注意：所有脚本均统一依赖 `src/config.py` 中的路径配置，获取的所有数据将妥善储存在项目级 `data/` 目录下。**

### 第一步：获取股票基本信息 (必须优先执行)

```bash
python src/fetch_info.py
```
- 输出文件：`data/stock_info/all_stocks.csv`
- 此文件是后续下载个股历史数据、基本面、分红信息的股票池依据。

### 第二步：批量下载历史日线数据及其他功能数据

您可以选择自己想要获取的数据执行脚本（全部支持断点续传）：
```bash
# 获取前复权历史K线 (akshare)
python src/fetch_hist_qfq.py

# 获取不复权原始K线 (baostock)
python src/fetch_hist_raw.py

# 获取历史分红明细
python src/fetch_dividends.py

# 获取股票年报基本面
python src/fetch_fundamentals.py

# 获取宏观经济指标与国债收益率
python src/fetch_macro.py

# 爬取东方财富股吧帖子数据
python src/fetch_comments.py
```

## 特性

- **全局统一配置**：仅需在 `src/config.py` 中修改参数，全项目生效。
- **断点续传**：所有历史数据下载任务中断后均可重新运行，自动跳过已有文件。
- **失败重试**：单只股票下载失败自动实施指数退避策略重试。

## 注意事项

1. **耗时与网络**：全量下载约 5000 只股票的历史日线或基础指标往往需要 **数十分钟至几小时** 不等。请务必保持网络畅通。
2. **频率限制**：配置中已默认加入 `REQUEST_INTERVAL` 的请求间隔参数以防封IP。
3. **磁盘空间**：日线明细全量（复权+不复权）加起来约占用 **数 GB** 空间，请确保存放盘空间充足。
