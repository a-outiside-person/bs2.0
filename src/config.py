"""
A股数据采集项目全局配置文件
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- 数据存放总目录 ----
DATA_DIR = os.path.join(BASE_DIR, "data")

# 各类数据专属存放目录
STOCK_INFO_DIR =     os.path.join(DATA_DIR, "stock_info")
STOCK_HISTORY_DIR =  os.path.join(DATA_DIR, "stock_history")        # 前复权日线
STOCK_RAW_DIR =      os.path.join(DATA_DIR, "stock_history_raw")    # 不复权原始日线
STOCK_DIV_DIR =      os.path.join(DATA_DIR, "stock_dividends")      # 分红信息
STOCK_FUNDA_DIR =    os.path.join(DATA_DIR, "stock_fundamentals")   # 基本面年报数据
MACRO_DIR =          os.path.join(DATA_DIR, "macro_economy", "china") # 宏观经济数据
COMMENTS_DIR =       os.path.join(DATA_DIR, "guba_comments")        # 股吧评论
INDEX_DIR =          os.path.join(DATA_DIR, "stock_index")                # 指数数据

# 核心股票列表文件路径 (所有脚本的第一步依赖)
STOCK_INFO_FILE = os.path.join(STOCK_INFO_DIR, "all_stocks.csv")

# ==================================
# API 请求默认参数设置
# ==================================

# 历史行情时间范围（近20年）
START_DATE = "20060221"
END_DATE = "20260221"
# baostock (格式不同: YYYY-MM-DD)
BAOSTOCK_START_DATE = "2006-01-01"

# akshare API 参数
PERIOD = "daily"       # K线周期，默认日线
ADJUST = "qfq"         # 复权方式，默认前复权

# 请求与重试配置
REQUEST_INTERVAL = 1.0 # 默认请求间隔（秒），避免被封IP
MAX_RETRIES = 3        # 失败最大重试次数


# ==================================
# 沪深300指数配置
# ==================================
INDEX_SYMBOL = ["sh000300", "sz399001", "sh000905", "sh000852", "sh000001"]  # 要获取的指数：沪深300，深证成指，中证500，中证1000，上证指数。
INDEX_START_DATE = "20060101"  # 指数数据开始日期
INDEX_END_DATE = "20260221"    # 指数数据结束日期
