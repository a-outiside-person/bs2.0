"""
数据加载器 — 从本地 CSV 文件加载行情、指数、分红、股票信息
"""
import os
import pandas as pd
from functools import lru_cache

# ---- 路径配置 ----
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DATA_DIR = os.path.join(_BASE_DIR, "data")

QFQ_DIR = os.path.join(_DATA_DIR, "stock_history_qfq")
RAW_DIR = os.path.join(_DATA_DIR, "stock_history_raw")
DIV_DIR = os.path.join(_DATA_DIR, "stock_dividends")
INDEX_DIR = os.path.join(_DATA_DIR, "stock_index")
INFO_FILE = os.path.join(_DATA_DIR, "stock_info", "all_stocks.csv")


def _normalize_code(code: str) -> str:
    """统一股票代码为6位纯数字字符串"""
    code = str(code).strip()
    # 去掉可能的 sz./sh. 前缀
    for prefix in ("sz.", "sh.", "sz", "sh"):
        if code.lower().startswith(prefix):
            code = code[len(prefix):]
    return code.zfill(6)


@lru_cache(maxsize=256)
def load_stock_data(code: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    加载单只股票前复权日线数据
    返回列: date, open, close, high, low, volume, amount, pct_chg, turnover
    """
    code = _normalize_code(code)
    filepath = os.path.join(QFQ_DIR, f"{code}.csv")
    if not os.path.exists(filepath):
        return pd.DataFrame()

    df = pd.read_csv(filepath, encoding="utf-8-sig")
    # 统一列名
    col_map = {
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "涨跌幅": "pct_chg", "换手率": "turnover",
        "振幅": "amplitude", "涨跌额": "change",
    }
    df.rename(columns=col_map, inplace=True)
    if "date" not in df.columns:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"], format='mixed')
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 过滤日期范围
    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df.reset_index(drop=True)


@lru_cache(maxsize=256)
def load_stock_data_raw(code: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    加载单只股票不复权日线数据 (用于真实回测撮合)
    返回列: date, open, close, high, low, volume, amount, pct_chg, turnover
    """
    code = _normalize_code(code)
    filepath = os.path.join(RAW_DIR, f"{code}.csv")
    if not os.path.exists(filepath):
        return pd.DataFrame()

    df = pd.read_csv(filepath, encoding="utf-8-sig")
    col_map = {
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume",
        "成交额": "amount", "涨跌幅": "pct_chg", "换手率": "turnover",
        "振幅": "amplitude", "涨跌额": "change",
    }
    df.rename(columns=col_map, inplace=True)
    if "date" not in df.columns:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"], format='mixed')
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df.reset_index(drop=True)


@lru_cache(maxsize=16)
def load_index_data(index_code: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    加载基准指数日线
    index_code: 如 'sh000300', 'sh000001'
    返回列: date, open, high, low, close, volume
    """
    filepath = os.path.join(INDEX_DIR, f"{index_code}.csv")
    if not os.path.exists(filepath):
        return pd.DataFrame()

    df = pd.read_csv(filepath, encoding="utf-8-sig")
    col_map = {
        "日期": "date", "开盘": "open", "最高": "high",
        "最低": "low", "收盘": "close", "成交量": "volume",
    }
    df.rename(columns=col_map, inplace=True)
    df["date"] = pd.to_datetime(df["date"], format='mixed')
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    return df.reset_index(drop=True)


@lru_cache(maxsize=256)
def load_dividend_data(code: str) -> pd.DataFrame:
    """
    加载分红送转数据
    返回列: announce_date, bonus_shares, convert_shares, dividend, progress,
            ex_date, record_date, listing_date
    """
    code = _normalize_code(code)
    filepath = os.path.join(DIV_DIR, f"{code}.csv")
    if not os.path.exists(filepath):
        return pd.DataFrame()

    try:
        df = pd.read_csv(filepath, encoding="utf-8-sig")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()
    col_map = {
        "公告日期": "announce_date", "送股": "bonus_shares",
        "转增": "convert_shares", "派息": "dividend",
        "进度": "progress", "除权除息日": "ex_date",
        "股权登记日": "record_date", "红股上市日": "listing_date",
    }
    df.rename(columns=col_map, inplace=True)

    # 仅保留"实施"的分红
    if "progress" in df.columns:
        df = df[df["progress"] == "实施"].copy()

    # 解析日期
    for col in ["announce_date", "ex_date", "record_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", format='mixed')

    return df.reset_index(drop=True)


@lru_cache(maxsize=1)
def load_all_stocks() -> pd.DataFrame:
    """加载股票代码表, 确保有: code, name"""
    df = pd.read_csv(INFO_FILE, encoding="utf-8-sig", dtype={"股票代码": str, "code": str})
    if '股票代码' in df.columns:
        df['code'] = df['股票代码']
    if '股票名称' in df.columns:
        df['name'] = df['股票名称']
    df["code"] = df["code"].apply(lambda x: str(x).zfill(6))
    return df


@lru_cache(maxsize=1)
def get_trading_dates(start_date: str = None, end_date: str = None) -> list:
    """从上证指数推导交易日历"""
    idx = load_index_data("sh000001", start_date, end_date)
    if idx.empty:
        return []
    return idx["date"].tolist()


def get_stock_pool(
    include_st: bool = False,
    check_exists: bool = True,
    limit: int = 0
) -> list:
    """
    获取初始股票池
    :param include_st: 是否包含 ST 股票
    :param check_exists: 是否检查本地是否存在行情文件
    :param limit: 限制返回数量 (调试用)
    :return: 股票代码列表
    """
    df = load_all_stocks()
    codes = df["code"].tolist()
    names = df["name"].tolist()
    
    pool = []
    for i, code in enumerate(codes):
        name = names[i]
        
        # ST 过滤
        if not include_st:
            if "ST" in name.upper():
                continue
                
        # 文件存在检查 (检查前复权目录)
        if check_exists:
            path = os.path.join(QFQ_DIR, f"{code}.csv")
            if not os.path.exists(path):
                continue
        
        pool.append(code)
        if limit > 0 and len(pool) >= limit:
            break
            
    return pool
