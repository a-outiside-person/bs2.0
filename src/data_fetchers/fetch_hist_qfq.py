"""
批量获取A股前复权历史日线数据（近20年）
从 all_stocks.csv 读取股票代码列表，逐一下载并保存为CSV
支持断点续传：跳过已下载的文件
"""
import os
import sys
import time
import akshare as ak
import pandas as pd
import requests

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 禁用所有代理，解决“开启/关闭代理”切换导致 requests 系统代理冲突而报 ProxyError 的问题
os.environ["no_proxy"] = "*"
os.environ["NO_PROXY"] = "*"

# 禁用 keep-alive 防止 RemoteDisconnected 报错
old_request = requests.Session.request
def new_request(self, method, url, **kwargs):
    kwargs.setdefault('headers', {})
    kwargs['headers']['Connection'] = 'close'
    kwargs['headers']['User-Agent'] = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'
    return old_request(self, method, url, **kwargs)
requests.Session.request = new_request

import config

def fetch_single_stock(symbol: str) -> pd.DataFrame | None:
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period=config.PERIOD,
                start_date=config.START_DATE,
                end_date=config.END_DATE,
                adjust=config.ADJUST,
            )
            return df
        except Exception as e:
            if attempt < config.MAX_RETRIES:
                wait_time = attempt * 5 + config.REQUEST_INTERVAL
                print(f"    [!] 第{attempt}次失败: {e}，{wait_time}秒后重试...")
                time.sleep(wait_time)
            else:
                print(f"    [x] 第{attempt}次失败，已放弃: {e}")
                return None

def fetch_all_stock_history():
    print("=" * 60)
    print("开始批量下载A股前复权历史日线数据")
    print(f"时间范围: {config.START_DATE} ~ {config.END_DATE}")
    print(f"复权方式: {config.ADJUST}")
    print("=" * 60)

    if not os.path.exists(config.STOCK_INFO_FILE):
        print(f"错误: 找不到股票信息文件 {config.STOCK_INFO_FILE}")
        print("请先运行 fetch_info.py 获取股票列表！")
        sys.exit(1)

    stock_df = pd.read_csv(config.STOCK_INFO_FILE, dtype={"code": str})
    code_col = None
    for col_name in ["code", "代码", "symbol"]:
        if col_name in stock_df.columns:
            code_col = col_name
            break
    if code_col is None:
        code_col = stock_df.columns[0]
        print(f"警告: 未找到标准列名，使用第一列 '{code_col}' 作为股票代码列")

    stock_codes = stock_df[code_col].astype(str).str.zfill(6).tolist()
    total = len(stock_codes)
    print(f"共 {total} 只股票待下载\n")

    os.makedirs(config.STOCK_HISTORY_DIR, exist_ok=True)

    success_count = 0
    skip_count = 0
    fail_count = 0
    failed_stocks = []

    for i, code in enumerate(stock_codes, 1):
        output_file = os.path.join(config.STOCK_HISTORY_DIR, f"{code}.csv")

        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            if file_size > 100:
                skip_count += 1
                print(f"[{i}/{total}] {code} - 已存在，跳过")
                continue

        print(f"[{i}/{total}] {code} - 正在下载...", end=" ")
        df = fetch_single_stock(code)

        if df is not None and not df.empty:
            df.to_csv(output_file, index=False, encoding="utf-8-sig")
            success_count += 1
            print(f"    [v] {len(df)} 条记录")
        elif df is not None and df.empty:
            success_count += 1
            df.to_csv(output_file, index=False, encoding="utf-8-sig")
            print(f"    [v] 空数据（可能已退市）")
        else:
            fail_count += 1
            failed_stocks.append(code)
            print(f"    [x] 下载失败")

        time.sleep(config.REQUEST_INTERVAL)

    print("\n" + "=" * 60)
    print("下载完成！汇总信息:")
    print(f"  成功: {success_count}")
    print(f"  跳过(已存在): {skip_count}")
    print(f"  失败: {fail_count}")
    if failed_stocks:
        print(f"  失败股票: {', '.join(failed_stocks[:20])}")
        if len(failed_stocks) > 20:
            print(f"           ... 共 {len(failed_stocks)} 只")
        fail_file = os.path.join(config.STOCK_HISTORY_DIR, "_failed_stocks.txt")
        with open(fail_file, "w", encoding="utf-8") as f:
            f.write("\n".join(failed_stocks))
        print(f"  失败列表已保存到: {fail_file}")
    print("=" * 60)

if __name__ == "__main__":
    fetch_all_stock_history()
