"""
使用 baostock 批量获取 A 股 5000+ 股票近 20 年的历史行情数据
数据存放在 data/stock_history_raw 目录下
获取不复权原始数据, 支持断点续传(跳过已存在的文件)
"""
import baostock as bs
import pandas as pd
import os
import sys
import time
from datetime import datetime, timedelta

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# 修复Windows终端编码
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

INPUT_CSV = config.STOCK_INFO_FILE
SAVE_DIR = config.STOCK_RAW_DIR
START_DATE = config.BAOSTOCK_START_DATE
END_DATE = datetime.now().strftime("%Y-%m-%d")

os.makedirs(SAVE_DIR, exist_ok=True)

FIELDS = "date,open,high,low,close,volume,amount,adjustflag,turn,pctChg"
COL_NAMES = {
    "date": "日期", "open": "开盘", "high": "最高", "low": "最低",
    "close": "收盘", "volume": "成交量", "amount": "成交额",
    "adjustflag": "复权标志", "turn": "换手率", "pctChg": "涨跌幅",
}

def format_duration(seconds):
    return str(timedelta(seconds=int(seconds)))

def get_bs_code(code):
    if code.startswith(('60', '68', '90')):
        return f"sh.{code}"
    elif code.startswith(('00', '30', '20')):
        return f"sz.{code}"
    elif code.startswith(('8', '4')):
        return f"bj.{code}"
    else:
        return f"sh.{code}"

def download_all_stocks():
    if not os.path.exists(INPUT_CSV):
        print(f"错误: 找不到股票列表文件 {INPUT_CSV}")
        return

    stocks_df = pd.read_csv(INPUT_CSV, dtype={'code': str})
    total_count = len(stocks_df)
    
    existing_files = [f for f in os.listdir(SAVE_DIR) if f.endswith('.csv')]
    already_done_count = len(existing_files)
    to_download_count = total_count - already_done_count

    print(f"[{datetime.now().strftime('%H:%M:%S')}] 任务启动")
    print(f"总股数: {total_count}")
    print(f"已存在: {already_done_count}")
    print(f"需要下: {to_download_count}")
    print("-" * 50)

    bs.login()
    session_start_time = time.time()
    downloaded_this_session = 0

    try:
        for index, row in stocks_df.iterrows():
            code = str(row['code']).zfill(6)
            name = row['name']
            bs_code = get_bs_code(code)
            save_path = os.path.join(SAVE_DIR, f"{code}.csv")

            if os.path.exists(save_path):
                continue

            downloaded_this_session += 1
            elapsed = time.time() - session_start_time
            duration = format_duration(elapsed)
            current_idx = already_done_count + downloaded_this_session

            rs = bs.query_history_k_data_plus(
                bs_code, FIELDS, start_date=START_DATE, end_date=END_DATE,
                frequency="d", adjustflag="3"  # 3=不复权
            )

            if rs.error_code != '0':
                print(f"[{duration}][{current_idx}/{total_count}] {code} ({name}) 下载失败: {rs.error_msg}")
                continue

            data_list = []
            while rs.next():
                data_list.append(rs.get_row_data())

            if data_list:
                df = pd.DataFrame(data_list, columns=rs.fields)
                df.rename(columns=COL_NAMES, inplace=True)
                df.to_csv(save_path, index=False, encoding="utf-8-sig")
                row_count = len(df)
            else:
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write("date,msg\n,no_data")
                row_count = 0

            print(f"[{duration}][{current_idx}/{total_count}] {code} ({name}) - {row_count} 行")
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\n[!] 用户手动中断任务")
    except Exception as e:
        print(f"\n\n[!] 发生程序错误: {e}")
    finally:
        bs.logout()
        total_elapsed = time.time() - session_start_time
        print("-" * 50)
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 任务结束")
        print(f"本次下载: {downloaded_this_session} 只股票")
        print(f"本次耗时: {format_duration(total_elapsed)}")

if __name__ == "__main__":
    download_all_stocks()
