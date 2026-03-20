import akshare as ak
import pandas as pd
import os
import sys

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import tqdm

for symbol in tqdm.tqdm(config.INDEX_SYMBOL):
    df = ak.stock_zh_index_daily(symbol=symbol)
    df = df.rename(columns={
        "date": "日期",
        "open": "开盘",
        "high": "最高",
        "low": "最低",
        "close": "收盘",
        "volume": "成交量"
    })
    df["日期"] = pd.to_datetime(df["日期"])
    df = df.sort_values("日期")
    df.to_csv(f"{config.INDEX_DIR}/{symbol}.csv", index=False, encoding="utf-8-sig")
    print(f"{symbol} 下载完成")
print(f"指数数据下载完成,共{len(config.INDEX_SYMBOL)}只,时间范围:{config.INDEX_START_DATE}~{config.INDEX_END_DATE},存放在{config.INDEX_DIR}文件夹中")