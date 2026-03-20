import os
import sys
import time
import logging
import pandas as pd
import akshare as ak

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

OUTPUT_DIR = config.STOCK_FUNDA_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(OUTPUT_DIR, "fetch.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

INDICATOR = "年报"

def get_full_symbol(code: str) -> str:
    prefix = code[0]
    if prefix in ("0", "3"):
        return f"{code}.SZ"
    elif prefix in ("6", "9"):
        return f"{code}.SH"
    elif prefix in ("8", "4"):
        return f"{code}.BJ"
    else:
        return f"{code}.SZ"

def fetch_one(stock_code: str) -> pd.DataFrame | None:
    full_symbol = get_full_symbol(stock_code)
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            df = ak.stock_financial_analysis_indicator_em(symbol=full_symbol, indicator=INDICATOR)
            return df
        except Exception as e:
            logger.warning(f"  [{stock_code}] 第 {attempt} 次请求失败: {e}")
            if attempt < config.MAX_RETRIES:
                time.sleep(2 * attempt)
    return None

def main():
    stocks = pd.read_csv(config.STOCK_INFO_FILE, dtype={"code": str})
    logger.info(f"共读取 {len(stocks)} 只股票，接口：{INDICATOR}")

    success, skip, fail = 0, 0, 0
    total = len(stocks)

    for idx, row in stocks.iterrows():
        code = str(row["code"]).zfill(6)
        name = row.get("name", "")
        out_path = os.path.join(OUTPUT_DIR, f"{code}.csv")

        if os.path.exists(out_path):
            logger.info(f"[{idx+1}/{total}] {code} {name} 已存在，跳过")
            skip += 1
            continue

        logger.info(f"[{idx+1}/{total}] 正在获取 {code} {name} ({get_full_symbol(code)}) ...")
        df = fetch_one(code)

        if df is None or df.empty:
            logger.error(f"  [{code}] 获取失败或数据为空，跳过")
            fail += 1
        else:
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            logger.info(f"  [{code}] 已保存 {len(df)} 行 → {out_path}")
            success += 1

        time.sleep(config.REQUEST_INTERVAL)

    logger.info(f"\n全部完成：成功={success}, 已跳过={skip}, 失败={fail}")

if __name__ == "__main__":
    main()
