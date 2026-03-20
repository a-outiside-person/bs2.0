import requests
import pandas as pd
import time
import os
import sys
from pathlib import Path

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def fetch_dividend_details(stock_code):
    """
    使用 requests 爬取东方财富个股分红送配详细列表
    stock_code: 股票代码，如 '000001'
    """
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    
    params = {
        "reportName": "RPT_SHAREBONUS_DET",
        "columns": "ALL",
        "filter": f'(SECURITY_CODE="{stock_code}")',
        "pageSize": "500",
        "pageNumber": "1",
        "sortTypes": "-1",
        "sortColumns": "REPORT_DATE",
        "source": "WEB",
        "client": "WEB"
    }
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": f"https://data.eastmoney.com/yjfp/detail/{stock_code}.html"
    }
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data and data.get("result") and data["result"].get("data"):
            df = pd.DataFrame(data["result"]["data"])
            
            # 处理字段
            # 注意：公告日期优先取 NOTICE_DATE，如果没有则取 PLAN_NOTICE_DATE
            if "NOTICE_DATE" in df.columns:
                df["公告日期"] = df["NOTICE_DATE"].str.split(" ").str[0]
            elif "PLAN_NOTICE_DATE" in df.columns:
                df["公告日期"] = df["PLAN_NOTICE_DATE"].str.split(" ").str[0]
            else:
                df["公告日期"] = ""

            # 进度处理：通常显示为“实施分配”，“实施”即可
            df["进度"] = df["ASSIGN_PROGRESS"].apply(lambda x: "实施" if "实施" in str(x) else x)
            
            # 格式化日期
            date_cols = ["EX_DIVIDEND_DATE", "EQUITY_RECORD_DATE"]
            for col in date_cols:
                if col in df.columns:
                    df[col] = df[col].str.split(" ").str[0]
            
            # 填充缺失列
            df["红股上市日"] = ""
            
            # 映射列名
            column_mapping = {
                "BONUS_RATIO": "送股",
                "IT_RATIO": "转增",
                "PRETAX_BONUS_RMB": "派息",
                "EX_DIVIDEND_DATE": "除权除息日",
                "EQUITY_RECORD_DATE": "股权登记日"
            }
            
            df = df.rename(columns=column_mapping)
            
            # 最终需要的列
            final_cols = ["公告日期", "送股", "转增", "派息", "进度", "除权除息日", "股权登记日", "红股上市日"]
            
            # 补齐可能缺失的列并保证顺序
            for col in final_cols:
                if col not in df.columns:
                    df[col] = 0 if col in ["送股", "转增", "派息"] else ""
            
            # 填充数值列空值为 0
            for col in ["送股", "转增", "派息"]:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
            return df[final_cols]
        else:
            return pd.DataFrame()
            
    except Exception as e:
        print(f"  错误 (股票 {stock_code}): {e}")
        return pd.DataFrame()

def main():
    stock_info_path = config.STOCK_INFO_FILE
    output_dir = config.STOCK_DIV_DIR
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建目录: {output_dir}")
    
    # 读取股票列表
    try:
        stocks_df = pd.read_csv(stock_info_path, dtype={'code': str})
        stock_list = stocks_df['code'].tolist()
    except Exception as e:
        print(f"读取股票列表失败: {e}")
        return

    total = len(stock_list)
    print(f"共有 {total} 只股票待处理...")
    
    for i, code in enumerate(stock_list):
        output_file = os.path.join(output_dir, f"{code}.csv")
        
        # 断点续传逻辑
        if os.path.exists(output_file):
            # print(f"[{i+1}/{total}] {code} 已存在，跳过。")
            continue
            
        print(f"[{i+1}/{total}] 正在抓取 {code} ...")
        df = fetch_dividend_details(code)
        
        if not df.empty:
            df.to_csv(output_file, index=False, encoding="utf-8-sig")
            # print(f"  已保存。")
        else:
            # 创建空文件防止反复重复抓取无数据的股票
            with open(output_file, 'w', encoding='utf-8-sig') as f:
                f.write("公告日期,送股,转增,派息,进度,除权除息日,股权登记日,红股上市日\n")
            print(f"  无数据。")
            
        # 间隔 1 秒
        time.sleep(1)

if __name__ == "__main__":
    main()
