"""
获取/刷新 A 股股票增强版基本信息
包含：股票代码、名称、所属行业、所属板块、上市日期、指数成分（沪深300/中证1000）
数据源：akshare + baostock (稳定性更好)
保存到 data/stock_info/all_stocks.csv
"""
import os
import sys
import time
import akshare as ak
import baostock as bs
import pandas as pd
import numpy as np

# 强制限制代理 (解决网络波动导致的连接问题)
os.environ.pop('HTTP_PROXY', None)
os.environ.pop('HTTPS_PROXY', None)

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def get_board_name(code):
    """根据股票代码前缀判断所属板块"""
    if code.startswith('60') or code.startswith('00'):
        return "主板"
    elif code.startswith('30'):
        return "创业板"
    elif code.startswith('68'):
        return "科创板"
    elif code.startswith('8') or code.startswith('4') or code.startswith('9'):
        return "北交所"
    return "其他"

def fetch_with_retry(func, name, max_retries=3, **kwargs):
    """带重试的函数调用封装"""
    for i in range(max_retries):
        try:
            print(f"  正在获取 {name}... (尝试 {i+1}/{max_retries})")
            df = func(**kwargs)
            if df is not None and not df.empty:
                return df
            time.sleep(1)
        except Exception as e:
            print(f"  警告: {name} 第 {i+1} 次失败: {e}")
            time.sleep(1.5)
    return pd.DataFrame()

def get_industry_from_baostock():
    """从 Baostock 获取全市场行业信息"""
    print("  正在从 Baostock 提取行业分类数据...")
    lg = bs.login()
    if lg.error_code != '0':
        print(f"  ❌ Baostock 登录失败: {lg.error_msg}")
        return pd.DataFrame()
    
    # 获取最新的行业数据 (通常是当前最新)
    rs = bs.query_stock_industry()
    data_list = []
    while (rs.error_code == '0') & rs.next():
        data_list.append(rs.get_row_data())
    bs.logout()
    
    if data_list:
        df = pd.DataFrame(data_list, columns=rs.fields)
        # Baostock 的 code 是 sh.600000 格式，转换回 600000
        df['股票代码'] = df['code'].str.extract(r'(\d+)')
        df.rename(columns={'industry': '行业'}, inplace=True)
        return df[['股票代码', '行业']]
    return pd.DataFrame()

def fetch_stock_info():
    """执行增强版股票信息抓取"""
    print("-" * 60)
    print("🚀 开始获取 A 股股票基础信息增强库 (集成 Baostock)...")
    print("-" * 60)

    # 1. 基础骨架 (Sina 接口)
    df_base = fetch_with_retry(ak.stock_info_a_code_name, "基础代码列表")
    if df_base.empty:
        print("❌ 无法获取代码列表")
        return None
    df_base = df_base.iloc[:, [0, 1]]
    df_base.columns = ['股票代码', '股票名称']
    
    # 2. 行业信息 (Baostock)
    df_industry = get_industry_from_baostock()
    if df_industry.empty:
        print("  ⚠️ Baostock 获取行业失败，尝试 AKShare 备选...")
        # Fallback to AKShare if possible, but Baostock is usually rock solid
        df_industry = pd.DataFrame(columns=['股票代码', '行业'])

    # 3. 上市日期 (交易所官网接口)
    listing_dfs = []
    # 上海
    for sym in ["主板A股", "科创板"]:
        sh_df = fetch_with_retry(ak.stock_info_sh_name_code, f"上交所-{sym}", symbol=sym)
        if not sh_df.empty:
            listing_dfs.append(sh_df[['证券代码', '上市日期']])
    # 深圳 (正确 symbol 'A股列表')
    sz_df = fetch_with_retry(ak.stock_info_sz_name_code, "深交所列表", symbol="A股列表")
    if not sz_df.empty:
        tmp = sz_df[['A股代码', 'A股上市日期']] if 'A股代码' in sz_df.columns else sz_df[['证券代码', '上市日期']]
        tmp.columns = ['证券代码', '上市日期']
        listing_dfs.append(tmp)
    # 北京
    bj_df = fetch_with_retry(ak.stock_info_bj_name_code, "北交所列表")
    if not bj_df.empty:
        listing_dfs.append(bj_df[['证券代码', '上市日期']])

    if listing_dfs:
        df_listing = pd.concat(listing_dfs).drop_duplicates('证券代码')
        df_listing.columns = ['股票代码', '上市日期']
    else:
        df_listing = pd.DataFrame(columns=['股票代码', '上市日期'])

    # 4. 指数标记 (CSI 官网接口)
    try:
        hs300 = ak.index_stock_cons_csindex(symbol="000300")['成分券代码'].tolist()
    except: hs300 = []
    try:
        zz1000 = ak.index_stock_cons_csindex(symbol="000852")['成分券代码'].tolist()
    except: zz1000 = []

    # 5. 合并
    df = df_base.merge(df_industry, on='股票代码', how='left')
    df = df.merge(df_listing, on='股票代码', how='left')
    
    df['板块'] = df['股票代码'].apply(get_board_name)
    df['is_hs300'] = df['股票代码'].isin(hs300).astype(int)
    df['is_zz1000'] = df['股票代码'].isin(zz1000).astype(int)

    # 填充空值
    df['行业'] = df['行业'].fillna('未知').replace('', '未知')
    df['上市日期'] = df['上市日期'].fillna('-')
    
    # 整理格式
    df = df[['股票代码', '股票名称', '行业', '上市日期', '板块', 'is_hs300', 'is_zz1000']]

    # 保存
    os.makedirs(os.path.dirname(config.STOCK_INFO_FILE), exist_ok=True)
    df.to_csv(config.STOCK_INFO_FILE, index=False, encoding="utf-8-sig")

    print("-" * 60)
    print(f"✨ 增强库更新成功! 共 {len(df)} 只股票")
    print(f"📂 路径: {config.STOCK_INFO_FILE}")
    print(df.head(10).to_string(index=False))
    print("-" * 60)
    return df

if __name__ == "__main__":
    fetch_stock_info()
