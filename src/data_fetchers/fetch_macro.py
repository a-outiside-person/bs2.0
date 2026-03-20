import akshare as ak
import pandas as pd
import os
import sys
from datetime import datetime
import time

# 确保项目所在目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

def fetch_indicator(func, name, out_dir, **kwargs):
    print(f"Fetching {name}...")
    try:
        df = func(**kwargs)
        if df is not None and not df.empty:
            file_path = os.path.join(out_dir, f"{name}.csv")
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
            print(f"Saved {name} to {file_path}")
            return df
        else:
            print(f"No data returned for {name}")
    except Exception as e:
        print(f"Error fetching {name}: {e}")
    return None

def fetch_bond_yield_sequence(start_year, end_year, out_dir):
    print("Fetching Bond Yield (last 10 years)...")
    all_data = []
    
    for year in range(start_year, end_year + 1):
        s_date = f"{year}0101"
        e_date = f"{year}1231"
        if year == datetime.now().year:
            e_date = datetime.now().strftime("%Y%m%d")
            
        print(f"  Fetching bond yield for {year}...")
        try:
            df = ak.bond_china_yield(start_date=s_date, end_date=e_date)
            if df is not None and not df.empty:
                all_data.append(df)
            time.sleep(1)
        except Exception as e:
            print(f"  Error fetching bond yield for {year}: {e}")
            
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        combined_df.drop_duplicates(inplace=True)
        file_path = os.path.join(out_dir, "bond_yield.csv")
        combined_df.to_csv(file_path, index=False, encoding='utf-8-sig')
        print(f"Saved combined bond yield to {file_path}")
        return combined_df
    return None

def main():
    base_data_dir = config.MACRO_DIR
    ensure_dir(base_data_dir)
    
    current_year = datetime.now().year
    start_year = current_year - 10
    
    indicators = {
        "gdp": (ak.macro_china_gdp, {}),
        "cpi": (ak.macro_china_cpi_monthly, {}),
        "ppi": (ak.macro_china_ppi_yearly, {}),
        "pmi": (ak.macro_china_pmi, {}),
        "m2": (ak.macro_china_money_supply, {}),
        "social_financing": (ak.macro_china_shrzgm, {}),
    }
    
    for name, (func, params) in indicators.items():
        fetch_indicator(func, name, base_data_dir, **params)
    
    fetch_bond_yield_sequence(start_year, current_year, base_data_dir)

if __name__ == "__main__":
    main()
