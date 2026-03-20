import pandas as pd
import os

file_path = r'c:\Users\21444\Desktop\code\bs2.0\data\stock_info\all_stocks.csv'

# Read the CSV - specify dtype for 股票代码 to prevent leading zero removal
df = pd.read_csv(file_path, dtype={'股票代码': str})

# Add '行业门类' (Industry Category) - 1st character
df['行业门类'] = df['行业'].str[0]

# Add '行业大类' (Industry Major Class) - first 2 characters
df['行业大类'] = df['行业'].str[:3]

# Ensure correct column order
new_order = ['股票代码', '股票名称', '行业', '行业门类', '行业大类', '上市日期', '板块', 'is_hs300', 'is_zz1000']
df = df[new_order]

# Ensure the '股票代码' is zero-padded to 6 digits (A-share standard)
df['股票代码'] = df['股票代码'].str.zfill(6)

# Save back to CSV
df.to_csv(file_path, index=False, encoding='utf-8-sig')

print(f"Updated {file_path}")
print(df.head())
