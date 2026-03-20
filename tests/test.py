import akshare as ak
df = ak.stock_value_em(symbol="000001")  # symbol 为股票代码，如 002044（中信证券）
print(df.head())  # 查看前几行数据