import akshare as ak

print("Testing dividend detail api...")
stock_history_dividend_detail_df = ak.stock_history_dividend_detail(symbol="000001", indicator="分红")
print(stock_history_dividend_detail_df)
