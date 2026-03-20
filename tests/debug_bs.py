import baostock as bs
import pandas as pd

lg = bs.login()
print(f"login error_code: {lg.error_code}")
print(f"login error_msg: {lg.error_msg}")

rs = bs.query_history_k_data_plus(
    "sz.000001",
    fields="date,close,totalShare,floatShare,totalMv,floatMv,turn",
    start_date="2000-01-01",
    end_date="2025-01-01",
    frequency="d",
    adjustflag="3"
)

print(f"query error_code: {rs.error_code}")
print(f"query error_msg: {rs.error_msg}")
print(f"query fields: {rs.fields}")

data = []
while rs.next():
    data.append(rs.get_row_data())

print(f"data length: {len(data)}")

bs.logout()
