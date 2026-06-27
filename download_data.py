"""
一键下载沪深300全量历史数据到 data/all_stocks.csv
数据源: Tushare（大赛官方合作平台）
"""

import os
import sys
import logging

sys.path.insert(0, os.path.dirname(__file__))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# 设置 Token
# Token should be set via environment variable before running this script
# os.environ["TUSHARE_TOKEN"] = "your_token_here"

from config import DATA_DIR, STOCK_DATA_PATH
from data_loader import load_stock_data


def main():
    print("=" * 60)
    print("BDC2026 数据下载")
    print("=" * 60)

    df = load_stock_data(
        start_date="20150101",
        end_date="20260628",
        use_cache=False,  # 强制重新下载
        fetch_aux=True,   # 获取资金流向/融资融券/北向资金/估值
    )

    print(f"\n[OK] data download complete!")
    print(f"   File: {STOCK_DATA_PATH}")
    print(f"   Rows: {len(df):,}")
    print(f"   Stocks: {df['code'].nunique()}")
    print(f"   Date range: {df['date'].min().date()} ~ {df['date'].max().date()}")
    print(f"   Columns: {len(df.columns)}")
    print(f"   Column names: {list(df.columns)[:20]}...")


if __name__ == "__main__":
    main()
