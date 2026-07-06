"""
=============================================================================
数据加载与预处理模块 — Tushare 数据管线
=============================================================================
- 获取沪深300成分股日线 + 复权因子 + 资金流向 + 融资融券 + 北向资金 + 基本面
- 数据清洗：缺失值、异常值、停牌处理
- 计算后复权价格（保证收益率计算准确性）
- 构建未来一周收益率标签
=============================================================================
"""

import os
import time
import logging
from pathlib import Path
from typing import Optional, List
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    DATA_DIR, RAW_DIR, STOCK_DATA_PATH, TUSHARE_CONFIG,
    DATE_COL, CODE_COL, FORWARD_DAYS, MIN_HISTORY_DAYS,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Tushare API 初始化
# ============================================================================

def _get_token() -> str:
    """获取 Tushare Token。"""
    token = os.environ.get(TUSHARE_CONFIG["token_env"], "")
    if not token:
        raise RuntimeError(
            "未找到 TUSHARE_TOKEN 环境变量。\n"
            "请先设置: set TUSHARE_TOKEN=your_token (Windows)\n"
            "或: export TUSHARE_TOKEN=your_token (Linux/Mac)\n"
            "Token 获取: tushare.pro → 个人中心 → 账号与TOKEN"
        )
    return token


def _init_pro(max_retries: int = 3):
    """初始化 Tushare Pro API，带重试。"""
    import tushare as ts

    token = _get_token()
    ts.set_token(token)
    pro = ts.pro_api()

    for i in range(max_retries):
        try:
            df = pro.daily(ts_code="000001.SZ", start_date="20250101", end_date="20250105")
            if df is not None and len(df) > 0:
                logger.info("Tushare API 连接成功")
                return pro
        except Exception as e:
            if i < max_retries - 1:
                logger.warning(f"连接失败 ({e})，重试 ({i+2}/{max_retries})...")
                time.sleep(2.0)
            else:
                raise RuntimeError(f"Tushare API 连接失败: {e}")


# ============================================================================
# 成分股获取
# ============================================================================

def _get_hs300_codes(pro) -> List[str]:
    """获取最新一期沪深300成分股 ts_code 列表（如 000001.SZ）。"""
    logger.info("获取沪深300成分股...")
    try:
        # 尝试 index_weight 接口
        df = pro.index_weight(
            index_code="000300.SH",
            start_date="20260101",
            end_date="20260630",
        )
        if df is not None and len(df) > 0:
            codes = sorted(df["con_code"].unique().tolist())
            logger.info(f"index_weight 接口获取到 {len(codes)} 只成分股")
            return codes
    except Exception as e:
        logger.warning(f"index_weight 失败: {e}")

    # 回退：hs300 成分股接口
    try:
        df = pro.hs300(start_date="20260601", end_date="20260610")
        if df is not None and len(df) > 0:
            codes = sorted(df["ts_code"].unique().tolist())
            logger.info(f"hs300 接口获取到 {len(codes)} 只成分股")
            return codes
    except Exception:
        pass

    # 最终回退：获取全部A股
    logger.warning("使用全A股回退方案...")
    df = pro.stock_basic(exchange="", list_status="L",
                         fields="ts_code,symbol,name")
    valid = df[df["ts_code"].str.match(
        r"^(000|002|003|300|301|600|601|603|605|688)\d{3}\.(SZ|SH)$"
    )]
    codes = sorted(valid["ts_code"].tolist())
    logger.info(f"全A股回退: {len(codes)} 只")
    return codes


# ============================================================================
# 批量获取数据
# ============================================================================

def _fetch_batch(pro, fetch_func, ts_codes: List[str], desc: str,
                 batch_size: int = None, sleep: float = None, **kwargs):
    """通用批量数据获取。"""
    batch_size = batch_size or TUSHARE_CONFIG["batch_size"]
    sleep = sleep or TUSHARE_CONFIG["sleep_per_batch"]
    all_dfs = []
    total = (len(ts_codes) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(ts_codes), batch_size), total=total, desc=desc):
        batch = ts_codes[i:i + batch_size]
        ts_str = ",".join(batch)
        try:
            df = fetch_func(pro, ts_str, **kwargs)
            if df is not None and len(df) > 0:
                all_dfs.append(df)
        except Exception as e:
            # 逐只重试
            for code in batch:
                try:
                    df = fetch_func(pro, code, **kwargs)
                    if df is not None and len(df) > 0:
                        all_dfs.append(df)
                except Exception:
                    pass
                time.sleep(0.15)
        time.sleep(sleep)

    if not all_dfs:
        raise RuntimeError(f"{desc}: 未能获取任何数据")
    return pd.concat(all_dfs, ignore_index=True)


def _fetch_daily(pro, ts_str: str, start: str, end: str):
    """获取日线数据。"""
    return pro.daily(
        ts_code=ts_str, start_date=start, end_date=end,
        fields="ts_code,trade_date,open,high,low,close,pre_close,change,pct_chg,vol,amount",
    )


def _fetch_adj_factor(pro, ts_str: str, start: str, end: str):
    """获取复权因子。"""
    return pro.adj_factor(ts_code=ts_str, start_date=start, end_date=end)


def _fetch_moneyflow(pro, ts_str: str, start: str, end: str):
    """获取资金流向。"""
    try:
        return pro.moneyflow(
            ts_code=ts_str, start_date=start, end_date=end,
            fields="ts_code,trade_date,buy_sm_vol,sell_sm_vol,buy_md_vol,sell_md_vol,"
                   "buy_lg_vol,sell_lg_vol,buy_elg_vol,sell_elg_vol,net_mf_vol,net_mf_amount",
        )
    except Exception:
        return None


def _fetch_daily_basic(pro, ts_str: str, start: str, end: str):
    """获取估值数据（PE/PB/市值/换手率等）。"""
    try:
        return pro.daily_basic(
            ts_code=ts_str, start_date=start, end_date=end,
            fields="ts_code,trade_date,turnover_rate,turnover_rate_f,volume_ratio,"
                   "pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_share,float_share,"
                   "free_share,total_mv,circ_mv",
        )
    except Exception:
        return None


def _fetch_margin(pro, ts_str: str, start: str, end: str):
    """获取融资融券明细。"""
    try:
        return pro.margin_detail(
            ts_code=ts_str, start_date=start, end_date=end,
            fields="ts_code,trade_date,rzye,rqye,rzmre,rqyl,rqchl",
        )
    except Exception:
        return None


def _fetch_hk_hold(pro, ts_str: str, start: str, end: str):
    """获取北向资金持股。"""
    try:
        return pro.hk_hold(
            ts_code=ts_str, start_date=start, end_date=end,
            fields="ts_code,trade_date,vol,ratio",
        )
    except Exception:
        return None


# ============================================================================
# 数据整合
# ============================================================================

def _build_adjusted_price(daily_df: pd.DataFrame, adj_df: pd.DataFrame) -> pd.DataFrame:
    """合并日线与复权因子，计算后复权价格。"""
    df = daily_df.merge(
        adj_df[["ts_code", "trade_date", "adj_factor"]],
        on=["ts_code", "trade_date"], how="left"
    )
    df["adj_factor"] = df.groupby("ts_code")["adj_factor"].ffill().fillna(1.0)
    latest_adj = df.groupby("ts_code")["adj_factor"].transform("max")
    ratio = df["adj_factor"] / latest_adj.replace(0, 1.0)

    for col in ["open", "high", "low", "close", "pre_close"]:
        if col in df.columns:
            df[col] = (df[col] / ratio.replace(0, np.nan)).fillna(df[col])

    return df.drop(columns=["adj_factor"], errors="ignore")


def _merge_aux_data(main_df: pd.DataFrame, aux_dfs: dict) -> pd.DataFrame:
    """将资金流向、估值、融资融券、北向资金等合并到主表。"""
    _COLUMN_RENAME = {
        "hk_hold": {"vol": "hk_vol"},
    }
    for name, aux_df in aux_dfs.items():
        if aux_df is None or len(aux_df) == 0:
            continue
        if name in _COLUMN_RENAME:
            aux_df = aux_df.rename(columns=_COLUMN_RENAME[name])
        aux_df["trade_date"] = pd.to_datetime(aux_df["trade_date"])
        main_df = main_df.merge(aux_df, on=["ts_code", "trade_date"], how="left")
    return main_df


# ============================================================================
# 主数据加载函数
# ============================================================================

def load_stock_data(
    start_date: str = None,
    end_date: str = None,
    use_cache: bool = True,
    fetch_aux: bool = True,
) -> pd.DataFrame:
    """
    加载完整的沪深300历史数据（后复权 + 辅助数据）。

    Args:
        start_date: 起始日期 "YYYYMMDD"
        end_date: 截止日期 "YYYYMMDD"
        use_cache: 是否使用本地缓存
        fetch_aux: 是否获取资金流向/融资融券/北向资金/估值数据

    Returns:
        DataFrame with columns:
            date, code, open, high, low, close, volume, amount, pre_close, pct_chg,
            [moneyflow fields], [daily_basic fields], [margin fields], [hk_hold fields]
    """
    start_date = start_date or TUSHARE_CONFIG["start_date"]
    end_date = end_date or TUSHARE_CONFIG["end_date"]

    # 缓存检查
    cache_path = DATA_DIR / f"hs300_full_{start_date}_{end_date}.pkl"
    if use_cache and cache_path.exists():
        logger.info(f"从缓存加载: {cache_path}")
        return pd.read_pickle(cache_path)

    # 已有 all_stocks.csv 则直接加载
    if STOCK_DATA_PATH.exists():
        logger.info(f"从 {STOCK_DATA_PATH} 加载数据...")
        df = pd.read_csv(STOCK_DATA_PATH, parse_dates=[DATE_COL])
        df = _normalize_df(df)
        logger.info(f"加载完成: {df[CODE_COL].nunique()} 只股票, {len(df)} 行")
        return df

    # ---- 在线获取 ----
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    pro = _init_pro()

    # 获取成分股
    ts_codes = _get_hs300_codes(pro)

    # 1. 日线数据
    logger.info(f"获取日线数据 ({start_date} ~ {end_date})...")
    daily_df = _fetch_batch(pro, _fetch_daily, ts_codes, "日线",
                            start=start_date, end=end_date)
    daily_df["trade_date"] = pd.to_datetime(daily_df["trade_date"])
    daily_df.to_csv(RAW_DIR / f"daily_{start_date}_{end_date}.csv", index=False)
    logger.info(f"日线: {len(daily_df)} 行, {daily_df['ts_code'].nunique()} 只")

    # 2. 复权因子
    logger.info("获取复权因子...")
    adj_df = _fetch_batch(pro, _fetch_adj_factor, ts_codes, "复权因子",
                          start=start_date, end=end_date)
    adj_df["trade_date"] = pd.to_datetime(adj_df["trade_date"])
    adj_df.to_csv(RAW_DIR / f"adj_{start_date}_{end_date}.csv", index=False)

    # 3. 计算后复权价格
    logger.info("计算后复权价格...")
    df = _build_adjusted_price(daily_df, adj_df)

    # 4. 辅助数据
    aux_dfs = {}
    if fetch_aux:
        for name, func, kwargs in [
            ("moneyflow", _fetch_moneyflow, {}),
            ("daily_basic", _fetch_daily_basic, {}),
            ("margin", _fetch_margin, {}),
            ("hk_hold", _fetch_hk_hold, {}),
        ]:
            try:
                logger.info(f"获取 {name}...")
                aux_dfs[name] = _fetch_batch(pro, func, ts_codes, name,
                                             start=start_date, end=end_date, **kwargs)
                aux_dfs[name]["trade_date"] = pd.to_datetime(aux_dfs[name]["trade_date"])
            except Exception as e:
                logger.warning(f"{name} 获取失败: {e}")
                aux_dfs[name] = None

        df = _merge_aux_data(df, aux_dfs)

    # 5. 格式化
    result = _format_output(df)

    # 保存
    result.to_pickle(cache_path)
    result.to_csv(STOCK_DATA_PATH, index=False)
    logger.info(f"数据已保存: {len(result)} 行, {result[CODE_COL].nunique()} 只股票")

    return result


# ============================================================================
# 数据格式化与清洗
# ============================================================================

def _format_output(df: pd.DataFrame) -> pd.DataFrame:
    """转换为项目统一格式。"""
    df = df.rename(columns={
        "trade_date": DATE_COL,
        "ts_code": CODE_COL,
        "vol": "volume",
    })
    # 去掉 .SZ/.SH 后缀
    df[CODE_COL] = df[CODE_COL].str.replace(".SZ", "").str.replace(".SH", "")
    df[CODE_COL] = df[CODE_COL].str.zfill(6)
    # 确保 date 为 datetime
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    # 排序
    df = df.sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)
    return df


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名和格式。"""
    date_aliases = {"trade_date": DATE_COL, "time": DATE_COL, "datetime": DATE_COL}
    code_aliases = {"ts_code": CODE_COL, "stock_code": CODE_COL, "symbol": CODE_COL}

    df = df.rename(columns={**date_aliases, **code_aliases})
    if DATE_COL in df.columns:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    if CODE_COL in df.columns:
        df[CODE_COL] = df[CODE_COL].astype(str).str.replace(".SZ", "").str.replace(".SH", "").str.zfill(6)
    df = df.sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)
    return df


# ============================================================================
# 数据清洗
# ============================================================================

def clean_and_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗：
    1. 移除价格 ≤ 0 的行
    2. 移除成交量 = 0 的行（停牌）
    3. 去除极端涨跌幅（>20%）
    4. 补充缺失的必要列
    5. 过滤历史数据不足的股票
    """
    df = df.copy()

    # 价格 > 0
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            df = df[df[col] > 0]

    # 成交量 > 0
    if "volume" in df.columns:
        df = df[df["volume"] > 0]

    # 涨跌幅过滤
    if "pre_close" in df.columns:
        change_pct = (df["close"] - df["pre_close"]) / df["pre_close"]
        df = df[change_pct.abs() <= 0.20]

    # 补充前收盘价
    if "pre_close" not in df.columns:
        df["pre_close"] = df.groupby(CODE_COL)["close"].shift(1)

    # 补充成交额
    if "amount" not in df.columns:
        df["amount"] = df["volume"] * df["close"]

    # 过滤历史数据不足的股票
    trade_days = df.groupby(CODE_COL).size()
    valid = trade_days[trade_days >= MIN_HISTORY_DAYS].index
    removed = len(trade_days) - len(valid)
    if removed > 0:
        logger.info(f"移除 {removed} 只历史数据不足 {MIN_HISTORY_DAYS} 天的股票")
    df = df[df[CODE_COL].isin(valid)]

    return df.reset_index(drop=True)


# ============================================================================
# 标签构建
# ============================================================================

def build_forward_return(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算未来 FORWARD_DAYS 交易日的收益率作为训练目标。

    训练标签: forward_return = close_{t+5} / close_t - 1.0
    使用后复权价格，收益率计算准确。

    同时计算组合评估收益率 forward_return_open（比赛公式）:
    R_i = (P_open(T+5) - P_open(T+1)) / P_open(T+1)
    T = 预测日，T+1开盘买入，T+5开盘卖出
    """
    df = df.copy().sort_values([CODE_COL, DATE_COL])

    # --- 训练标签: close-based forward return ---
    future_close = df.groupby(CODE_COL)["close"].shift(-FORWARD_DAYS)
    df["forward_return"] = (future_close / df["close"]) - 1.0
    df["forward_return"] = df["forward_return"].astype(np.float32)

    # --- 组合评估收益率: open-based forward return (比赛公式) ---
    # R_i = open_{t+5} / open_{t+1} - 1
    # 预测日 T: T+1 开盘买入，T+5 开盘卖出
    next_open = df.groupby(CODE_COL)["open"].shift(-1)
    future_open = df.groupby(CODE_COL)["open"].shift(-FORWARD_DAYS)
    df["forward_return_open"] = (future_open / next_open) - 1.0
    df["forward_return_open"] = df["forward_return_open"].astype(np.float32)

    return df


# ============================================================================
# 交易日工具
# ============================================================================

def get_trade_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    """获取所有交易日（排序去重）。"""
   return pd.DatetimeIndex(sorted(df[DATE_COL].unique()))


def get_current_hs300_stock_ids() -> set:
    """
    获取当前沪深300成分股代码集合。

    用于预测/回测时过滤已调出指数的股票，确保只选择有效成分股。

    Returns:
        set of str: 6位数字股票代码，如 {'000001', '600085', ...}
    """
    import tushare as ts

    token = os.environ.get(TUSHARE_CONFIG["token_env"], "")
    if not token:
        raise RuntimeError("未找到 TUSHARE_TOKEN 环境变量")

    ts.set_token(token)
    pro = ts.pro_api()

    try:
        df = pro.index_weight(
            index_code="000300.SH",
            start_date="20260601",
            end_date="20260731",
        )
        if df is not None and len(df) > 0:
            codes = df["con_code"].str.replace(".SZ", "").str.replace(".SH", "").str.zfill(6)
            return set(codes.unique().tolist())
    except Exception:
        pass

    try:
        df = pro.hs300(start_date="20260601", end_date="20260710")
        if df is not None and len(df) > 0:
            codes = df["ts_code"].str.replace(".SZ", "").str.replace(".SH", "").str.zfill(6)
            return set(codes.unique().tolist())
    except Exception:
        pass

    raise RuntimeError("无法获取沪深300成分股列表")


def get_weekly_prediction_dates(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> List[pd.Timestamp]:
    """
    获取需要预测的周度日期列表。
    取每周最后一个交易日（通常为周五）作为预测日。
    """
    all_dates = get_trade_dates(df)
    if start_date:
        all_dates = all_dates[all_dates >= pd.Timestamp(start_date)]
    if end_date:
        all_dates = all_dates[all_dates <= pd.Timestamp(end_date)]

    weekly = []
    for dt in all_dates:
        if dt.dayofweek == 4:  # 周五
            weekly.append(dt)

    if not weekly:
        s = pd.Series(all_dates, index=all_dates)
        weekly = [pd.Timestamp(d) for d in
                  s.groupby(pd.Grouper(freq="W")).last().dropna().values]

    return weekly
