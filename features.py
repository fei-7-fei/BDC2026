"""
=============================================================================
特征工程模块 (~180维原始特征)
=============================================================================
设计原则：
- 所有特征仅使用历史和当前数据计算，严禁未来信息
- groupby + shift 确保每只股票独立计算
- 时间序列函数使用 pandas C-level rolling 操作（高性能）

特征分类：
1. 价格与收益率特征      ~30维
2. 成交量与换手率特征    ~20维
3. 资金流向特征          ~25维
4. 技术指标              ~45维
5. Alpha 因子            ~50维
6. 横截面特征            ~15维
7. 基本面与另类特征      ~15维
=============================================================================
"""

import pandas as pd
import numpy as np
import logging
from typing import List
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from config import CODE_COL, DATE_COL, FEATURE_PARAMS, LOOKBACK_WINDOW

logger = logging.getLogger(__name__)

# TA-Lib 可选导入
try:
    import talib
    HAS_TALIB = True
except ImportError:
    HAS_TALIB = False
    logger.info("TA-Lib 未安装，使用 numpy/pandas 回退实现")


# ============================================================================
# 安全 Groupby-Apply 工具
# ============================================================================

def _safe_groupby_apply(df: pd.DataFrame, func, func_name: str = "") -> pd.DataFrame:
    """安全的 groupby-apply，验证行数和顺序一致性。"""
    n_before = len(df)
    tag = "_safe_row_idx_"
    df[tag] = np.arange(n_before)
    codes = df[CODE_COL].values

    df = df.groupby(CODE_COL, group_keys=False).apply(func, include_groups=False)

    if len(df) != n_before:
        raise RuntimeError(
            f"[{func_name}] 行数不一致: {n_before} → {len(df)}"
        )
    if tag in df.columns:
        tag_diff = df[tag].diff().dropna()
        if (tag_diff < 0).any():
            raise RuntimeError(f"[{func_name}] 行顺序被打乱!")
        df = df.drop(columns=[tag])
    df[CODE_COL] = codes
    return df


# ============================================================================
# 向量化时间序列辅助函数
# ============================================================================

def _ts_mean(arr, w):
    return pd.Series(arr).rolling(w, min_periods=max(3, w // 2)).mean().values

def _ts_std(arr, w):
    return pd.Series(arr).rolling(w, min_periods=max(3, w // 2)).std().values

def _ts_sum(arr, w):
    return pd.Series(arr).rolling(w, min_periods=max(3, w // 2)).sum().values

def _ts_max(arr, w):
    return pd.Series(arr).rolling(w, min_periods=max(3, w // 2)).max().values

def _ts_min(arr, w):
    return pd.Series(arr).rolling(w, min_periods=max(3, w // 2)).min().values

def _ts_corr(a, b, w):
    return pd.Series(a).rolling(w, min_periods=max(3, w // 2)).corr(pd.Series(b)).values

def _ts_skew(arr, w):
    return pd.Series(arr).rolling(w, min_periods=5).skew().values

def _ts_kurt(arr, w):
    return pd.Series(arr).rolling(w, min_periods=5).kurt().values

def _safe_div(a, b, fill=0.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-12, a / b, fill)

def _rsi(close, w):
    """RSI (pandas ewm 向量化)。"""
    deltas = np.diff(close, prepend=close[0])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = pd.Series(gains).ewm(alpha=1.0 / w, adjust=False, min_periods=w).mean().values
    avg_loss = pd.Series(losses).ewm(alpha=1.0 / w, adjust=False, min_periods=w).mean().values
    rs = _safe_div(avg_gain, avg_loss, 1e12)
    return 100.0 - 100.0 / (1.0 + rs)


# ============================================================================
# 主特征工程入口
# ============================================================================

def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """从原始数据构建所有特征。"""
    logger.info("=== 开始特征工程 ===")
    df = df.copy().sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)

    logger.info("1/7 基础量计算...")
    df = _compute_basics(df)

    logger.info("2/7 价格与收益率特征...")
    df = _build_price_features(df)

    logger.info("3/7 成交量与换手率特征...")
    df = _build_volume_features(df)

    logger.info("4/7 资金流向特征...")
    df = _build_moneyflow_features(df)

    logger.info("5/7 技术指标...")
    df = _build_technical_features(df)

    logger.info("6/7 Alpha 因子...")
    df = _build_alpha_factors(df)

    logger.info("7/7 横截面 + 基本面特征...")
    df = _build_cross_sectional(df)
    df = _build_fundamental_features(df)

    # 清理
    feature_cols = _get_feature_columns(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols, how="all")

    logger.info(f"特征工程完成: {len(feature_cols)} 维特征")
    return df


def _get_feature_columns(df: pd.DataFrame) -> list:
    """获取所有特征列（排除基础信息列）。"""
    exclude = {DATE_COL, CODE_COL, "open", "high", "low", "close", "volume",
               "amount", "pre_close", "forward_return", "trade_status", "isST",
               "pe_ttm", "pb_mrq", "industry",
               # 中间计算结果（非特征）
               "ret_1d", "ret_5d", "ret_20d", "log_ret_1d",
               "high_low_ratio", "close_position", "amplitude",
               "typical_price", "tr", "volume_change", "amount_change", "vwap",
               # Tushare 原始辅助列（已加工为特征）
               "pct_chg", "change"}
    return [c for c in df.columns if c not in exclude]


# ============================================================================
# 1. 基础量计算
# ============================================================================

def _compute_basics(df: pd.DataFrame) -> pd.DataFrame:

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        c = s["close"]
        h, l = s["high"], s["low"]
        o = s["open"]

        s["log_ret_1d"] = np.log(c / c.shift(1))
        s["ret_1d"] = c.pct_change()
        s["ret_5d"] = c.pct_change(5)
        s["ret_20d"] = c.pct_change(20)
        s["high_low_ratio"] = h / l - 1
        s["close_position"] = (c - l) / (h - l + 1e-12)
        s["amplitude"] = (h - l) / (s["pre_close"] + 1e-12)
        s["typical_price"] = (h + l + c) / 3.0
        s["volume_change"] = s["volume"].pct_change()
        if "amount" in s.columns:
            s["amount_change"] = s["amount"].pct_change()
            s["vwap"] = s["amount"] / (s["volume"] + 1e-12)
        else:
            s["vwap"] = s["typical_price"]

        # True Range
        prev_c = s["pre_close"] if "pre_close" in s.columns else c.shift(1)
        s["tr"] = np.maximum(h - l,
            np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        return s

    return _safe_groupby_apply(df, _per_stock, "_compute_basics")


# ============================================================================
# 2. 价格与收益率特征 (~30维)
# ============================================================================

def _build_price_features(df: pd.DataFrame) -> pd.DataFrame:
    p = FEATURE_PARAMS

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        c = s["close"]
        feats = {}

        # 多周期收益率
        for w in p["return_windows"]:
            feats[f"return_{w}d"] = c.pct_change(w)

        # 滚动波动率
        ret = c.pct_change()
        for w in p["volatility_windows"]:
            feats[f"volatility_{w}d"] = ret.rolling(w, min_periods=max(3, w // 2)).std()

        # 价格相对均线偏离
        for w in p["ma_windows"]:
            ma = c.rolling(w, min_periods=max(3, w // 2)).mean()
            feats[f"price_div_{w}d"] = (c - ma) / (ma + 1e-12)

        # 价格相对 N 日高/低位
        for w in [10, 20, 60]:
            rh = c.rolling(w, min_periods=max(3, w // 2)).max()
            rl = c.rolling(w, min_periods=max(3, w // 2)).min()
            feats[f"pct_high_{w}d"] = (c - rh) / (rh + 1e-12)
            feats[f"pct_low_{w}d"] = (c - rl) / (rl + 1e-12)

        # 趋势强度
        for w in [10, 20]:
            feats[f"trend_{w}d"] = np.sign(c.diff()).rolling(w).mean().abs()

        # 收益分布统计
        log_r = np.log(c / c.shift(1))
        for w in [10, 20, 60]:
            feats[f"skew_{w}d"] = log_r.rolling(w, min_periods=5).skew()
            feats[f"kurt_{w}d"] = log_r.rolling(w, min_periods=5).kurt()

        # 最大回撤代理
        for w in [20, 60]:
            peak = c.rolling(w, min_periods=max(3, w // 2)).max()
            feats[f"drawdown_{w}d"] = (c - peak) / (peak + 1e-12)

        result = pd.DataFrame(feats, index=s.index)
        return pd.concat([s, result], axis=1)

    return _safe_groupby_apply(df, _per_stock, "_build_price_features")


# ============================================================================
# 3. 成交量与换手率特征 (~20维)
# ============================================================================

def _build_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    p = FEATURE_PARAMS

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        v = s["volume"]
        c = s["close"]
        feats = {}

        # 量比
        for w in p["volume_ratio_windows"]:
            vm = v.rolling(w, min_periods=max(3, w // 2)).mean()
            feats[f"vol_ratio_{w}d"] = v / (vm + 1e-12)

        # 成交量趋势
        for w in [5, 10, 20]:
            feats[f"vol_trend_{w}d"] = v.diff(w) / (v.shift(w) + 1e-12)

        # 价量相关
        ret = c.pct_change()
        vc = v.pct_change()
        for w in [10, 20]:
            feats[f"pv_corr_{w}d"] = ret.rolling(w).corr(vc)

        # OBV 动量
        obv = (np.sign(c.diff()) * v).cumsum()
        for w in [5, 10, 20]:
            feats[f"obv_mom_{w}d"] = obv.diff(w)

        # 成交量波动
        for w in [10, 20]:
            feats[f"vol_vol_{w}d"] = vc.rolling(w, min_periods=max(3, w // 2)).std()

        # 换手率特征
        if "turnover_rate" in s.columns:
            tr = s["turnover_rate"].ffill()
            for w in [5, 10, 20]:
                tm = tr.rolling(w, min_periods=max(3, w // 2)).mean()
                feats[f"turn_ratio_{w}d"] = tr / (tm + 1e-12)
            feats["turn_change"] = tr.pct_change(5)
        elif "turnover" in s.columns:
            tr = s["turnover"]
            for w in [5, 10, 20]:
                tm = tr.rolling(w, min_periods=max(3, w // 2)).mean()
                feats[f"turn_ratio_{w}d"] = tr / (tm + 1e-12)

        # 成交额特征
        if "amount" in s.columns:
            amt = s["amount"]
            for w in p["volume_ratio_windows"]:
                am = amt.rolling(w, min_periods=max(3, w // 2)).mean()
                feats[f"amt_ratio_{w}d"] = amt / (am + 1e-12)

        # 量比（Tushare 字段）
        if "volume_ratio" in s.columns:
            feats["tushare_vr"] = s["volume_ratio"].fillna(1.0)

        result = pd.DataFrame(feats, index=s.index)
        return pd.concat([s, result], axis=1)

    return _safe_groupby_apply(df, _per_stock, "_build_volume_features")


# ============================================================================
# 4. 资金流向特征 (~25维)
# ============================================================================

def _build_moneyflow_features(df: pd.DataFrame) -> pd.DataFrame:

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        feats = {}

        # 大单净流入
        if all(c in s.columns for c in ["buy_lg_vol", "sell_lg_vol"]):
            lg_net = s["buy_lg_vol"].fillna(0) - s["sell_lg_vol"].fillna(0)
            feats["mf_lg_net"] = lg_net
            for w in [5, 10, 20]:
                feats[f"mf_lg_net_ma{w}"] = _ts_mean(lg_net.values, w)

        # 特大单净流入
        if all(c in s.columns for c in ["buy_elg_vol", "sell_elg_vol"]):
            elg_net = s["buy_elg_vol"].fillna(0) - s["sell_elg_vol"].fillna(0)
            feats["mf_elg_net"] = elg_net
            for w in [5, 10]:
                feats[f"mf_elg_net_ma{w}"] = _ts_mean(elg_net.values, w)

        # 小单净流入（散户行为）
        if all(c in s.columns for c in ["buy_sm_vol", "sell_sm_vol"]):
            sm_net = s["buy_sm_vol"].fillna(0) - s["sell_sm_vol"].fillna(0)
            feats["mf_sm_net"] = sm_net
            for w in [5, 10]:
                feats[f"mf_sm_net_ma{w}"] = _ts_mean(sm_net.values, w)

        # 中单净流入
        if all(c in s.columns for c in ["buy_md_vol", "sell_md_vol"]):
            md_net = s["buy_md_vol"].fillna(0) - s["sell_md_vol"].fillna(0)
            feats["mf_md_net"] = md_net

        # 主力净流入（大单+特大单）
        if all(c in s.columns for c in ["buy_lg_vol", "sell_lg_vol", "buy_elg_vol", "sell_elg_vol"]):
            main_net = (s["buy_lg_vol"].fillna(0) + s["buy_elg_vol"].fillna(0)
                        - s["sell_lg_vol"].fillna(0) - s["sell_elg_vol"].fillna(0))
            feats["mf_main_net"] = main_net
            for w in [5, 10, 20]:
                feats[f"mf_main_ratio{w}"] = _safe_div(
                    _ts_mean(main_net.values, w),
                    s["volume"].rolling(w, min_periods=w).mean().values, 0)

        # 总净流入
        if "net_mf_vol" in s.columns:
            feats["mf_total_net"] = s["net_mf_vol"].fillna(0)
            for w in [5, 10, 20]:
                feats[f"mf_total_ma{w}"] = _ts_mean(s["net_mf_vol"].fillna(0).values, w)

        # 净流入金额比率
        if "net_mf_amount" in s.columns:
            nma = s["net_mf_amount"].fillna(0)
            feats["mf_amt_net"] = nma
            # 相对成交额
            if "amount" in s.columns:
                feats["mf_amt_ratio"] = _safe_div(nma, s["amount"].fillna(0), 0)

        result = pd.DataFrame(feats, index=s.index)
        return pd.concat([s, result], axis=1)

    return _safe_groupby_apply(df, _per_stock, "_build_moneyflow_features")


# ============================================================================
# 5. 技术指标 (~45维)
# ============================================================================

def _build_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    p = FEATURE_PARAMS

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        c = s["close"].values.astype(np.float64)
        h = s["high"].values.astype(np.float64)
        l = s["low"].values.astype(np.float64)
        v = s["volume"].values.astype(np.float64)
        o = s["open"].values.astype(np.float64)
        n = len(c)
        feats = {}

        if HAS_TALIB:
            feats.update(_talib_indicators(c, h, l, v, o, n, p))
        else:
            feats.update(_numpy_indicators(c, h, l, v, o, n, p))

        result = pd.DataFrame(
            {k: v for k, v in feats.items() if len(v) == n},
            index=s.index)
        return pd.concat([s, result], axis=1)

    return _safe_groupby_apply(df, _per_stock, "_build_technical_features")


def _talib_indicators(c, h, l, v, o, n, p):
    feats = {}
    # SMA
    for w in p["ma_windows"]:
        feats[f"sma_{w}"] = talib.SMA(c, timeperiod=w)
    for w in [5, 12, 26]:
        feats[f"ema_{w}"] = talib.EMA(c, timeperiod=w)
    # MACD
    mp = p["macd_params"]
    macd, sig, hist = talib.MACD(c, fastperiod=mp["fast"], slowperiod=mp["slow"],
                                  signalperiod=mp["signal"])
    feats["macd"] = macd
    feats["macd_signal"] = sig
    feats["macd_hist"] = hist
    feats["macd_div"] = _safe_div(macd, c, 0)
    # RSI
    for w in p["rsi_windows"]:
        feats[f"rsi_{w}"] = talib.RSI(c, timeperiod=w)
    # KDJ
    kp = p["kdj_params"]
    sk, sd = talib.STOCH(h, l, c, fastk_period=kp["k_period"],
                          slowk_period=kp["d_period"], slowk_matype=0,
                          slowd_period=kp["j_period"], slowd_matype=0)
    feats["kdj_k"] = sk; feats["kdj_d"] = sd; feats["kdj_j"] = 3 * sk - 2 * sd
    # 布林带
    bp = p["boll_params"]
    u, m, lw = talib.BBANDS(c, timeperiod=bp["window"], nbdevup=bp["num_std"],
                              nbdevdn=bp["num_std"], matype=0)
    feats["boll_upper"] = u; feats["boll_mid"] = m; feats["boll_lower"] = lw
    feats["boll_width"] = (u - lw) / (m + 1e-12)
    feats["boll_pct_b"] = (c - lw) / (u - lw + 1e-12)
    # ATR
    atr = talib.ATR(h, l, c, timeperiod=p["atr_window"])
    feats["atr"] = atr; feats["atr_ratio"] = atr / (c + 1e-12)
    # 其他
    feats["cci"] = talib.CCI(h, l, c, timeperiod=p["cci_window"])
    adx = talib.ADX(h, l, c, timeperiod=14)
    feats["adx"] = adx
    feats["plus_di"] = talib.PLUS_DI(h, l, c, timeperiod=14)
    feats["minus_di"] = talib.MINUS_DI(h, l, c, timeperiod=14)
    feats["di_diff"] = feats["plus_di"] - feats["minus_di"]
    feats["willr"] = talib.WILLR(h, l, c, timeperiod=14)
    feats["mfi"] = talib.MFI(h, l, c, v, timeperiod=14)
    # 均线关系
    feats["ma_5_20"] = talib.SMA(c, 5) - talib.SMA(c, 20)
    feats["ma_10_30"] = talib.SMA(c, 10) - talib.SMA(c, 30)
    feats["ma_20_60"] = talib.SMA(c, 20) - talib.SMA(c, 60)
    # 价格 vs 均线
    for w in [5, 10, 20, 60]:
        ma = talib.SMA(c, w)
        feats[f"price_vs_ma{w}"] = _safe_div(c - ma, ma, 0)
    # 动量
    for w in [5, 10, 20]:
        feats[f"mom_{w}"] = talib.MOM(c, timeperiod=w)
    # K线形态
    feats["cdl_hammer"] = talib.CDLHAMMER(o, h, l, c)
    feats["cdl_doji"] = talib.CDLDOJI(o, h, l, c)
    feats["cdl_engulf"] = talib.CDLENGULFING(o, h, l, c)
    feats["cdl_morning"] = talib.CDLMORNINGSTAR(o, h, l, c)
    feats["cdl_3white"] = talib.CDL3WHITESOLDIERS(o, h, l, c)
    return feats


def _numpy_indicators(c, h, l, v, o, n, p):
    feats = {}
    sc, sh, sl = pd.Series(c), pd.Series(h), pd.Series(l)

    def _sma(x, w):
        return pd.Series(x).rolling(w, min_periods=max(3, w // 2)).mean().values
    def _ema(x, w):
        return pd.Series(x).ewm(span=w, adjust=False, min_periods=max(3, w // 2)).mean().values

    for w in p["ma_windows"]:
        feats[f"sma_{w}"] = _sma(c, w)
    for w in [5, 12, 26]:
        feats[f"ema_{w}"] = _ema(c, w)

    ema12, ema26 = _ema(c, 12), _ema(c, 26)
    macd = ema12 - ema26
    sig = _ema(macd, 9)
    feats["macd"] = macd; feats["macd_signal"] = sig; feats["macd_hist"] = macd - sig

    for w in p["rsi_windows"]:
        feats[f"rsi_{w}"] = _rsi(c, w)

    # KDJ
    kp = 9
    ll = sl.rolling(kp, min_periods=kp).min().values
    hh = sh.rolling(kp, min_periods=kp).max().values
    rsv = np.where(hh != ll, 100 * (c - ll) / (hh - ll + 1e-12), 50)
    k = _ema(rsv, 3); d = _ema(k, 3)
    feats["kdj_k"] = k; feats["kdj_d"] = d; feats["kdj_j"] = 3 * k - 2 * d

    # 布林带
    bb_mid = _sma(c, 20)
    bb_std = sc.rolling(20, min_periods=20).std().values
    feats["boll_upper"] = bb_mid + 2 * bb_std
    feats["boll_mid"] = bb_mid
    feats["boll_lower"] = bb_mid - 2 * bb_std
    feats["boll_width"] = 4 * bb_std / (bb_mid + 1e-12)
    feats["boll_pct_b"] = (c - feats["boll_lower"]) / (feats["boll_upper"] - feats["boll_lower"] + 1e-12)

    # ATR
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    feats["atr"] = _sma(tr, 14)
    feats["atr_ratio"] = _safe_div(feats["atr"], c, 0)

    # 均线关系
    feats["ma_5_20"] = _sma(c, 5) - _sma(c, 20)
    feats["ma_10_30"] = _sma(c, 10) - _sma(c, 30)
    feats["ma_20_60"] = _sma(c, 20) - _sma(c, 60)

    return feats


# ============================================================================
# 6. Alpha 因子 (~50维)
# ============================================================================

def _build_alpha_factors(df: pd.DataFrame) -> pd.DataFrame:

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        c = s["close"].values.astype(np.float64)
        o = s["open"].values.astype(np.float64)
        h = s["high"].values.astype(np.float64)
        l = s["low"].values.astype(np.float64)
        v = s["volume"].values.astype(np.float64)
        n = len(c)
        feats = {}

        ret = np.diff(np.log(c), prepend=np.log(c[0]))

        # ---- 反转因子 ----
        feats["alpha_rev_5d"] = -_ts_mean(ret, 5)     # 短期反转
        feats["alpha_rev_10d"] = -_ts_mean(ret, 10)
        intra = (c - o) / (o + 1e-12)
        feats["alpha_intra_rev"] = -_ts_mean(intra, 5)  # 日内反转
        prev_c = np.roll(c, 1); prev_c[0] = c[0]
        ovnt = (o - prev_c) / (prev_c + 1e-12)
        feats["alpha_ovnt"] = ovnt                    # 隔夜收益
        feats["alpha_ovnt_ma5"] = _ts_mean(ovnt, 5)

        # ---- 动量因子 ----
        feats["alpha_mom_20d"] = _ts_sum(ret, 20)
        feats["alpha_mom_60d"] = _ts_sum(ret, 60)

        # ---- 波动率调整收益 ----
        vol20 = _ts_std(ret, 20)
        feats["alpha_vadj_mom"] = _safe_div(_ts_sum(ret, 20), vol20, 0)

        # ---- 偏度/峰度 ----
        feats["alpha_skew_20d"] = _ts_skew(ret, 20)
        feats["alpha_kurt_20d"] = _ts_kurt(ret, 20)

        # ---- 上行/下行波动比 ----
        up = np.where(ret > 0, ret, 0)
        dn = np.where(ret < 0, -ret, 0)
        feats["alpha_up_dn"] = _safe_div(_ts_mean(up, 20), _ts_mean(dn, 20), 1.0)

        # ---- 异常成交量 ----
        vol_ma20 = _ts_mean(v, 20)
        vol_r = v / (vol_ma20 + 1e-12)
        feats["alpha_abn_vol"] = -_ts_corr(vol_r, c, 10)

        # ---- 价量背离 ----
        feats["alpha_pv_div"] = _ts_corr(c, v, 20)

        # ---- 极端收益 ----
        feats["alpha_max_5d"] = _ts_max(ret, 5)
        feats["alpha_min_5d"] = _ts_min(ret, 5)
        feats["alpha_range_5d"] = feats["alpha_max_5d"] - feats["alpha_min_5d"]

        # ---- 相对强弱 ----
        ret5 = _ts_sum(ret, 5)
        ret20 = _ts_sum(ret, 20)
        feats["alpha_rel_str"] = _safe_div(ret5, np.abs(ret20) + 1e-12, 0)

        # ---- 加速度 ----
        feats["alpha_accel"] = _ts_mean(ret, 5) - _ts_mean(ret, 20)

        # ---- 流动性 (Amihud) ----
        illiq = _safe_div(np.abs(ret), v, 0)
        feats["alpha_illiq"] = illiq
        feats["alpha_illiq_chg"] = illiq / (_ts_mean(illiq, 20) + 1e-12)

        # ---- 振幅 ----
        amp = (h - l) / (c + 1e-12)
        feats["alpha_amp"] = amp
        feats["alpha_amp_chg"] = amp - _ts_mean(amp, 20)

        # ---- 最高/最低与收盘价比 ----
        feats["alpha_high_c"] = h / (c + 1e-12) - 1
        feats["alpha_low_c"] = l / (c + 1e-12) - 1

        # ---- 布林带突破 ----
        bb_mid = _ts_mean(c, 20)
        bb_std = _ts_std(c, 20)
        feats["alpha_bb_break"] = _safe_div(c - (bb_mid + 2 * bb_std), bb_std, 0)

        # ---- RSI 极端 ----
        rsi14 = _rsi(c, 14)
        feats["alpha_rsi_ext"] = np.abs(rsi14 - 50)

        # ---- 连续涨跌 ----
        up_d = (c > np.roll(c, 1)).astype(float); up_d[0] = 0
        dn_d = (c < np.roll(c, 1)).astype(float); dn_d[0] = 0
        feats["alpha_up_stk"] = _consecutive(up_d)
        feats["alpha_dn_stk"] = _consecutive(dn_d)

        # ---- 放量信号 ----
        vol_std20 = _ts_std(v, 20)
        feats["alpha_vol_break"] = _safe_div(v - vol_ma20, vol_std20 + 1e-12, 0)

        # ---- 价格效率 ----
        path = np.array([np.sum(np.abs(np.diff(c[max(0, i-19):i+1]))) for i in range(n)])
        net = np.abs(c - np.roll(c, 20)); net[:20] = 0
        feats["alpha_price_eff"] = _safe_div(net, path + 1e-12, 0)

        # ---- VWAP 趋势 ----
        vwap = (h + l + c) / 3.0
        vc = np.diff(np.log(vwap), prepend=np.log(vwap[0]))
        feats["alpha_vwap_5d"] = _ts_mean(vc, 5)
        feats["alpha_vwap_20d"] = _ts_mean(vc, 20)

        # ---- 换手率调整动量 ----
        if "turnover_rate" in s.columns:
            tr = s["turnover_rate"].ffill().values.astype(np.float64)
            feats["alpha_turn_mom"] = _safe_div(_ts_sum(ret, 20), _ts_mean(tr, 20) + 1e-12, 0)

        # ---- 收益离散度 ----
        feats["alpha_disp"] = _safe_div(_ts_std(ret, 20), _ts_mean(np.abs(ret), 20), 0)

        # ---- 融资融券因子 ----
        if "rzye" in s.columns:  # 融资余额
            rz = s["rzye"].ffill().values.astype(np.float64)
            feats["alpha_rz_chg"] = rz / (_ts_mean(rz, 20) + 1e-12) - 1
            feats["alpha_rz_trend"] = _ts_mean(rz / (_ts_mean(rz, 20) + 1e-12) - 1, 5)
        if "rqye" in s.columns:  # 融券余量
            rq = s["rqye"].ffill().values.astype(np.float64)
            feats["alpha_rq_chg"] = rq / (_ts_mean(rq, 20) + 1e-12) - 1

        # ---- 北向资金因子 ----
        if "hk_vol" in s.columns and "ratio" in s.columns:
            hk_vol = s["hk_vol"].ffill().values.astype(np.float64)
            hk_ratio = s["ratio"].ffill().values.astype(np.float64)
            feats["alpha_hk_ratio"] = hk_ratio
            feats["alpha_hk_chg"] = hk_vol / (_ts_mean(hk_vol, 20) + 1e-12) - 1

        result = pd.DataFrame(feats, index=s.index)
        return pd.concat([s, result], axis=1)

    return _safe_groupby_apply(df, _per_stock, "_build_alpha_factors")


def _consecutive(sign_arr):
    """连续相同符号天数（pandas 向量化）。"""
    s = pd.Series(np.asarray(sign_arr) > 0)
    groups = (s != s.shift()).cumsum()
    return s.groupby(groups).cumcount().add(1).where(s, 0).values.astype(float)


# ============================================================================
# 7. 横截面特征 (~15维)
# ============================================================================

def _build_cross_sectional(df: pd.DataFrame) -> pd.DataFrame:
    """按交易日计算横截面排名/Z-score。"""
    rankable = [
        "ret_1d", "ret_5d", "ret_20d",
        "vol_ratio_5d", "vol_ratio_10d", "vol_ratio_20d",
        "volatility_5d", "volatility_10d", "volatility_20d",
        "price_div_5d", "price_div_20d", "price_div_60d",
    ]
    rankable = [c for c in rankable if c in df.columns]

    for col in rankable:
        df[f"cs_rank_{col}"] = df.groupby(DATE_COL)[col].rank(pct=True)
        df[f"cs_z_{col}"] = df.groupby(DATE_COL)[col].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-12))

    return df


# ============================================================================
# 8. 基本面与另类特征 (~15维)
# ============================================================================

def _build_fundamental_features(df: pd.DataFrame) -> pd.DataFrame:

    def _per_stock(stock):
        s = stock.sort_values(DATE_COL)
        feats = {}

        # PE/PB 变化
        if "pe_ttm" in s.columns:
            pe = s["pe_ttm"].ffill()
            feats["f_pe"] = pe
            feats["f_pe_chg"] = pe.pct_change(20)
        if "pb" in s.columns:
            pb = s["pb"].ffill()
            feats["f_pb"] = pb
            feats["f_pb_chg"] = pb.pct_change(20)

        # 市值
        if "total_mv" in s.columns:
            mv = s["total_mv"].ffill()
            feats["f_total_mv"] = np.log(mv + 1)
            feats["f_mv_chg"] = mv.pct_change(20)
        if "circ_mv" in s.columns:
            cmv = s["circ_mv"].ffill()
            feats["f_circ_mv"] = np.log(cmv + 1)
            feats["f_cmv_chg"] = cmv.pct_change(20)

        # 换手率（从 daily_basic）
        if "turnover_rate_f" in s.columns:
            feats["f_free_turn"] = s["turnover_rate_f"].ffill()

        # 股息率
        if "dv_ratio" in s.columns:
            feats["f_dv"] = s["dv_ratio"].ffill()

        # 市值/营收比
        if "ps_ttm" in s.columns:
            feats["f_ps"] = s["ps_ttm"].ffill()

        # 波动率/换手率交互
        if "turnover_rate" in s.columns and "volatility_5d" in s.columns:
            feats["f_turn_vol"] = _safe_div(
                s["turnover_rate"].ffill(),
                s["volatility_5d"].fillna(0) + 1e-12, 0)

        result = pd.DataFrame(feats, index=s.index)
        return pd.concat([s, result], axis=1)

    return _safe_groupby_apply(df, _per_stock, "_build_fundamental_features")
