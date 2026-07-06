"""
=============================================================================
滚动窗口回测脚本 v2 - 使用 features_cache 加速
=============================================================================
"""
import os, sys, logging, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    ROOT_DIR, DATA_DIR, OUTPUT_DIR,
    DATE_COL, CODE_COL, LOOKBACK_WINDOW, FORWARD_DAYS,
    TRAIN_CONFIG, PREDICT_CONFIG,
)
from data_loader import get_weekly_prediction_dates
from features import _get_feature_columns
from models.gbm_ranker import LightGBMStockRanker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("backtest")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_CACHE = DATA_DIR / "features_cache.pkl"

# ================================================================
BACKTEST_START = "2025-01-01"   # 回测起始
BACKTEST_END   = "2026-03-31"   # 回测终止
TOP_K = PREDICT_CONFIG["max_stocks"]

# ================================================================

def main():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("滚动窗口回测 v2")
    logger.info(f"预测区间: {BACKTEST_START} ~ {BACKTEST_END}")
    logger.info("=" * 60)

    # 1. 加载特征缓存
    logger.info("[1/4] 加载特征缓存...")
    if not FEATURES_CACHE.exists():
        logger.error(f"特征缓存不存在: {FEATURES_CACHE}")
        logger.error("请先运行 train_folds.py 生成缓存")
        return
    t1 = time.time()
    df = pd.read_pickle(FEATURES_CACHE)
    logger.info(f"  加载完成 ({time.time()-t1:.1f}s), {len(df):,} 行")

    feature_cols = _get_feature_columns(df)
    logger.info(f"  特征维度: {len(feature_cols)}")

    # 确保 forward_return_open 存在（兼容旧缓存）
    if "forward_return_open" not in df.columns:
        logger.warning("forward_return_open 不存在，使用 close 价格近似计算")
        df = df.sort_values([CODE_COL, DATE_COL])
        next_open = df.groupby(CODE_COL)["open"].shift(-1)
        future_open = df.groupby(CODE_COL)["open"].shift(-FORWARD_DAYS)
        df["forward_return_open"] = (future_open / next_open) - 1.0
        df["forward_return_open"] = df["forward_return_open"].astype(np.float32)

    df = df.sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)
    all_trade_dates = sorted(df[DATE_COL].unique())
    logger.info(f"  日期范围: {all_trade_dates[0].date()} ~ {all_trade_dates[-1].date()}")

    # 2. 预测日期
    logger.info("[2/4] 确定预测日期...")
    pred_dates = get_weekly_prediction_dates(
        df, start_date=BACKTEST_START, end_date=BACKTEST_END)
    logger.info(f"  预测日期数: {len(pred_dates)}")

    # 3. 逐期滚动
    logger.info("[3/4] 滚动回测...")
    results = []

    for i, pred_date in enumerate(pred_dates):
        pred_date = pd.Timestamp(pred_date)
        t_period = time.time()

        # 训练集: pred_date 之前的数据
        train_mask = df[DATE_COL] < pred_date
        train_df_raw = df[train_mask]
        train_dates = sorted(train_df_raw[DATE_COL].unique())
        if len(train_dates) < 252:  # 至少一年
            continue

        # 取最近 ~2 年
        if len(train_dates) > 504:
            cutoff = train_dates[-504]
            train_df = train_df_raw[train_df_raw[DATE_COL] >= cutoff].copy()
        else:
            train_df = train_df_raw.copy()

        # 确定可用列
        tunable = [c for c in feature_cols if c in train_df.columns]

        # 训练
        lgbm = LightGBMStockRanker(feature_cols=tunable)
        try:
            lgbm.fit(
                df=train_df, feature_cols=tunable,
                target_col="forward_return", date_col=DATE_COL,
                n_folds=2, purge_gap=2, verbose=False,
            )
        except Exception as e:
            logger.warning(f"  [{i+1:3d}] {pred_date.date()} 训练失败: {e}")
            continue

        # 预测当期
        today = df[DATE_COL] == pred_date
        pred_df = df.loc[today].copy()
        if len(pred_df) == 0:
            continue

        Xp = pred_df[[c for c in tunable if c in pred_df.columns]].fillna(0)
        scores = lgbm.predict(Xp, tunable)
        pred_df["pred_score"] = scores

        # 真实收益
        today_fwd = df[DATE_COL] == pred_date
       actual_map = df.loc[today_fwd].set_index(CODE_COL)["forward_return_open"].to_dict()

        # ---- HS300 成分股过滤 (回测使用当前成分股近似) ----
        try:
            from data_loader import get_current_hs300_stock_ids
            hs300_codes = get_current_hs300_stock_ids()
            pred_df = pred_df[pred_df[CODE_COL].isin(hs300_codes)]
        except Exception as e:
            logger.warning(f"HS300过滤失败({e})，跳过成分股检查")

       # Top-K
        topk = pred_df.nlargest(TOP_K, "pred_score")
        s = topk["pred_score"].values
        w = np.exp(s - s.max()); w = w / w.sum()
        w = w * PREDICT_CONFIG["max_total_weight"]

        for rank, (_, row) in enumerate(topk.iterrows()):
            code = str(row[CODE_COL])
            results.append({
                "pred_date": pred_date,
                "rank": rank + 1,
                "stock_id": code,
                "pred_score": round(float(row["pred_score"]), 6),
                "weight": round(float(w[rank]), 6),
                "actual_return": round(float(actual_map.get(code, np.nan)), 6),
            })

        if (i + 1) % 5 == 0 or i == 0:
            rates = [r["actual_return"] for r in results[-TOP_K:]]
            logger.info(f"  [{i+1:3d}/{len(pred_dates)}] {pred_date.date()}  "
                        f"Top-5: {[r['stock_id'] for r in results[-TOP_K:]]}  "
                        f"AvgRet={np.nanmean(rates):.4f}  "
                        f"T={(time.time()-t_period):.1f}s")

    # 4. 汇总
    logger.info("[4/4] 汇总...")
    if not results:
        logger.error("无结果!")
        return

    detail = pd.DataFrame(results).sort_values(["pred_date", "rank"]).reset_index(drop=True)

    # 按比赛公式计算: 加权组合总收益率 R_total = Σ(wi × R_i)
    pnl = detail.groupby("pred_date").apply(
        lambda g: pd.Series({
            "portfolio_return": (g["actual_return"] * g["weight"]).sum(),
            "equal_weight_return": g["actual_return"].mean(),
            "hit_count": (g["actual_return"] > 0).sum(),
        })
    ).reset_index()

    rets = pnl["portfolio_return"].dropna().values
    n = len(rets)
    cum_ret = (1 + rets).prod() - 1
    peak = np.maximum.accumulate(np.cumprod(1 + rets))
    dd = np.min(np.cumprod(1 + rets) / peak - 1)

    # 计算基准收益率（等权平均）
    bench_rets = pnl["equal_weight_return"].dropna().values
    bench_cum_ret = (1 + bench_rets).prod() - 1

    summary = {
        "start_date": str(detail["pred_date"].min().date()),
        "end_date": str(detail["pred_date"].max().date()),
        "n_periods": n,
        "top_k": TOP_K,
        "portfolio_cumulative_return": round(cum_ret, 4),
        "benchmark_cumulative_return": round(bench_cum_ret, 4),
        "excess_return": round(cum_ret - bench_cum_ret, 4),
        "annualized_return": round(float(np.mean(rets) * 52), 4),
        "weekly_mean_return": round(float(np.mean(rets)), 6),
        "weekly_std_return": round(float(np.std(rets)), 6),
        "sharpe_ratio": round(float(np.mean(rets) / (np.std(rets) + 1e-12) * np.sqrt(52)), 4),
        "max_drawdown": round(float(dd), 4),
        "win_rate": round(float(np.mean(rets > 0)), 4),
        "avg_hit_rate": round(float(pnl["hit_count"].mean() / TOP_K), 4),
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }

    detail_path = OUTPUT_DIR / "backtest_detail.csv"
    summary_path = OUTPUT_DIR / "backtest_summary.csv"
    detail.to_csv(detail_path, index=False, encoding="utf-8")
    pd.DataFrame([summary]).to_csv(summary_path, index=False, encoding="utf-8")

    logger.info(f"\n{'='*60}")
    logger.info("回测完成!")
    logger.info(f"  明细: {detail_path}")
    logger.info(f"  汇总: {summary_path}")
    # 判断是否超过基准（比赛排名规则）
    beat_benchmark = cum_ret > bench_cum_ret
    logger.info(f"  基准累计收益: {bench_cum_ret:.4f}")
    logger.info(f"  超额收益: {cum_ret - bench_cum_ret:.4f}")
    logger.info(f"  超过基准: {beat_benchmark}")

    logger.info(f"\n--- 绩效汇总 ---")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")
    logger.info(f"{'='*60}")

    return detail, summary

if __name__ == "__main__":
    main()
