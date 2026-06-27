"""
=============================================================================
IC 分析 + 收益曲线绘图
=============================================================================
- 截面 Spearman IC：每期对所有股票的预测分和实际收益做秩相关
- 等权组合累计收益曲线
- 输出：output/analysis_chart.png
=============================================================================
"""
import os, sys, logging, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    DATA_DIR, OUTPUT_DIR, DATE_COL, CODE_COL,
    TRAIN_CONFIG, PREDICT_CONFIG, LOOKBACK_WINDOW,
)
from data_loader import get_weekly_prediction_dates
from features import _get_feature_columns
from models.gbm_ranker import LightGBMStockRanker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ic_analysis")

FEATURES_CACHE = DATA_DIR / "features_cache.pkl"
BACKTEST_START = "2025-01-01"
BACKTEST_END   = "2026-03-31"
SAMPLE_EVERY = 2  # 每 N 期计算一次 IC（加速）

# 中文字体设置
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ================================================================

def main():
    t0 = time.time()

    # 1. 加载数据
    logger.info("[1/4] 加载特征缓存...")
    df = pd.read_pickle(FEATURES_CACHE)
    feature_cols = _get_feature_columns(df)
    df = df.sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)
    logger.info(f"  数据: {len(df):,} 行, {len(feature_cols)} 维特征")

    pred_dates = get_weekly_prediction_dates(
        df, start_date=BACKTEST_START, end_date=BACKTEST_END)
    logger.info(f"  预测日期数: {len(pred_dates)}")

    # 2. 计算 IC
    logger.info(f"[2/4] 计算截面 IC (每{SAMPLE_EVERY}期)...")
    ic_records = []

    sampled_dates = [pd.Timestamp(d) for d in pred_dates[::SAMPLE_EVERY]]
    logger.info(f"  抽样后: {len(sampled_dates)} 期")

    for i, pred_date in enumerate(sampled_dates):
        t_period = time.time()

        # 训练
        train_mask = df[DATE_COL] < pred_date
        train_df = df[train_mask]
        train_dates = sorted(train_df[DATE_COL].unique())
        if len(train_dates) < 252:
            continue
        if len(train_dates) > 504:
            train_df = train_df[train_df[DATE_COL] >= train_dates[-504]].copy()

        tunable = [c for c in feature_cols if c in train_df.columns]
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

        # 预测当期所有股票
        today = df[DATE_COL] == pred_date
        pred_df = df.loc[today].copy()
        if len(pred_df) == 0:
            continue

        Xp = pred_df[[c for c in tunable if c in pred_df.columns]].fillna(0)
        scores = lgbm.predict(Xp, tunable)

        # 获取真实 forward_return
        today_fwd = df[DATE_COL] == pred_date
        actual = df.loc[today_fwd, [CODE_COL, "forward_return"]].dropna()

        # 合并
        merged = pred_df[[CODE_COL]].copy()
        merged["pred_score"] = scores
        merged = merged.merge(actual, on=CODE_COL, how="inner")
        merged = merged.dropna(subset=["pred_score", "forward_return"])

        if len(merged) < 20:
            continue

        # Spearman rank IC
        ic_spearman, _ = spearmanr(merged["pred_score"], merged["forward_return"])
        # Pearson IC
        ic_pearson = merged["pred_score"].corr(merged["forward_return"])

        ic_records.append({
            "pred_date": pred_date,
            "n_stocks": len(merged),
            "ic_spearman": round(ic_spearman, 6),
            "ic_pearson": round(ic_pearson, 6),
        })

        if (i + 1) % 5 == 0 or i == 0:
            logger.info(f"  [{i+1:3d}] {pred_date.date()}  "
                        f"SpearmanIC={ic_spearman:.4f}  PearsonIC={ic_pearson:.4f}  "
                        f"N={len(merged)}  T={(time.time()-t_period):.1f}s")

    # 3. 统计 IC
    logger.info("[3/4] IC 统计...")
    ic_df = pd.DataFrame(ic_records)
    ic_df.to_csv(OUTPUT_DIR / "ic_series.csv", index=False, encoding="utf-8")

    mean_ic_s = ic_df["ic_spearman"].mean()
    std_ic_s = ic_df["ic_spearman"].std()
    icir = mean_ic_s / (std_ic_s + 1e-12)
    ic_pos_rate = (ic_df["ic_spearman"] > 0).mean()

    logger.info(f"  Mean Spearman IC:  {mean_ic_s:.4f}")
    logger.info(f"  Std Spearman IC:   {std_ic_s:.4f}")
    logger.info(f"  ICIR:              {icir:.2f}")
    logger.info(f"  IC > 0 比例:       {ic_pos_rate:.2%}")
    logger.info(f"  Mean Pearson IC:   {ic_df['ic_pearson'].mean():.4f}")

    # 4. 绘图
    logger.info("[4/4] 绘图...")
    # 加载回测结果
    detail = pd.read_csv(OUTPUT_DIR / "backtest_detail.csv", parse_dates=["pred_date"])
    pnl = detail.groupby("pred_date")["actual_return"].mean().reset_index()
    pnl["cum_return"] = (1 + pnl["actual_return"]).cumprod() - 1

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 2]})

    # ---- 上图：累计收益 ----
    ax1 = axes[0]
    ax1.fill_between(pnl["pred_date"], pnl["cum_return"] * 100, 0,
                     where=pnl["cum_return"] >= 0, color="#27ae60", alpha=0.3)
    ax1.fill_between(pnl["pred_date"], pnl["cum_return"] * 100, 0,
                     where=pnl["cum_return"] < 0, color="#e74c3c", alpha=0.3)
    ax1.plot(pnl["pred_date"], pnl["cum_return"] * 100, color="#2c3e50", linewidth=1.5)
    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)

    # 标注关键数字
    final_ret = pnl["cum_return"].iloc[-1] * 100
    max_dd_pct = _calc_max_dd(pnl["cum_return"].values) * 100
    ax1.annotate(f"Cum: {final_ret:.1f}%\nMaxDD: {max_dd_pct:.1f}%",
                 xy=(0.98, 0.05), xycoords="axes fraction",
                 ha="right", fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    ax1.set_ylabel("Cumulative Return (%)", fontsize=12)
    ax1.set_title("Rolling Walk-Forward Backtest: Cumulative Return", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    # ---- 下图：IC 序列 ----
    ax2 = axes[1]
    colors = ["#27ae60" if v > 0 else "#e74c3c" for v in ic_df["ic_spearman"]]
    ax2.bar(range(len(ic_df)), ic_df["ic_spearman"], color=colors, alpha=0.7, width=0.8)
    ax2.axhline(y=0, color="gray", linewidth=0.8)
    ax2.axhline(y=mean_ic_s, color="#2980b9", linestyle="--", linewidth=1.2,
                label=f"Mean IC={mean_ic_s:.3f}")
    ax2.axhline(y=mean_ic_s + std_ic_s, color="#e67e22", linestyle=":", linewidth=1)
    ax2.axhline(y=mean_ic_s - std_ic_s, color="#e67e22", linestyle=":", linewidth=1)

    # X轴标签
    tick_indices = np.linspace(0, len(ic_df) - 1, min(10, len(ic_df)), dtype=int)
    tick_labels = [ic_df["pred_date"].iloc[i].strftime("%Y-%m") for i in tick_indices]
    ax2.set_xticks(tick_indices)
    ax2.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=9)

    ax2.set_ylabel("Spearman Rank IC", fontsize=12)
    ax2.set_xlabel("Prediction Date", fontsize=11)
    ax2.set_title(f"Cross-Sectional IC  (ICIR={icir:.2f},  IC>0={ic_pos_rate:.0%})",
                  fontsize=13, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "analysis_chart.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    elapsed = (time.time() - t0) / 60
    logger.info(f"\n图表已保存: {chart_path}")
    logger.info(f"总耗时: {elapsed:.1f} 分钟")

    # 打印 IC 统计表
    print(f"\n{'='*60}")
    print("IC 统计汇总")
    print(f"{'='*60}")
    print(f"  样本期数:        {len(ic_df)}")
    print(f"  Mean Spearman IC: {mean_ic_s:.4f}")
    print(f"  Std  Spearman IC: {std_ic_s:.4f}")
    print(f"  ICIR:             {icir:.2f}")
    print(f"  IC > 0 比例:      {ic_pos_rate:.2%}")
    print(f"  Mean Pearson IC:  {ic_df['ic_pearson'].mean():.4f}")
    print(f"  平均股票数/期:     {ic_df['n_stocks'].mean():.0f}")
    print(f"{'='*60}")

    return ic_df, pnl, chart_path


def _calc_max_dd(cum_returns):
    peak = np.maximum.accumulate(1 + cum_returns)
    dd = (1 + cum_returns) / peak - 1
    return float(np.min(dd))


if __name__ == "__main__":
    main()
