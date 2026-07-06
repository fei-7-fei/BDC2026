"""
=============================================================================
预测与投资组合生成模块
=============================================================================
1. 加载训练好的 AlphaNet + LightGBM 模型
2. 对最新预测日期进行预测
3. 构建满足约束的组合（≤5只股票，总权重 ≤ 1.0）
4. 输出 result.csv（UTF-8编码，stock_id,weight 格式）
=============================================================================
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import joblib
from torch.utils.data import DataLoader

from config import (
    ROOT_DIR, DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR,
    DATE_COL, CODE_COL, LOOKBACK_WINDOW, FORWARD_DAYS,
    ALPHANET_CONFIG, TRAIN_CONFIG, PREDICT_CONFIG,
    PREDICT_START_DATE, PREDICT_END_DATE,
)
from data_loader import (
    load_stock_data, clean_and_preprocess, build_forward_return,
    get_weekly_prediction_dates, get_trade_dates,
)
from features import build_all_features, _get_feature_columns
from dataset import StockSequenceDataset
from models.alpha_net import AlphaNet
from models.gbm_ranker import LightGBMStockRanker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("predict")


# ============================================================================
# 模型加载
# ============================================================================

def load_models() -> Tuple[List[AlphaNet], LightGBMStockRanker, List[str]]:
    """加载训练好的 AlphaNet + LightGBM 模型。"""
    device = torch.device(TRAIN_CONFIG["device"] if torch.cuda.is_available() else "cpu")

    config_path = MODEL_DIR / "model_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"模型配置不存在: {config_path}")

    with open(config_path, "r") as f:
        model_cfg = json.load(f)

    feature_cols = model_cfg["feature_cols"]
    model_type = model_cfg.get("model_type", "ensemble")
    n_folds = model_cfg.get("n_folds", TRAIN_CONFIG["n_folds"])

    # 加载 AlphaNet
    alphanet_models = []
    if model_type in ("alphanet", "ensemble"):
        for fold in range(1, n_folds + 1):
            ckpt = MODEL_DIR / f"alphanet_fold{fold}.pt"
            if ckpt.exists():
                checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
                model = AlphaNet(
                    input_dim=len(feature_cols),
                    d_model=ALPHANET_CONFIG["d_model"],
                    gru_hidden=ALPHANET_CONFIG["gru_hidden"],
                    gru_layers=ALPHANET_CONFIG["gru_layers"],
                    conv_kernels=ALPHANET_CONFIG["conv_kernels"],
                    nhead=ALPHANET_CONFIG["nhead"],
                    num_cross_layers=ALPHANET_CONFIG["num_cross_layers"],
                    dim_feedforward=ALPHANET_CONFIG["dim_feedforward"],
                    dropout=ALPHANET_CONFIG["dropout"],
                    activation=ALPHANET_CONFIG["activation"],
                    max_seq_len=ALPHANET_CONFIG["max_seq_len"],
                ).to(device)
                try:
                    model.load_state_dict(checkpoint["model_state_dict"])
                except RuntimeError:
                    logger.warning(f"  Fold {fold}: feature mismatch, skipping AlphaNet")
                    continue
                model.eval()
                alphanet_models.append(model)
        logger.info(f"加载 AlphaNet: {len(alphanet_models)}/{n_folds} folds")

    # 加载 LightGBM
    lgbm_model = None
    lgbm_model = None
    if model_type in ("lgbm", "ensemble"):
        lgbm_path = MODEL_DIR / "lgbm_model.pkl"
        if lgbm_path.exists():
            lgbm_model = LightGBMStockRanker(feature_cols=feature_cols)
            lgbm_model.load(str(lgbm_path))
            logger.info("加载 LightGBM 模型")

    return alphanet_models, lgbm_model, feature_cols


# ============================================================================
# 预测
# ============================================================================

def predict_returns(
    df: pd.DataFrame,
    pred_date: pd.Timestamp,
    feature_cols: List[str],
    alphanet_models: List[AlphaNet],
    lgbm_model: Optional[LightGBMStockRanker] = None,
    device: str = "cpu",
) -> pd.DataFrame:
    """
    对指定日期预测所有股票的排序分数。

    Returns:
        DataFrame with columns: code, pred_score
    """
    device = torch.device(device)
    all_scores = []
    stock_codes_ref = None

    # AlphaNet 预测（多fold平均）
    if alphanet_models:
        dataset = StockSequenceDataset(
            df, [pred_date], feature_cols, lookback=LOOKBACK_WINDOW,
            normalize=False, require_future=False,
        )
        if len(dataset) > 0:
            sample = dataset[0]
            if sample.get("valid") and len(sample["stock_codes"]) > 0:
                stock_codes_ref = sample["stock_codes"]
                fold_preds = []
                for model in alphanet_models:
                    model.eval()
                    with torch.no_grad():
                        f = sample["features"].to(device).unsqueeze(0)
                        m = sample["masks"].to(device).unsqueeze(0)
                        s, _ = model(f, m)
                        fold_preds.append(s.cpu().numpy()[0])

                if fold_preds:
                    tf_avg = np.mean(fold_preds, axis=0)
                    # Z-score 标准化
                    tf_norm = (tf_avg - np.nanmean(tf_avg)) / (np.nanstd(tf_avg) + 1e-8)
                    all_scores.append(tf_norm)

    # LightGBM 预测
    if lgbm_model is not None:
        ds_lgb = StockSequenceDataset(df, [pred_date], feature_cols, lookback=60,
                                      normalize=False, require_future=False)
        if len(ds_lgb) > 0:
            s_lgb = ds_lgb[0]
            if s_lgb.get("valid") and len(s_lgb["stock_codes"]) > 0:
                flat = pd.DataFrame(
                    s_lgb["features"].numpy()[:, -1, :],
                    columns=feature_cols)
                lgb_pred = lgbm_model.predict(flat, feature_cols)
                lgb_norm = (lgb_pred - np.nanmean(lgb_pred)) / (np.nanstd(lgb_pred) + 1e-8)
                all_scores.append(lgb_norm)
                if stock_codes_ref is None:
                    stock_codes_ref = s_lgb["stock_codes"]

    if not all_scores:
        raise RuntimeError("没有可用的模型进行预测")

    # 多模型平均
    combined = np.mean(all_scores, axis=0)

    if stock_codes_ref is None or len(stock_codes_ref) != len(combined):
        raise RuntimeError("股票代码与预测结果维度不匹配")

    return pd.DataFrame({
        CODE_COL: stock_codes_ref,
        "pred_score": combined,
    }).sort_values("pred_score", ascending=False).reset_index(drop=True)


# ============================================================================
# 投资组合构建
# ============================================================================

def build_portfolio(
    pred_df: pd.DataFrame,
    max_stocks: int = None,
    max_total_weight: float = None,
    weight_strategy: str = None,
    min_pred_return: float = None,
) -> pd.DataFrame:
    """
    根据预测分数构建投资组合。

    Returns:
        DataFrame with columns: stock_id, weight
    """
    if max_stocks is None:
        max_stocks = PREDICT_CONFIG["max_stocks"]
    if max_total_weight is None:
        max_total_weight = PREDICT_CONFIG["max_total_weight"]
    if weight_strategy is None:
        weight_strategy = PREDICT_CONFIG["weight_strategy"]
    if min_pred_return is None:
        min_pred_return = PREDICT_CONFIG["min_pred_return"]

   # 过滤极端低预测
   pred_df = pred_df[pred_df["pred_score"] > min_pred_return]

    # ---- HS300 成分股过滤 ----
    try:
        from data_loader import get_current_hs300_stock_ids
        hs300_codes = get_current_hs300_stock_ids()
        n_before = len(pred_df)
        pred_df = pred_df[pred_df[CODE_COL].isin(hs300_codes)]
        logger.info(f"HS300过滤: {n_before} -> {len(pred_df)} 只股票")
    except Exception as e:
        logger.warning(f"HS300过滤失败({e})，跳过成分股检查")

   # 取 Top-K
    top_k = min(max_stocks, len(pred_df))
    top = pred_df.head(top_k).copy()

    if len(top) == 0:
        logger.warning("无股票满足条件")
        return pd.DataFrame(columns=["stock_id", "weight"])

    if weight_strategy == "equal":
        per_w = max_total_weight / len(top)
        top["weight"] = per_w
    elif weight_strategy == "score_weighted":
        scores = top["pred_score"].values
        # Softmax
        exp_s = np.exp(scores - scores.max())
        weights = exp_s / exp_s.sum()
        top["weight"] = weights * max_total_weight
   else:
       raise ValueError(f"不支持的权重策略: {weight_strategy}")

    # 验证约束
    assert len(top) <= max_stocks, f"股票数 {len(top)} > {max_stocks}"
    assert top["weight"].sum() <= max_total_weight + 1e-8, \
        f"总权重 {top['weight'].sum():.6f} > {max_total_weight}"

    result = top[[CODE_COL, "weight"]].copy()
    result.rename(columns={CODE_COL: "stock_id"}, inplace=True)
    result["weight"] = result["weight"].round(8)

    return result


# ============================================================================
# 主函数
# ============================================================================

def main():
    logger.info("=" * 70)
    logger.info("BDC2026 沪深300股票组合预测 — 预测与组合生成")
    logger.info("=" * 70)

    # ---- 1. 加载模型 ----
    logger.info("\n[1/4] 加载模型...")
    alphanet_models, lgbm_model, feature_cols = load_models()
    device = TRAIN_CONFIG["device"] if torch.cuda.is_available() else "cpu"
    logger.info(f"使用设备: {device}")

    # ---- 2. 加载数据并构建特征 ----
    logger.info("\n[2/4] 加载数据并构建特征...")
    df = load_stock_data()
    df = clean_and_preprocess(df)
    df = build_forward_return(df)
    df = build_all_features(df)

    # 确保特征列存在
    feature_cols = [c for c in feature_cols if c in df.columns]
    logger.info(f"数据: {len(df)} 行, {df[CODE_COL].nunique()} 只股票, "
                f"{len(feature_cols)} 维特征")

    # ---- 3. 确定预测日期 ----
    logger.info("\n[3/4] 确定预测日期...")
    prediction_dates = []
    if PREDICT_START_DATE and PREDICT_END_DATE:
        prediction_dates = get_weekly_prediction_dates(
            df, start_date=PREDICT_START_DATE, end_date=PREDICT_END_DATE)
        if prediction_dates:
            prediction_dates = [prediction_dates[-1]]  # 取最新一周
    if not prediction_dates:
        all_dates = get_trade_dates(df)
        fridays = [d for d in all_dates if d.dayofweek == 4]
        prediction_dates = [fridays[-1]] if fridays else [all_dates[-1]]

    logger.info(f"预测日期: {prediction_dates[-1].strftime('%Y-%m-%d')}")

    # ---- 4. 生成预测 ----
    logger.info("\n[4/4] 生成预测...")
    pred_date = prediction_dates[-1]

    historical_df = df[df[DATE_COL] <= pred_date].copy()

    pred_df = predict_returns(
        historical_df, pred_date, feature_cols,
        alphanet_models, lgbm_model, device,
    )

    if pred_df.empty:
        logger.error("预测结果为空!")
        return

    # 构建组合
    result = build_portfolio(pred_df)

    # ---- 保存结果 ----
    output_path = OUTPUT_DIR / "result.csv"
    result.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"\n预测结果已保存至: {output_path}")

    # ---- 验证 ----
    logger.info("\n输出验证:")
    logger.info(f"  列: {list(result.columns)}")
    logger.info(f"  股票数: {len(result)}")
    logger.info(f"  总权重: {result['weight'].sum():.6f}")
    n = len(result)
    tw = result["weight"].sum()
    assert n <= PREDICT_CONFIG["max_stocks"], f"股票数 {n} > {PREDICT_CONFIG['max_stocks']}"
    assert tw <= PREDICT_CONFIG["max_total_weight"] + 1e-8, f"总权重 {tw} > {PREDICT_CONFIG['max_total_weight']}"
    logger.info(f"  [OK] 股票数={n}≤5, 总权重={tw:.4f}≤{PREDICT_CONFIG['max_total_weight']}")

    logger.info(f"\n结果预览:\n{result.to_string()}")
    return result


if __name__ == "__main__":
    main()
