"""
=============================================================================
快速完成脚本 — 跳过已卡死的 AlphaNet 训练，直接用已有checkpoint + LightGBM → 出结果
=============================================================================
"""
import os, sys, json, logging, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib

sys.path.insert(0, os.path.dirname(__file__))
# Token should be set via environment variable
# os.environ["TUSHARE_TOKEN"] = "your_token_here"

from config import (
    ROOT_DIR, DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR,
    DATE_COL, CODE_COL, LOOKBACK_WINDOW, FORWARD_DAYS,
    ALPHANET_CONFIG, LOSS_CONFIG, TRAIN_CONFIG, PREDICT_CONFIG,
    USE_ROLLING_WINDOW, ROLLING_WINDOW_DAYS,
    PREDICT_START_DATE, PREDICT_END_DATE,
)
from data_loader import (
    load_stock_data, clean_and_preprocess, build_forward_return,
    get_weekly_prediction_dates, get_trade_dates,
)
from features import build_all_features, _get_feature_columns
from dataset import StockSequenceDataset, FeatureScaler
from models.gbm_ranker import LightGBMStockRanker
from models.alpha_net import AlphaNet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("finish")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # =====================================================================
    # 1. 加载数据
    # =====================================================================
    logger.info("[1/6] Loading data...")
    df = load_stock_data(
        start_date="20150101", end_date="20260610",
        use_cache=True, fetch_aux=False,
    )
    df = clean_and_preprocess(df)
    df = build_forward_return(df)
    logger.info(f"Loaded: {len(df):,} rows, {df[CODE_COL].nunique()} stocks")

    # =====================================================================
    # 2. Feature engineering
    # =====================================================================
    logger.info("[2/6] Building features...")
    df = build_all_features(df)
    feature_cols = _get_feature_columns(df)
    logger.info(f"Features: {len(feature_cols)} dims")

    # =====================================================================
    # 3. Save model_config.json
    # =====================================================================
    logger.info("[3/6] Saving model config...")
    model_type = TRAIN_CONFIG.get("model_type", "ensemble")
    n_folds = TRAIN_CONFIG["n_folds"]
    with open(MODEL_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "feature_cols": feature_cols,
            "model_type": model_type,
            "n_folds": n_folds,
            "alphanet_config": ALPHANET_CONFIG,
            "loss_config": LOSS_CONFIG,
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"Config saved, n_folds={n_folds}")

    # =====================================================================
    # 4. Train LightGBM LambdaRank (CPU, fast)
    # =====================================================================
    logger.info("[4/6] Training LightGBM LambdaRank...")
    lgbm = LightGBMStockRanker(feature_cols=feature_cols)
    lgbm.fit(
        df=df,
        feature_cols=feature_cols,
        target_col="forward_return",
        date_col=DATE_COL,
        n_folds=TRAIN_CONFIG["n_folds"],
        purge_gap=TRAIN_CONFIG["purge_gap"],
        verbose=True,
    )
    lgbm.save(str(MODEL_DIR / "lgbm_model.pkl"))
    logger.info("LightGBM model saved")

    # Feature importance
    imp = lgbm.get_feature_importance(top_n=20)
    if not imp.empty:
        logger.info(f"Top-10 features:\n{imp.head(10).to_string()}")

    # =====================================================================
    # 5. Load models and predict
    # =====================================================================
    logger.info("[5/6] Loading models and predicting...")
    device = torch.device(TRAIN_CONFIG["device"] if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load AlphaNet checkpoints
    alphanet_models = []
    for fold in range(1, n_folds + 1):
        ckpt = MODEL_DIR / f"alphanet_fold{fold}.pt"
        if ckpt.exists():
            logger.info(f"  Loading fold {fold}...")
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
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            alphanet_models.append(model)
    logger.info(f"Loaded {len(alphanet_models)} AlphaNet models")

    # Determine latest prediction date
    pred_dates = get_weekly_prediction_dates(
        df, start_date=PREDICT_START_DATE, end_date=PREDICT_END_DATE)
    if not pred_dates:
        # Fallback: use last available Friday
        all_dates = sorted(df[DATE_COL].unique())
        fridays = [d for d in all_dates if d.dayofweek == 4]
        pred_dates = [fridays[-1]] if fridays else [all_dates[-1]]

    pred_date = pd.Timestamp(pred_dates[-1])
    logger.info(f"Prediction date: {pred_date.date()}")

    # Build prediction dataset
    pred_ds = StockSequenceDataset(
        df, [pred_date], feature_cols,
        lookback=LOOKBACK_WINDOW, normalize=False, require_future=False,
    )

    if len(pred_ds) == 0:
        logger.error("No prediction sample!")
        return

    sample = pred_ds[0]
    if not sample.get("valid"):
        logger.error("Invalid prediction sample!")
        return

    stock_codes = sample["stock_codes"]

    # --- AlphaNet ensemble ---
    alpha_scores = None
    if alphanet_models:
        fold_preds = []
        feats = sample["features"].to(device).unsqueeze(0)
        masks = sample["masks"].to(device).unsqueeze(0)
        for model in alphanet_models:
            with torch.no_grad():
                s, _ = model(feats, masks)
                fold_preds.append(s.cpu().numpy()[0])
        tf_avg = np.mean(fold_preds, axis=0)
        alpha_scores = (tf_avg - np.nanmean(tf_avg)) / (np.nanstd(tf_avg) + 1e-8)

    # --- LightGBM ---
    flat = pd.DataFrame(sample["features"].numpy()[:, -1, :], columns=feature_cols)
    lgb_scores = lgbm.predict(flat, feature_cols)
    lgb_scores = (lgb_scores - np.nanmean(lgb_scores)) / (np.nanstd(lgb_scores) + 1e-8)

    # --- Ensemble ---
    if alpha_scores is not None:
        combined = np.mean([alpha_scores, lgb_scores], axis=0)
    else:
        combined = lgb_scores

    # =====================================================================
    # 6. Build portfolio → result.csv
    # =====================================================================
    logger.info("[6/6] Building portfolio...")
    max_stocks = PREDICT_CONFIG.get("max_stocks", 5)
    total_weight = PREDICT_CONFIG.get("max_total_weight", 1.0)
   top_k = min(max_stocks, len(stock_codes))

    # ---- HS300 成分股过滤 ----
    try:
        from data_loader import get_current_hs300_stock_ids
        hs300_codes = get_current_hs300_stock_ids()
        hs300_mask = np.array([str(c) in hs300_codes for c in stock_codes])
        combined = combined[hs300_mask]
        stock_codes = [c for i, c in enumerate(stock_codes) if hs300_mask[i]]
        top_k = min(max_stocks, len(stock_codes))
    except Exception as e:
        logger.warning(f"HS300过滤失败({e})，跳过成分股检查")

   # Get top-K indices by combined score
    top_indices = np.argsort(combined)[::-1][:top_k]
    top_codes = [str(stock_codes[i]) for i in top_indices]
    top_scores = combined[top_indices]

    # Softmax weights, sum ≤ total_weight
    weights = np.exp(top_scores - np.max(top_scores))
    weights = weights / weights.sum() * total_weight

    result = pd.DataFrame({
        "stock_id": top_codes,
        "weight": np.round(weights, 6),
    })

    # Ensure correct format
    result["stock_id"] = result["stock_id"].astype(str)
    result["weight"] = result["weight"].astype(float)

    output_path = OUTPUT_DIR / "result.csv"
    result.to_csv(output_path, index=False, encoding="utf-8")
    logger.info(f"\n{'='*60}")
    logger.info(f"Result saved to: {output_path}")
    logger.info(f"Stocks: {len(result)}, Total weight: {result['weight'].sum():.4f}")
    logger.info(f"\n{result.to_string()}")
    logger.info(f"\nTop-5 predictions:")
    for _, row in result.iterrows():
        logger.info(f"  {row['stock_id']}: weight={row['weight']:.4f}")

    print(f"\n[OK] Done! Output: {output_path}")
    return result


if __name__ == "__main__":
    main()
