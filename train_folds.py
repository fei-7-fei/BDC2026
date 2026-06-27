"""
=============================================================================
多进程分折训练 — 每个 AlphaNet fold 在独立子进程中运行。
用法: python train_folds.py
=============================================================================
"""
import os, sys, json, gc, logging, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
# Token should be set via environment variable
# os.environ["TUSHARE_TOKEN"] = "your_token_here"

from config import (
    ROOT_DIR, DATA_DIR, OUTPUT_DIR, MODEL_DIR,
    DATE_COL, CODE_COL, LOOKBACK_WINDOW,
    TRAIN_CONFIG, ALPHANET_CONFIG, LOSS_CONFIG, PREDICT_CONFIG,
    PREDICT_START_DATE, PREDICT_END_DATE,
)
from data_loader import (
    load_stock_data, clean_and_preprocess, build_forward_return,
    get_weekly_prediction_dates,
)
from features import build_all_features, _get_feature_columns
from dataset import StockSequenceDataset
from models.gbm_ranker import LightGBMStockRanker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train_folds")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_CACHE = DATA_DIR / "features_cache.pkl"
TRAIN_SCRIPT = ROOT_DIR / "train_one_fold.py"


def build_and_cache_features():
    logger.info("=== Loading data ===")
    df = load_stock_data(start_date="20150101", end_date="20260610", use_cache=True, fetch_aux=False)
    df = clean_and_preprocess(df)
    df = build_forward_return(df)
    logger.info(f"Data: {len(df):,} rows, {df[CODE_COL].nunique()} stocks")

    logger.info("=== Building features ===")
    df = build_all_features(df)
    feature_cols = _get_feature_columns(df)
    logger.info(f"Features: {len(feature_cols)} dims")

    df.to_pickle(FEATURES_CACHE)
    logger.info(f"Features cached: {FEATURES_CACHE}")
    return feature_cols


def train_fold_subprocess(fold: int) -> bool:
    """在子进程中训练单个 fold。"""
    logger.info(f"Starting Fold {fold+1} subprocess...")
    t0 = time.time()

    log_file = ROOT_DIR / f"_fold{fold+1}_log.txt"
    try:
        with open(log_file, "w") as lf:
            result = subprocess.run(
                [sys.executable, str(TRAIN_SCRIPT), str(fold), str(FEATURES_CACHE)],
                cwd=str(ROOT_DIR),
                stdout=lf, stderr=subprocess.STDOUT,
                text=True,
                timeout=7200,
            )
        elapsed = time.time() - t0

        # Print last 20 lines of log
        if log_file.exists():
            lines = log_file.read_text().split("\n")
            for line in lines[-20:]:
                if line.strip():
                    logger.info(f"[Fold{fold+1}] {line.strip()[:200]}")

        ckpt = MODEL_DIR / f"alphanet_fold{fold+1}.pt"
        done = MODEL_DIR / f"fold{fold+1}_done.txt"

        if ckpt.exists() or done.exists():
            logger.info(f"Fold {fold+1} done ({elapsed/60:.1f} min)")
            log_file.unlink(missing_ok=True)
            return True
        else:
            logger.error(f"Fold {fold+1}: no checkpoint (exit={result.returncode})")
            logger.error(f"Full log: {log_file}")
            return False

    except subprocess.TimeoutExpired:
        logger.error(f"Fold {fold+1}: timeout (log: {log_file})")
        return False


def train_lgbm_and_predict(feature_cols: list, available_folds: list):
    df = pd.read_pickle(FEATURES_CACHE)
    try:
        import torch
        device_str = TRAIN_CONFIG["device"] if torch.cuda.is_available() else "cpu"
    except ImportError:
        device_str = "cpu"

    # ---- LightGBM ----
    logger.info("\n=== Training LightGBM LambdaRank ===")
    n_lgb_folds = min(len(available_folds), 4) if available_folds else 5
    lgbm = LightGBMStockRanker(feature_cols=feature_cols)
    lgbm.fit(
        df=df, feature_cols=feature_cols, target_col="forward_return",
        date_col=DATE_COL, n_folds=n_lgb_folds, purge_gap=TRAIN_CONFIG["purge_gap"],
        verbose=True,
    )
    lgbm.save(str(MODEL_DIR / "lgbm_model.pkl"))

    imp = lgbm.get_feature_importance(top_n=20)
    if not imp.empty:
        logger.info(f"Top-10 LGBM features:\n{imp.head(10).to_string()}")

    # ---- Save config ----
    n_available = len(available_folds)
    with open(MODEL_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "feature_cols": feature_cols,
            "model_type": "ensemble" if n_available > 0 else "lgbm",
            "n_folds": max(n_available, n_lgb_folds),
            "alphanet_config": ALPHANET_CONFIG,
            "loss_config": LOSS_CONFIG,
        }, f, indent=2, ensure_ascii=False)

    # ---- Predict ----
    logger.info("\n=== Predicting ===")
    import torch
    device = torch.device(device_str)

    pred_dates = get_weekly_prediction_dates(df, PREDICT_START_DATE, PREDICT_END_DATE)
    if not pred_dates:
        all_dates = sorted(df[DATE_COL].unique())
        fridays = [d for d in all_dates if d.dayofweek == 4]
        pred_dates = [fridays[-1]] if fridays else [all_dates[-1]]
    pred_date = pd.Timestamp(pred_dates[-1])
    logger.info(f"Prediction date: {pred_date.date()}")

    pred_ds = StockSequenceDataset(
        df, [pred_date], feature_cols, lookback=LOOKBACK_WINDOW,
        normalize=False, require_future=False,
    )
    sample = pred_ds[0]
    stock_codes = sample["stock_codes"]

    # AlphaNet ensemble
    alpha_scores = None
    if n_available > 0:
        from models.alpha_net import AlphaNet
        valid_keys = ['d_model','gru_hidden','gru_layers','conv_kernels','nhead',
                      'num_cross_layers','dim_feedforward','dropout','activation','max_seq_len']
        ac = {k:v for k,v in ALPHANET_CONFIG.items() if k in valid_keys}
        feats = sample["features"].to(device).unsqueeze(0)
        masks = sample["masks"].to(device).unsqueeze(0)
        fold_preds = []
        for fold in available_folds:
            ckpt = torch.load(MODEL_DIR / f"alphanet_fold{fold}.pt", map_location=device, weights_only=False)
            model = AlphaNet(input_dim=len(feature_cols), **ac).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            with torch.no_grad():
                s, _ = model(feats, masks)
                fold_preds.append(s.cpu().numpy()[0])
        tf_avg = np.mean(fold_preds, axis=0)
        alpha_scores = (tf_avg - np.nanmean(tf_avg)) / (np.nanstd(tf_avg) + 1e-8)

    # LightGBM
    flat = pd.DataFrame(sample["features"].numpy()[:, -1, :], columns=feature_cols)
    lgb_scores = lgbm.predict(flat, feature_cols)
    lgb_scores = (lgb_scores - np.nanmean(lgb_scores)) / (np.nanstd(lgb_scores) + 1e-8)

    # Ensemble
    if alpha_scores is not None:
        combined = np.mean([alpha_scores, lgb_scores], axis=0)
    else:
        combined = lgb_scores

    # Top-5 portfolio
    max_stocks = PREDICT_CONFIG.get("max_stocks", 5)
    total_weight = PREDICT_CONFIG.get("max_total_weight", 1.0)
    top_k = min(max_stocks, len(stock_codes))
    top_indices = np.argsort(combined)[::-1][:top_k]
    top_codes = [str(stock_codes[i]) for i in top_indices]
    top_scores = combined[top_indices]
    weights = np.exp(top_scores - np.max(top_scores))
    weights = weights / weights.sum() * total_weight

    result = pd.DataFrame({"stock_id": top_codes, "weight": np.round(weights, 6)})
    output_path = OUTPUT_DIR / "result.csv"
    result.to_csv(output_path, index=False, encoding="utf-8")

    logger.info(f"\n{'='*60}")
    logger.info(f"Result: {output_path}")
    logger.info(f"\n{result.to_string()}")
    logger.info(f"Total weight: {result['weight'].sum():.4f}")
    print(f"\n[OK] Done! Output: {output_path}")
    return result


def main():
    t0 = time.time()

    # 1. Build/cache features
    if not FEATURES_CACHE.exists():
        feature_cols = build_and_cache_features()
    else:
        logger.info(f"Loading cached features: {FEATURES_CACHE}")
        df = pd.read_pickle(FEATURES_CACHE)
        feature_cols = _get_feature_columns(df)

    # 2. Train each fold in subprocess
    n_folds = TRAIN_CONFIG["n_folds"]
    available_folds = []
    for fold in range(n_folds):
        ok = train_fold_subprocess(fold)
        if ok:
            available_folds.append(fold + 1)
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        time.sleep(5)

    logger.info(f"\nAlphaNet: {len(available_folds)}/{n_folds} folds completed: {available_folds}")

    # 3. LightGBM + Predict
    train_lgbm_and_predict(feature_cols, available_folds)

    elapsed = (time.time() - t0) / 60
    logger.info(f"\nTotal time: {elapsed:.1f} min")


if __name__ == "__main__":
    main()
