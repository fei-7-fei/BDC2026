"""
=============================================================================
AlphaNet + LightGBM 集成 vs LightGBM 对比回测
每5期抽样，AlphaNet 用快速模式(5 epochs, 2 folds)
=============================================================================
"""
import os, sys, logging, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    DATA_DIR, OUTPUT_DIR, DATE_COL, CODE_COL, LOOKBACK_WINDOW,
    TRAIN_CONFIG, ALPHANET_CONFIG, LOSS_CONFIG, PREDICT_CONFIG,
)
from features import _get_feature_columns
from models.gbm_ranker import LightGBMStockRanker
from models.alpha_net import AlphaNet, WeightedRankingLoss
from dataset import StockSequenceDataset
from data_loader import get_weekly_prediction_dates
from torch.optim import AdamW
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ensemble_bt")

FEATURES_CACHE = DATA_DIR / "features_cache.pkl"
BACKTEST_START = "2025-01-01"
BACKTEST_END = "2026-03-31"
SAMPLE_EVERY = 10  # 每5期抽样
TOP_K = 5

# AlphaNet 快速训练参数
FAST_EPOCHS = 3
FAST_FOLDS = 1  # 只用1折加速

def main():
    t0 = time.time()
    
    # 加载特征
    logger.info("加载特征缓存...")
    df = pd.read_pickle(FEATURES_CACHE)
    feature_cols = _get_feature_columns(df)
    df = df.sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)

    # 确保 forward_return_open 存在
    if "forward_return_open" not in df.columns:
        next_open = df.groupby(CODE_COL)["open"].shift(-1)
        future_open = df.groupby(CODE_COL)["open"].shift(-5)
        df["forward_return_open"] = (future_open / next_open) - 1.0
        df["forward_return_open"] = df["forward_return_open"].astype(np.float32)
    
    pred_dates_all = get_weekly_prediction_dates(df, BACKTEST_START, BACKTEST_END)
    sampled = [pd.Timestamp(d) for d in pred_dates_all[::SAMPLE_EVERY]]
    logger.info(f"抽样 {len(sampled)}/{len(pred_dates_all)} 期")
    
    device = torch.device(TRAIN_CONFIG["device"] if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")
    
    results = []
    
    for i, pred_date in enumerate(sampled):
        t_period = time.time()
        
        # ---- 切训练集 ----
        train_mask = df[DATE_COL] < pred_date
        train_df = df[train_mask].copy()
        train_dates = sorted(train_df[DATE_COL].unique())
        if len(train_dates) < 252:
            continue
        if len(train_dates) > 504:
            train_df = train_df[train_df[DATE_COL] >= train_dates[-504]].copy()
        
        tunable = [c for c in feature_cols if c in train_df.columns]
        
        # ---- 获取当期真实收益 ----
        today = df[DATE_COL] == pred_date
        actual = df.loc[today, [CODE_COL, "forward_return_open"]].dropna()
        actual_map = actual.set_index(CODE_COL)["forward_return_open"].to_dict()
        today_stocks = df.loc[today, CODE_COL].unique()
        
        # ==== 训练 AlphaNet (快速) ====
        alpha_scores = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        all_dates = sorted(train_df[DATE_COL].unique())
        n_dates = len(all_dates)
        fold_bounds = np.linspace(0, n_dates-1, FAST_FOLDS+1, dtype=int)
        
        for fold in range(FAST_FOLDS):
            try:
                train_end = fold_bounds[fold+1] - 1
                val_start = fold_bounds[fold+1]
                val_end = min(fold_bounds[min(fold+2, FAST_FOLDS)], n_dates-1)
                
                ft = train_df[train_df[DATE_COL] <= all_dates[train_end]].copy()
                fv = train_df[(train_df[DATE_COL] >= all_dates[val_start]) & 
                              (train_df[DATE_COL] <= all_dates[val_end])].copy()
                
                train_ds = StockSequenceDataset(ft, sorted(ft[DATE_COL].unique()), 
                                                tunable, normalize=False)
                train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, 
                                         num_workers=0, collate_fn=lambda x: x[0])
                
                model = AlphaNet(input_dim=len(tunable), d_model=96, gru_hidden=96,
                                gru_layers=2, conv_kernels=[3,5,10,20], nhead=2,
                                num_cross_layers=1, dim_feedforward=192, dropout=0.2,
                                activation="gelu", max_seq_len=60).to(device)
                
                opt = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
                criterion = WeightedRankingLoss(temperature=0.5, margin=0.005, 
                                                top_k=5, alpha=0.3, beta=0.35, gamma=0.35)
                
                model.train()
                max_per_epoch = 16
                for ep in range(FAST_EPOCHS):
                    sample_count = 0
                    for batch in train_loader:
                        if not batch.get("valid", False):
                            continue
                        f = batch["features"].to(device).unsqueeze(0)
                        t = batch["targets"].to(device).unsqueeze(0)
                        m = batch["masks"].to(device).unsqueeze(0)
                        s, _ = model(f, m)
                        loss_dict = criterion(s, t, m)
                        loss = loss_dict["total_loss"]
                        if torch.isnan(loss):
                            continue
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        sample_count += 1
                        if sample_count >= max_per_epoch:
                            break
                
                # 预测
                pred_ds = StockSequenceDataset(df, [pred_date], tunable, lookback=60,
                                               normalize=False, require_future=False)
                if len(pred_ds) > 0:
                    sample = pred_ds[0]
                    if sample.get("valid"):
                        model.eval()
                        with torch.no_grad():
                            fs = sample["features"].to(device).unsqueeze(0)
                            ms = sample["masks"].to(device).unsqueeze(0)
                            scores_nn, _ = model(fs, ms)
                            fold_scores = scores_nn.cpu().numpy()[0]
                            if alpha_scores is None:
                                alpha_scores = np.zeros(len(fold_scores))
                            alpha_scores += fold_scores / FAST_FOLDS
                
                del model; opt = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as e:
                continue
        
        # ==== 训练 LightGBM ====
        lgbm = LightGBMStockRanker(feature_cols=tunable)
        try:
            lgbm.fit(df=train_df, feature_cols=tunable, target_col="forward_return",
                     date_col=DATE_COL, n_folds=2, purge_gap=2, verbose=False)
        except:
            continue
        
        # ==== 预测 ====
        pred_df = df.loc[today].copy()
        if len(pred_df) == 0:
            continue
        
        Xp = pred_df[[c for c in tunable if c in pred_df.columns]].fillna(0)
        lgb_scores = lgbm.predict(Xp, tunable)
        
        # Ensemble
        if alpha_scores is not None and len(alpha_scores) == len(lgb_scores):
            alpha_norm = (alpha_scores - np.nanmean(alpha_scores)) / (np.nanstd(alpha_scores) + 1e-8)
            lgb_norm = (lgb_scores - np.nanmean(lgb_scores)) / (np.nanstd(lgb_scores) + 1e-8)
            ensemble = np.mean([alpha_norm, lgb_norm], axis=0)
            # LightGBM only
            lgb_only = lgb_norm
            # AlphaNet only
            alpha_only = alpha_norm
        else:
            lgb_norm = (lgb_scores - np.nanmean(lgb_scores)) / (np.nanstd(lgb_scores) + 1e-8)
            ensemble = lgb_norm
            lgb_only = lgb_norm
            alpha_only = None
        
        codes = pred_df[CODE_COL].tolist()
        
        # Top-5 Ensemble
        top5_idx = np.argsort(ensemble)[::-1][:TOP_K]
        top5_ret = [actual_map.get(str(codes[idx]), np.nan) for idx in top5_idx]
        
        # Top-5 LGBM only
        top5_lgb_idx = np.argsort(lgb_only)[::-1][:TOP_K]
        top5_lgb_ret = [actual_map.get(str(codes[idx]), np.nan) for idx in top5_lgb_idx]
        
        # Top-5 AlphaNet only
        if alpha_only is not None:
            top5_alpha_idx = np.argsort(alpha_only)[::-1][:TOP_K]
            top5_alpha_ret = [actual_map.get(str(codes[idx]), np.nan) for idx in top5_alpha_idx]
        else:
            top5_alpha_ret = [np.nan]*TOP_K
        
        results.append({
            "pred_date": pred_date,
            "ensemble_ret": np.nanmean(top5_ret),
            "lgbm_ret": np.nanmean(top5_lgb_ret),
            "alpha_ret": np.nanmean(top5_alpha_ret),
            "ensemble_hit": np.nansum([1 if r>0 else 0 for r in top5_ret]),
            "lgbm_hit": np.nansum([1 if r>0 else 0 for r in top5_lgb_ret]),
        })
        
        elapsed = time.time() - t_period
        logger.info(f"  [{i+1:3d}/{len(sampled)}] {pred_date.date()} "
                    f"Ens={np.nanmean(top5_ret):.4f} LGB={np.nanmean(top5_lgb_ret):.4f} "
                    f"Alpha={np.nanmean(top5_alpha_ret):.4f} ({elapsed:.0f}s)")
    
    # ==== 汇总 ====
    rdf = pd.DataFrame(results)
    
    print(f"\n{'='*60}")
    print(f"集成模型 vs 纯模型 对比 (n={len(rdf)})")
    print(f"{'='*60}")
    
    for name, col in [("集成 (Alpha+LGB)", "ensemble_ret"), 
                       ("纯 LightGBM", "lgbm_ret"),
                       ("纯 AlphaNet", "alpha_ret")]:
        rets = rdf[col].dropna().values
        if len(rets) == 0:
            continue
        avg = np.mean(rets)
        std = np.std(rets)
        cum = (1+rets).prod() - 1
        sharpe = avg/(std+1e-12)*np.sqrt(52)
        win = np.mean(rets > 0)
        
        peak = np.maximum.accumulate(np.cumprod(1+rets))
        maxdd = np.min(np.cumprod(1+rets)/peak - 1)
        
        print(f"\n{name}:")
        print(f"  累计收益: {cum*100:+.1f}%  年化: {avg*52*100:+.1f}%")
        print(f"  夏普: {sharpe:.2f}  最大回撤: {maxdd*100:.1f}%  胜率: {win:.1%}")
    
    print(f"\n总耗时: {(time.time()-t0)/60:.1f} 分钟")
    return rdf

if __name__ == "__main__":
    main()
