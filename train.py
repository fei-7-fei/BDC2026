"""
=============================================================================
训练脚本 — AlphaNet + LightGBM LambdaRank 集成训练
=============================================================================
训练策略：
- 5折 Purged Walk-Forward 时间序列交叉验证
- 滚动窗口 ~504天（2年）
- 近期样本指数衰减加权
- Cosine warmup + Cosine annealing 学习率调度
- 梯度累积 + Early Stopping

输出：models_ckpt/ 下的模型权重和配置
=============================================================================
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW

# 项目模块
from config import (
    ROOT_DIR, DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR,
    DATE_COL, CODE_COL, LOOKBACK_WINDOW, FORWARD_DAYS,
    ALPHANET_CONFIG, LOSS_CONFIG, TRAIN_CONFIG, PREDICT_CONFIG,
    USE_ROLLING_WINDOW, ROLLING_WINDOW_DAYS,
    RECENCY_WEIGHTING, RECENCY_WEIGHT_ALPHA,
)
from data_loader import (
    load_stock_data, clean_and_preprocess, build_forward_return,
    get_weekly_prediction_dates, get_trade_dates,
)
from features import build_all_features, _get_feature_columns
from dataset import StockSequenceDataset, FeatureScaler
from models.alpha_net import AlphaNet, WeightedRankingLoss, compute_ranking_metrics
from models.gbm_ranker import LightGBMStockRanker

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / f"train_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("train")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # RTX 5070 (sm_120) 稳定性设置
    torch.backends.cudnn.deterministic = TRAIN_CONFIG.get("cudnn_deterministic", False)
    torch.backends.cudnn.benchmark = TRAIN_CONFIG.get("cudnn_benchmark", False)
    # 禁用 nested tensor 避免 TransformerEncoder 死锁
    os.environ.setdefault("PYTORCH_NESTED_TENSOR", "0")
    # 设置 CUDA 内存分配策略
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ============================================================================
# 学习率调度器：Cosine Warmup
# ============================================================================

def _create_cosine_warmup_scheduler(optimizer, warmup_epochs: int, total_epochs: int, eta_min: float):
    base_lr = optimizer.param_groups[0]["lr"]

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return (eta_min + 0.5 * (base_lr - eta_min) * (1 + np.cos(np.pi * progress))) / base_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================================
# AlphaNet 训练
# ============================================================================

def train_alphanet(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[List[AlphaNet], List[FeatureScaler]]:
    """Purged Walk-Forward CV 训练 AlphaNet (RTX 5070 安全版)。"""
    cfg = TRAIN_CONFIG
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    logger.info(f"AlphaNet 训练设备: {device}")

    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA: {torch.version.cuda}, PyTorch: {torch.__version__}")
        logger.info(f"初始显存: {torch.cuda.memory_allocated()/1024**2:.0f}MB / "
                    f"{torch.cuda.memory_reserved()/1024**2:.0f}MB")
        # 初始清理
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    all_dates = sorted(df[DATE_COL].unique())
    n_dates = len(all_dates)
    n_folds = cfg["n_folds"]
    fold_bounds = np.linspace(0, n_dates - 1, n_folds + 1, dtype=int)

    models, scalers_list = [], []

    for fold in range(n_folds):
        # ---- CUDA 安全: 每折前清理显存 ----
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        logger.info(f"\n{'='*60}")
        logger.info(f"AlphaNet Fold {fold + 1}/{n_folds}")
        logger.info(f"{'='*60}")

        train_end = fold_bounds[fold + 1] - cfg["purge_gap"]
        val_start = fold_bounds[fold + 1]
        val_end = min(fold_bounds[min(fold + 2, n_folds)], n_dates - 1)

        if train_end < LOOKBACK_WINDOW:
            logger.warning(f"Fold {fold+1}: 训练数据不足，跳过")
            continue

        train_end_date = all_dates[train_end]
        val_start_date = all_dates[val_start]
        val_end_date = all_dates[val_end]

        # 滚动窗口
        if USE_ROLLING_WINDOW and train_end > ROLLING_WINDOW_DAYS:
            train_start = all_dates[train_end - ROLLING_WINDOW_DAYS]
            train_df = df[(df[DATE_COL] >= train_start) & (df[DATE_COL] <= train_end_date)].copy()
            logger.info(f"训练: {train_start.strftime('%Y-%m-%d')} → {train_end_date.strftime('%Y-%m-%d')}")
        else:
            train_df = df[df[DATE_COL] <= train_end_date].copy()

        val_df = df[(df[DATE_COL] >= val_start_date) & (df[DATE_COL] <= val_end_date)].copy()
        logger.info(f"验证: {val_start_date.strftime('%Y-%m-%d')} → {val_end_date.strftime('%Y-%m-%d')}")

        # 近期样本权重
        date_weights = None
        if RECENCY_WEIGHTING:
            td = sorted(train_df[DATE_COL].unique())
            t_max = len(td) - 1
            date_weights = {}
            for i, d in enumerate(td):
                date_weights[str(d)] = float(np.exp(-RECENCY_WEIGHT_ALPHA * (t_max - i) / max(t_max, 1)))

        # 标准化
        scaler = FeatureScaler()
        train_df = scaler.fit_transform(train_df, feature_cols)
        val_df = scaler.transform(val_df, feature_cols)
        scalers_list.append(scaler)

        # 验证集预测日期（周五）
        val_dates = sorted(val_df[DATE_COL].unique())
        val_pred_dates = [d for d in val_dates if d.dayofweek == 4] or val_dates[-1:]

        # Dataset & DataLoader
        train_ds = StockSequenceDataset(
            train_df, sorted(train_df[DATE_COL].unique()), feature_cols, normalize=False)
        val_ds = StockSequenceDataset(val_df, val_pred_dates, feature_cols, normalize=False)

        if len(train_ds) == 0 or len(val_ds) == 0:
            logger.warning(f"Fold {fold+1}: 样本为空，跳过")
            continue

        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                                  num_workers=0, collate_fn=lambda x: x[0])
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                                num_workers=0, collate_fn=lambda x: x[0])

        logger.info(f"训练样本: {len(train_ds)}, 验证样本: {len(val_ds)}")

        # 创建模型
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

        n_params = sum(p.numel() for p in model.parameters())
        logger.info(f"AlphaNet 参数量: {n_params:,}")

        # 优化器
        optimizer = AdamW(
            model.parameters(),
            lr=cfg["alphanet_lr"],
            weight_decay=cfg["alphanet_weight_decay"],
        )

        # 学习率调度
        scheduler = _create_cosine_warmup_scheduler(
            optimizer,
            warmup_epochs=cfg["alphanet_warmup_epochs"],
            total_epochs=cfg["alphanet_epochs"],
            eta_min=cfg["alphanet_lr"] * 0.01,
        )

        # 损失函数
        criterion = WeightedRankingLoss(
            temperature=LOSS_CONFIG["temperature"],
            margin=LOSS_CONFIG["margin"],
            top_k=LOSS_CONFIG["top_k"],
            alpha=LOSS_CONFIG["alpha"],
            beta=LOSS_CONFIG["beta"],
            gamma=LOSS_CONFIG["gamma"],
        )

        grad_accum = cfg["alphanet_grad_accum_steps"]
        best_ndcg = -float("inf")
        best_state = None
        patience_ctr = 0

        try:
            for epoch in range(cfg["alphanet_epochs"]):
                model.train()
                epoch_losses = []
                max_samples = cfg.get("alphanet_max_samples_per_epoch", 0)

                optimizer.zero_grad()
                accum_step = 0
                sample_count = 0
                nan_detected = False

                for batch in train_loader:
                    if not batch.get("valid", False):
                        continue

                    feats = batch["features"].to(device).unsqueeze(0)  # [1, N, L, F]
                    targets = batch["targets"].to(device).unsqueeze(0)   # [1, N]
                    masks = batch["masks"].to(device).unsqueeze(0)       # [1, N]

                    scores, _ = model(feats, masks)
                    loss_dict = criterion(scores, targets, masks)
                    loss = loss_dict["total_loss"] / grad_accum

                    # NaN 检测
                    if torch.isnan(loss) or torch.isinf(loss):
                        logger.warning(f"Fold {fold+1} Epoch {epoch+1}: NaN/Inf loss, 跳过该样本")
                        nan_detected = True
                        continue

                    # 近期样本加权
                    if date_weights:
                        dw = date_weights.get(batch.get("pred_date", ""), 1.0)
                        loss = loss * dw

                    loss.backward()
                    accum_step += 1

                    if accum_step == grad_accum:
                        # NaN 梯度检测
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["alphanet_grad_clip"])
                        if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                            logger.warning(f"Fold {fold+1} Epoch {epoch+1}: NaN grad, 跳过此步")
                            optimizer.zero_grad()
                            accum_step = 0
                            continue
                        optimizer.step()
                        optimizer.zero_grad()
                        accum_step = 0

                    epoch_losses.append(loss.item() * grad_accum)
                    sample_count += 1
                    if max_samples > 0 and sample_count >= max_samples:
                        break

                # 处理剩余梯度
                if accum_step > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["alphanet_grad_clip"])
                    if not (torch.isnan(grad_norm) or torch.isinf(grad_norm)):
                        optimizer.step()
                    optimizer.zero_grad()

                scheduler.step()
                avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0

                if nan_detected and not epoch_losses:
                    logger.error(f"Fold {fold+1} Epoch {epoch+1}: 全部NaN, 终止此折")
                    break

                # 验证
                val_metrics = _validate_alphanet(model, val_loader, criterion, device)

                # CUDA 同步 (防止异步操作积累)
                if device.type == "cuda":
                    torch.cuda.synchronize()

                lr = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"Epoch {epoch+1:3d}/{cfg['alphanet_epochs']} | "
                    f"Loss: {avg_loss:.4f} | Val Loss: {val_metrics['total_loss']:.4f} | "
                    f"NDCG@5: {val_metrics['ndcg@k']:.4f} | Hit@5: {val_metrics['hit_rate@k']:.4f} | "
                    f"AvgRet: {val_metrics['avg_return_topk']:.4f} | LR: {lr:.2e}"
                )

                if val_metrics["ndcg@k"] > best_ndcg:
                    best_ndcg = val_metrics["ndcg@k"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_ctr = 0

                    ckpt_path = MODEL_DIR / f"alphanet_fold{fold+1}.pt"
                    torch.save({
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_ndcg": best_ndcg,
                        "feature_cols": feature_cols,
                        "config": ALPHANET_CONFIG,
                    }, ckpt_path)
                    logger.info(f"  [OK] 保存最佳模型: {ckpt_path}")
                else:
                    patience_ctr += 1

                if patience_ctr >= cfg["alphanet_patience"]:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        except torch.cuda.OutOfMemoryError:
            logger.error(f"Fold {fold+1}: CUDA OOM! 跳过此折")
            torch.cuda.empty_cache()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"Fold {fold+1}: CUDA OOM! 跳过此折")
                torch.cuda.empty_cache()
            else:
                logger.error(f"Fold {fold+1}: RuntimeError — {e}")
                torch.cuda.empty_cache()

        if best_state is not None:
            model.load_state_dict(best_state)
        models.append(model)

    return models, scalers_list


def _validate_alphanet(model, val_loader, criterion, device):
    model.eval()
    total_losses, per_date_metrics = [], []

    with torch.no_grad():
        for batch in val_loader:
            if not batch.get("valid", False):
                continue
            feats = batch["features"].to(device).unsqueeze(0)
            targets = batch["targets"].to(device).unsqueeze(0)
            masks = batch["masks"].to(device).unsqueeze(0)

            scores, _ = model(feats, masks)
            ld = criterion(scores, targets, masks)
            total_losses.append(ld["total_loss"].item())
            ranking = compute_ranking_metrics(scores.cpu(), targets.cpu(), masks.cpu(), top_k=5)
            per_date_metrics.append(ranking)

    metrics = {"total_loss": np.mean(total_losses) if total_losses else float("inf")}
    if per_date_metrics:
        for key in per_date_metrics[0]:
            metrics[key] = np.mean([m[key] for m in per_date_metrics])
    return metrics


# ============================================================================
# LightGBM 训练
# ============================================================================

def train_lgbm(df: pd.DataFrame, feature_cols: List[str]) -> LightGBMStockRanker:
    """训练 LightGBM LambdaRank 模型。"""
    logger.info(f"\n{'='*60}")
    logger.info("训练 LightGBM LambdaRank 模型")
    logger.info(f"{'='*60}")

    model = LightGBMStockRanker(feature_cols=feature_cols)
    model.fit(
        df=df,
        feature_cols=feature_cols,
        target_col="forward_return",
        date_col=DATE_COL,
        n_folds=TRAIN_CONFIG["n_folds"],
        purge_gap=TRAIN_CONFIG["purge_gap"],
        verbose=True,
    )

    # 特征重要性
    imp = model.get_feature_importance(top_n=30)
    if not imp.empty:
        logger.info(f"\nTop-10 特征重要性:\n{imp.head(10).to_string()}")

    return model


# ============================================================================
# 主函数
# ============================================================================

def main():
    logger.info("=" * 70)
    logger.info("BDC2026 沪深300股票组合预测 — 模型训练")
    logger.info("=" * 70)

    set_seed(TRAIN_CONFIG["random_seed"])

    # ---- 1. 加载数据 ----
    logger.info("\n[1/5] 加载数据...")
    df = load_stock_data()
    df = clean_and_preprocess(df)
    logger.info(f"数据: {len(df)} 行, {df[CODE_COL].nunique()} 只股票, "
                f"{df[DATE_COL].nunique()} 个交易日")

    # ---- 2. 构建标签 ----
    logger.info("\n[2/5] 构建目标变量...")
    df = build_forward_return(df)

    # ---- 3. 特征工程 ----
    logger.info("\n[3/5] 特征工程...")
    df = build_all_features(df)
    feature_cols = _get_feature_columns(df)
    logger.info(f"特征总数: {len(feature_cols)}")

    # ---- 4. 训练模型 ----
    logger.info("\n[4/5] 训练模型...")
    model_type = TRAIN_CONFIG["model_type"]

    if model_type in ("alphanet", "ensemble"):
        alphanet_models, alphanet_scalers = train_alphanet(df, feature_cols)
        # 保存 scalers
        import joblib
        joblib.dump(alphanet_scalers, MODEL_DIR / "alphanet_scalers.pkl")

    if model_type in ("lgbm", "ensemble"):
        lgbm_model = train_lgbm(df, feature_cols)
        lgbm_model.save(str(MODEL_DIR / "lgbm_model.pkl"))

    # 保存配置
    with open(MODEL_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "feature_cols": feature_cols,
            "model_type": model_type,
            "n_folds": TRAIN_CONFIG["n_folds"],
            "alphanet_config": ALPHANET_CONFIG,
            "loss_config": LOSS_CONFIG,
        }, f, indent=2, ensure_ascii=False)

    # ---- 5. 完成 ----
    logger.info("\n[5/5] 训练完成!")
    logger.info(f"模型保存至: {MODEL_DIR}")


if __name__ == "__main__":
    main()
