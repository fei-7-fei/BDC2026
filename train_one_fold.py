"""
=============================================================================
单折 AlphaNet 训练 — 独立进程运行，命令行参数指定 fold index
用法: python train_one_fold.py <fold_id> <features_pkl_path>
=============================================================================
"""
import os, sys, json, logging
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.optim import AdamW
from torch.utils.data import DataLoader

# 路径设置
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
os.environ["TUSHARE_TOKEN"] = os.environ.get("TUSHARE_TOKEN", "")
os.environ["PYTORCH_NESTED_TENSOR"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# CUDA 安全设置
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False

from config import (
    DATA_DIR, MODEL_DIR, DATE_COL, CODE_COL, LOOKBACK_WINDOW,
    ALPHANET_CONFIG, LOSS_CONFIG, TRAIN_CONFIG,
    USE_ROLLING_WINDOW, ROLLING_WINDOW_DAYS,
    RECENCY_WEIGHTING, RECENCY_WEIGHT_ALPHA,
)
from dataset import StockSequenceDataset, FeatureScaler
from models.alpha_net import AlphaNet, WeightedRankingLoss, compute_ranking_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("fold_train")


def main():
    if len(sys.argv) < 3:
        print("Usage: python train_one_fold.py <fold_id> <features_pkl>")
        sys.exit(1)

    fold = int(sys.argv[1])
    features_path = sys.argv[2]

    # 设置 fold 号到日志前缀
    fold_prefix = f"Fold{fold+1}"
    for h in logger.handlers:
        h.setFormatter(logging.Formatter(f"%(asctime)s [%(levelname)s] {fold_prefix}: %(message)s"))

    logger.info(f"Starting fold {fold+1}")

    cfg = TRAIN_CONFIG
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # 加载特征
    df = pd.read_pickle(features_path)
    feature_cols = [c for c in df.columns if c not in {
        DATE_COL, CODE_COL, "open", "high", "low", "close", "volume",
        "amount", "pre_close", "forward_return", "trade_status", "isST",
        "pe_ttm", "pb_mrq", "industry",
        "ret_1d", "ret_5d", "ret_20d", "log_ret_1d",
        "high_low_ratio", "close_position", "amplitude",
        "typical_price", "tr", "volume_change", "amount_change", "vwap",
        "pct_chg", "change",
    }]

    logger.info(f"Features: {len(feature_cols)} dims")

    all_dates = sorted(df[DATE_COL].unique())
    n_dates = len(all_dates)
    n_folds = cfg["n_folds"]
    fold_bounds = np.linspace(0, n_dates - 1, n_folds + 1, dtype=int)

    if fold >= n_folds:
        logger.error(f"Fold {fold} >= n_folds {n_folds}")
        sys.exit(1)

    train_end = fold_bounds[fold + 1] - cfg["purge_gap"]
    val_start = fold_bounds[fold + 1]
    val_end = min(fold_bounds[min(fold + 2, n_folds)], n_dates - 1)

    if train_end < LOOKBACK_WINDOW:
        logger.warning(f"Not enough training data, skipping")
        sys.exit(0)

    train_end_date = all_dates[train_end]
    val_start_date = all_dates[val_start]
    val_end_date = all_dates[val_end]

    # 滚动窗口
    if USE_ROLLING_WINDOW and train_end > ROLLING_WINDOW_DAYS:
        train_start = all_dates[train_end - ROLLING_WINDOW_DAYS]
        train_df = df[(df[DATE_COL] >= train_start) & (df[DATE_COL] <= train_end_date)].copy()
        logger.info(f"Train: {train_start.date()} -> {train_end_date.date()}")
    else:
        train_df = df[df[DATE_COL] <= train_end_date].copy()

    val_df = df[(df[DATE_COL] >= val_start_date) & (df[DATE_COL] <= val_end_date)].copy()
    logger.info(f"Val: {val_start_date.date()} -> {val_end_date.date()}")

    # 近期权重
    date_weights = None
    if RECENCY_WEIGHTING:
        td = sorted(train_df[DATE_COL].unique())
        t_max = len(td) - 1
        date_weights = {
            str(d): float(np.exp(-RECENCY_WEIGHT_ALPHA * (t_max - i) / max(t_max, 1)))
            for i, d in enumerate(td)
        }

    # 标准化
    scaler = FeatureScaler()
    train_df = scaler.fit_transform(train_df, feature_cols)
    val_df = scaler.transform(val_df, feature_cols)

    val_dates = sorted(val_df[DATE_COL].unique())
    val_pred_dates = [d for d in val_dates if d.dayofweek == 4] or val_dates[-1:]

    train_ds = StockSequenceDataset(
        train_df, sorted(train_df[DATE_COL].unique()), feature_cols, normalize=False)
    val_ds = StockSequenceDataset(val_df, val_pred_dates, feature_cols, normalize=False)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=lambda x: x[0])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda x: x[0])

    logger.info(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    # 模型
    valid_keys = ['d_model', 'gru_hidden', 'gru_layers', 'conv_kernels', 'nhead',
                  'num_cross_layers', 'dim_feedforward', 'dropout', 'activation', 'max_seq_len']
    ac = {k: v for k, v in ALPHANET_CONFIG.items() if k in valid_keys}
    model = AlphaNet(input_dim=len(feature_cols), **ac).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model params: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=cfg["alphanet_lr"], weight_decay=cfg["alphanet_weight_decay"])

    # LR scheduler
    base_lr = cfg["alphanet_lr"]
    warmup = cfg["alphanet_warmup_epochs"]
    total = cfg["alphanet_epochs"]
    eta_min = base_lr * 0.01

    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, total - warmup)
        return (eta_min + 0.5 * (base_lr - eta_min) * (1 + np.cos(np.pi * progress))) / base_lr

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = WeightedRankingLoss(
        temperature=LOSS_CONFIG["temperature"], margin=LOSS_CONFIG["margin"],
        top_k=LOSS_CONFIG["top_k"], alpha=LOSS_CONFIG["alpha"],
        beta=LOSS_CONFIG["beta"], gamma=LOSS_CONFIG["gamma"],
    )

    grad_accum = cfg["alphanet_grad_accum_steps"]
    best_ndcg = -float("inf")
    best_state = None
    patience_ctr = 0
    ckpt_path = MODEL_DIR / f"alphanet_fold{fold+1}.pt"

    for epoch in range(cfg["alphanet_epochs"]):
        model.train()
        epoch_losses = []
        optimizer.zero_grad()
        accum_step = 0
        sample_count = 0
        max_samples = cfg.get("alphanet_max_samples_per_epoch", 0)

        for batch in train_loader:
            if not batch.get("valid", False):
                continue
            feats = batch["features"].to(device).unsqueeze(0)
            targets = batch["targets"].to(device).unsqueeze(0)
            masks = batch["masks"].to(device).unsqueeze(0)

            scores, _ = model(feats, masks)
            loss_dict = criterion(scores, targets, masks)
            loss = loss_dict["total_loss"] / grad_accum

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            if date_weights:
                dw = date_weights.get(batch.get("pred_date", ""), 1.0)
                loss = loss * dw

            loss.backward()
            accum_step += 1

            if accum_step == grad_accum:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["alphanet_grad_clip"])
                if not (torch.isnan(gn) or torch.isinf(gn)):
                    optimizer.step()
                    if device.type == "cuda":
                        torch.cuda.synchronize()  # 强制同步，防死锁
                optimizer.zero_grad()
                accum_step = 0

            epoch_losses.append(loss.item() * grad_accum)
            sample_count += 1
            if max_samples > 0 and sample_count >= max_samples:
                break

        if accum_step > 0:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["alphanet_grad_clip"])
            if not (torch.isnan(gn) or torch.isinf(gn)):
                optimizer.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
            optimizer.zero_grad()

        scheduler.step()
        avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0

        # 验证
        model.eval()
        total_losses, ndcg_list = [], []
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
                metrics = compute_ranking_metrics(scores.cpu(), targets.cpu(), masks.cpu(), top_k=5)
                ndcg_list.append(metrics["ndcg@k"])

        if device.type == "cuda":
            torch.cuda.synchronize()

        val_loss = np.mean(total_losses) if total_losses else float("inf")
        val_ndcg = np.mean(ndcg_list) if ndcg_list else 0.0
        lr = optimizer.param_groups[0]["lr"]
        logger.info(
            f"Ep {epoch+1:3d}/{cfg['alphanet_epochs']} | "
            f"Loss: {avg_loss:.4f} | Val: {val_loss:.4f} | "
            f"NDCG@5: {val_ndcg:.4f} | LR: {lr:.2e}"
        )

        if val_ndcg > best_ndcg:
            best_ndcg = val_ndcg
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_ndcg": best_ndcg,
                "feature_cols": feature_cols,
                "config": ALPHANET_CONFIG,
            }, ckpt_path)
            logger.info(f"  [BEST] NDCG@5={best_ndcg:.4f}")
        else:
            patience_ctr += 1

        if patience_ctr >= cfg["alphanet_patience"]:
            logger.info(f"Early stop at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # 清理
    if device.type == "cuda":
        del model
        torch.cuda.empty_cache()

    logger.info(f"DONE: best NDCG@5={best_ndcg:.4f}")
    # 写入标记文件
    (MODEL_DIR / f"fold{fold+1}_done.txt").write_text(f"ndcg={best_ndcg:.6f}")


if __name__ == "__main__":
    main()
