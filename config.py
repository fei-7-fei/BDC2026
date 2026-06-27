"""
=============================================================================
2026 C4 大数据挑战赛 —— 沪深300股票组合预测
配置文件 —— 所有可调参数集中管理
=============================================================================
"""

import os
from pathlib import Path

# ============================================================================
# 路径配置
# ============================================================================
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_DIR = ROOT_DIR / "models_ckpt"
LOG_DIR = ROOT_DIR / "logs"

for d in [DATA_DIR, OUTPUT_DIR, MODEL_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

STOCK_DATA_PATH = DATA_DIR / "all_stocks.csv"
RAW_DIR = DATA_DIR / "raw"

# ============================================================================
# 数据参数
# ============================================================================
FORWARD_DAYS = 5                # 预测未来5个交易日收益率
LOOKBACK_WINDOW = 60            # 历史窗口（交易日）
MIN_HISTORY_DAYS = 120          # 最少历史数据天数

DATE_COL = "date"
CODE_COL = "code"

PRICE_COLS = {
    "open": "open", "high": "high", "low": "low",
    "close": "close", "volume": "vol", "amount": "amount",
}

# ============================================================================
# Tushare 配置
# ============================================================================
TUSHARE_CONFIG = {
    "token_env": "TUSHARE_TOKEN",
    "start_date": "20150101",
    "end_date": "20260628",
    "batch_size": 5,
    "sleep_per_batch": 0.3,
}

# ============================================================================
# 特征工程参数
# ============================================================================
FEATURE_PARAMS = {
    # 收益率窗口
    "return_windows": [1, 3, 5, 10, 20],
    # 移动平均窗口
    "ma_windows": [5, 10, 20, 30, 60],
    # 波动率窗口
    "volatility_windows": [5, 10, 20, 30],
    # RSI 窗口
    "rsi_windows": [6, 12, 24],
    # 成交量比窗口
    "volume_ratio_windows": [5, 10, 20],
    # MACD
    "macd_params": {"fast": 12, "slow": 26, "signal": 9},
    # KDJ
    "kdj_params": {"k_period": 9, "d_period": 3, "j_period": 3},
    # 布林带
    "boll_params": {"window": 20, "num_std": 2},
    # ATR
    "atr_window": 14,
    # CCI
    "cci_window": 14,
}

# ============================================================================
# AlphaNet 模型参数
# ============================================================================
ALPHANET_CONFIG = {
    "d_model": 96,                # 隐层维度 (降低以适配RTX 5070稳定性)
    "gru_hidden": 96,             # GRU 隐层维度
    "gru_layers": 2,              # GRU 层数
    "conv_kernels": [3, 5, 10, 20],  # 多尺度卷积核 (通道数自动=d_model/len)
    "nhead": 2,                   # 注意力头数 (96/2=48, 更稳定)
    "num_cross_layers": 1,        # 跨股票注意力层数 (降低复杂度)
    "dim_feedforward": 192,       # FFN 维度
    "dropout": 0.2,               # Dropout
    "activation": "gelu",
    "max_seq_len": 60,
}

# ============================================================================
# 损失函数权重
# ============================================================================
LOSS_CONFIG = {
    "temperature": 0.5,
    "margin": 0.005,
    "top_k": 5,
    "alpha": 0.30,   # ListMLE 权重
    "beta": 0.35,    # Pairwise 权重
    "gamma": 0.35,   # Top-K Focus 权重
}

# ============================================================================
# LightGBM 参数
# ============================================================================
LGBM_CONFIG = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "lambdarank_truncation_level": 30,
    "label_gain": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],  # 10级整数标签
    "boosting_type": "gbdt",
    "num_leaves": 63,
    "learning_rate": 0.02,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 5,
    "min_data_in_leaf": 30,
    "min_sum_hessian_in_leaf": 1e-3,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "extra_trees": True,
    "subsample": 0.8,
    "verbosity": -1,
    "num_threads": -1,
    "seed": 42,
}

# ============================================================================
# 训练参数
# ============================================================================
USE_ROLLING_WINDOW = True
ROLLING_WINDOW_DAYS = 504         # ~2年交易日
RECENCY_WEIGHTING = True
RECENCY_WEIGHT_ALPHA = 0.3

TRAIN_CONFIG = {
    "random_seed": 42,
    "n_folds": 5,
    "purge_gap": 5,
    "model_type": "ensemble",     # "alphanet" / "lgbm" / "ensemble"

    # CUDA 稳定性设置 (RTX 5070 Blackwell)
    "cudnn_benchmark": False,     # 关闭自动调优，新架构更稳定
    "cudnn_deterministic": False, # 不需要确定性，但要稳定

    # AlphaNet 训练
    "alphanet_epochs": 60,
    "alphanet_batch_size": 256,
    "alphanet_lr": 1e-3,
    "alphanet_weight_decay": 1e-3,
    "alphanet_patience": 15,
    "alphanet_scheduler": "cosine_warmup",
    "alphanet_warmup_epochs": 5,
    "alphanet_grad_clip": 1.0,
    "alphanet_grad_accum_steps": 4,
    "alphanet_max_samples_per_epoch": 64,  # 限制每epoch样本数防CUDA死锁
    "use_amp": False,

    # LightGBM 训练
    "lgbm_early_stopping_rounds": 100,
    "lgbm_num_boost_round": 5000,
    "lgbm_n_label_bins": 10,       # 标签离散化桶数

    # 设备
    "device": "cuda",
    "num_workers": 0,
}

# ============================================================================
# 预测与组合构建参数
# ============================================================================
PREDICT_CONFIG = {
    "max_stocks": 5,
    "max_total_weight": 1.0,      # 总权重上限 = 100%
    "weight_strategy": "score_weighted",
    "min_pred_return": -0.5,      # 滤除极端低预测
}

# 预测日期范围
PREDICT_START_DATE = "2026-04-01"
PREDICT_END_DATE = "2026-07-31"

# ============================================================================
# 日志配置
# ============================================================================
LOG_CONFIG = {
    "level": "INFO",
    "log_to_file": True,
    "log_to_stdout": True,
}
