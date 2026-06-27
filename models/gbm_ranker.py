"""
=============================================================================
LightGBM 股票排序模型 — LambdaRank 直接优化排序
=============================================================================
- 使用 lambdarank 目标函数，直接优化 NDCG
- 自动将连续收益率离散化为整数标签
- Purged Walk-Forward 时间序列交叉验证
- 滚动窗口 + 额外树随机性减少过拟合
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging
import joblib

from config import (
    LGBM_CONFIG, TRAIN_CONFIG,
    USE_ROLLING_WINDOW, ROLLING_WINDOW_DAYS,
    DATE_COL,
)

logger = logging.getLogger(__name__)


def _discretize_labels(y: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """
    将连续收益率离散化为整数标签 (0 ~ n_bins-1)，按分位数分桶。
    高分位 → 高标签值 → 高 gain → LambdaRank 优化高位股票。
    """
    y = np.asarray(y, dtype=float)
    finite_mask = np.isfinite(y)
    if not finite_mask.all():
        y = np.where(finite_mask, y, np.nan)

    # 分位数边界
    valid_y = y[finite_mask]
    if len(valid_y) < n_bins * 2:
        return np.zeros(len(y), dtype=int)

    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]  # 不含 0 和 1
    boundaries = np.nanquantile(valid_y, quantiles)

    labels = np.zeros(len(y), dtype=int)
    for i, b in enumerate(boundaries):
        labels[y > b] = i + 1

    labels[~finite_mask] = 0
    return labels.astype(np.int32)


class LightGBMStockRanker:
    """
    LightGBM LambdaRank 股票排序模型。

    使用 LambdaRank 目标函数，直接优化排序指标 NDCG，
    与赛题目标（选出收益率最高的股票）天然对齐。
    """

    def __init__(
        self,
        params: Optional[Dict] = None,
        feature_cols: Optional[List[str]] = None,
        random_seed: int = 42,
    ):
        self.params = params or LGBM_CONFIG.copy()
        self.params["seed"] = random_seed
        self.feature_cols = feature_cols or []
        self.models: List = []
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "forward_return",
        date_col: str = DATE_COL,
        n_folds: int = None,
        purge_gap: int = None,
        verbose: bool = True,
    ) -> "LightGBMStockRanker":
        """
        Purged Walk-Forward 时间序列交叉验证训练。

        Args:
            df: 包含特征和标签的 DataFrame
            feature_cols: 特征列名列表
            target_col: 目标列名（未来收益率）
            date_col: 日期列名
            n_folds: 折数
            purge_gap: 训练/验证间隔（交易日）
            verbose: 是否打印详细信息
        """
        import lightgbm as lgb

        self.feature_cols = [c for c in feature_cols if c in df.columns]
        n_folds = TRAIN_CONFIG["n_folds"] if n_folds is None else n_folds
        purge_gap = purge_gap if purge_gap is not None else TRAIN_CONFIG["purge_gap"]

        all_dates = sorted(df[date_col].unique())
        n_dates = len(all_dates)

        if n_dates < n_folds * 30:
            n_folds = max(2, n_dates // 30)
            logger.warning(f"数据偏少，减少折数至 {n_folds}")

        fold_boundaries = np.linspace(0, n_dates - 1, n_folds + 1, dtype=int)

        self.models = []
        all_importances = []

        for fold in range(n_folds):
            train_end_idx = fold_boundaries[fold + 1] - purge_gap
            val_start_idx = fold_boundaries[fold + 1]
            val_end_idx = min(fold_boundaries[min(fold + 2, n_folds)], n_dates - 1)

            if train_end_idx < 20:
                logger.warning(f"Fold {fold+1}: 训练数据不足，跳过")
                continue

            train_end_date = all_dates[train_end_idx]
            val_start_date = all_dates[val_start_idx]
            val_end_date = all_dates[val_end_idx]

            # 滚动窗口 vs 累积窗口
            if USE_ROLLING_WINDOW and train_end_idx > ROLLING_WINDOW_DAYS:
                train_start = all_dates[train_end_idx - ROLLING_WINDOW_DAYS]
                train_mask = (df[date_col] >= train_start) & (df[date_col] <= train_end_date)
                win_label = f"滚动: {train_start.strftime('%Y%m%d')}"
            else:
                train_mask = df[date_col] <= train_end_date
                win_label = "累积"
            val_mask = (df[date_col] >= val_start_date) & (df[date_col] <= val_end_date)

            X_train = df.loc[train_mask, self.feature_cols].fillna(0)
            y_train_raw = df.loc[train_mask, target_col].fillna(0).values
            X_val = df.loc[val_mask, self.feature_cols].fillna(0)
            y_val_raw = df.loc[val_mask, target_col].fillna(0).values

            # 离散化标签（LambdaRank 需要整数）
            n_bins = TRAIN_CONFIG.get("lgbm_n_label_bins", 10)
            y_train = _discretize_labels(y_train_raw, n_bins)
            y_val = _discretize_labels(y_val_raw, n_bins)

            if len(X_train) < 100 or len(X_val) < 10:
                logger.warning(f"Fold {fold+1}: 样本太少，跳过")
                continue

            # LambdaRank 需要 group 信息（按日期的 query group）
            train_groups = df.loc[train_mask].groupby(date_col).size().values
            val_groups = df.loc[val_mask].groupby(date_col).size().values

            train_data = lgb.Dataset(X_train, label=y_train, group=train_groups)
            val_data = lgb.Dataset(X_val, label=y_val, group=val_groups, reference=train_data)

            fold_params = self.params.copy()
            if TRAIN_CONFIG.get("lgbm_extra_trees", False):
                fold_params["extra_trees"] = True
            fold_params["subsample"] = TRAIN_CONFIG.get("lgbm_subsample", 0.8)

            callbacks = [
                lgb.early_stopping(TRAIN_CONFIG["lgbm_early_stopping_rounds"]),
            ]
            if verbose:
                callbacks.append(lgb.log_evaluation(period=100))

            model = lgb.train(
                params=fold_params,
                train_set=train_data,
                valid_sets=[train_data, val_data],
                valid_names=["train", "valid"],
                num_boost_round=TRAIN_CONFIG["lgbm_num_boost_round"],
                callbacks=callbacks,
            )

            self.models.append(model)
            all_importances.append(model.feature_importance(importance_type="gain"))

            # 验证集评估 (IC用连续值，NDCG用离散标签)
            val_pred = model.predict(X_val)
            val_ic = np.corrcoef(val_pred, y_val_raw)[0, 1] if len(y_val_raw) > 1 else 0

            # NDCG@5 (使用离散化标签)
            vdf = df.loc[val_mask, [date_col]].copy()
            vdf["pred"] = val_pred
            vdf["label"] = y_val  # 离散整数标签
            ndcg_vals = []
            for _, grp in vdf.groupby(date_col):
                if len(grp) >= 5:
                    pi = np.argsort(grp["pred"].values)[-5:]
                    dcg = np.sum(grp["label"].values[pi] / np.log2(np.arange(2, 7)))
                    ti = np.argsort(grp["label"].values)[-5:]
                    idcg = np.sum(grp["label"].values[ti] / np.log2(np.arange(2, 7)))
                    ndcg_vals.append(dcg / idcg if idcg > 0 else 0.0)

            val_ndcg = np.mean(ndcg_vals) if ndcg_vals else 0.0
            logger.info(
                f"Fold {fold+1}/{n_folds}: {win_label}, "
                f"Val: {val_start_date.strftime('%Y%m%d')}~{val_end_date.strftime('%Y%m%d')}, "
                f"IC={val_ic:.4f}, NDCG@5={val_ndcg:.4f}"
            )

        if all_importances:
            self.feature_importances_ = np.mean(all_importances, axis=0)

        logger.info(f"LightGBM 训练完成: {len(self.models)} folds")
        return self

    def predict(self, df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> np.ndarray:
        """多模型平均预测。"""
        if feature_cols is None:
            feature_cols = self.feature_cols
        X = df[[c for c in feature_cols if c in df.columns]].fillna(0).values

        if not self.models:
            raise RuntimeError("模型未训练")

        preds = np.zeros(len(X))
        for m in self.models:
            preds += m.predict(X)
        return preds / len(self.models)

    def get_feature_importance(self, top_n: int = 30) -> pd.DataFrame:
        """特征重要性排序。"""
        if self.feature_importances_ is None:
            return pd.DataFrame()
        return pd.DataFrame({
            "feature": self.feature_cols,
            "importance": self.feature_importances_,
        }).sort_values("importance", ascending=False).head(top_n)

    def save(self, path: str):
        joblib.dump({
            "models": self.models,
            "feature_cols": self.feature_cols,
            "feature_importances": self.feature_importances_,
        }, path)
        logger.info(f"LightGBM 模型已保存至 {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self.models = data["models"]
        self.feature_cols = data["feature_cols"]
        self.feature_importances_ = data.get("feature_importances")
        logger.info(f"LightGBM 模型已从 {path} 加载")
        return self
