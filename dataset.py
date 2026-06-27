"""
=============================================================================
PyTorch Dataset 模块
=============================================================================
将股票时间序列数据组织为模型可用的序列样本。

样本结构：
- features: [N_stocks, LOOKBACK_WINDOW, N_features]
- targets:  [N_stocks]  未来一周收益率
- masks:    [N_stocks]  有效股票 mask
- stock_codes: 股票代码列表
- pred_date:   预测日期
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, List
import logging

import torch
from torch.utils.data import Dataset

from config import LOOKBACK_WINDOW, FORWARD_DAYS, DATE_COL, CODE_COL

logger = logging.getLogger(__name__)


class StockSequenceDataset(Dataset):
    """
    股票序列数据集。

    每个样本对应一个预测日期，包含：
    - features: [N, L, F]  — N只股票 × L天序列 × F维特征
    - targets:  [N]        — 未来收益率
    - stock_codes: list     — 股票代码
    - pred_date: str        — 预测日期

    Batch size = 1（因为不同日期的股票数可能不同）。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        prediction_dates: List[pd.Timestamp],
        feature_cols: List[str],
        target_col: str = "forward_return",
        lookback: int = LOOKBACK_WINDOW,
        forward: int = FORWARD_DAYS,
        normalize: bool = True,
        require_future: bool = True,
    ):
        self.df = df.sort_values([CODE_COL, DATE_COL]).reset_index(drop=True)
        self.prediction_dates = sorted(prediction_dates)
        self.feature_cols = [c for c in feature_cols if c in df.columns]
        self.target_col = target_col
        self.lookback = lookback
        self.forward = forward
        self.normalize = normalize
        self.require_future = require_future

        self._samples = self._build_sample_index()
        logger.info(f"Dataset: {len(self._samples)} 个样本, {len(self.feature_cols)} 维特征")

    def _build_sample_index(self) -> List[Dict]:
        samples = []
        all_dates = sorted(self.df[DATE_COL].unique())
        date_to_idx = {d: i for i, d in enumerate(all_dates)}

        for pred_date in self.prediction_dates:
            if pred_date not in date_to_idx:
                continue

            pred_idx = date_to_idx[pred_date]
            if pred_idx < self.lookback:
                continue

            # 需要前瞻目标数据（仅训练时）
            future_idx = pred_idx + self.forward
            if self.require_future and future_idx >= len(all_dates):
                continue

            date_mask = self.df[DATE_COL] == pred_date
            available = self.df.loc[date_mask, CODE_COL].unique()
            if len(available) == 0:
                continue

            future_date = all_dates[future_idx] if future_idx < len(all_dates) else None
            samples.append({
                "pred_date": pred_date,
                "pred_idx": pred_idx,
                "stocks": list(available),
                "future_date": future_date,
            })

        return samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self._samples[idx]
        pred_date = sample["pred_date"]
        stocks = sample["stocks"]
        pred_idx = sample["pred_idx"]

        all_dates = sorted(self.df[DATE_COL].unique())
        lookback_dates = all_dates[pred_idx - self.lookback + 1 : pred_idx + 1]

        features_list, targets_list, valid_stocks = [], [], []

        for stock in stocks:
            sm = self.df[CODE_COL] == stock
            sd = self.df[sm].set_index(DATE_COL)
            window = sd.reindex(lookback_dates)
            fdata = window[self.feature_cols].values

            # 至少一半窗口有数据
            valid_rows = ~np.isnan(fdata).all(axis=1)
            if valid_rows.sum() < self.lookback // 2:
                continue

            # 标签
            tgt_row = sd.loc[sd.index == pred_date]
            if len(tgt_row) == 0:
                continue
            tgt_val = tgt_row[self.target_col].values[0]

            if np.isnan(tgt_val):
                if self.require_future:
                    continue
                tgt_val = 0.0

            features_list.append(fdata)
            targets_list.append(tgt_val)
            valid_stocks.append(stock)

        if len(valid_stocks) == 0:
            return {
                "features": torch.zeros(1, self.lookback, len(self.feature_cols)),
                "targets": torch.zeros(1),
                "masks": torch.zeros(1, dtype=torch.bool),
                "stock_codes": [],
                "pred_date": str(pred_date),
                "valid": False,
            }

        features = np.array(features_list, dtype=np.float32)
        targets = np.array(targets_list, dtype=np.float32)
        features = np.nan_to_num(features, nan=0.0)

        if self.normalize and features.shape[0] > 0:
            features = self._zscore_normalize(features)

        return {
            "features": torch.from_numpy(features),
            "targets": torch.from_numpy(targets),
            "masks": torch.ones(len(valid_stocks), dtype=torch.bool),
            "stock_codes": valid_stocks,
            "pred_date": str(pred_date),
            "valid": True,
        }

    def _zscore_normalize(self, features: np.ndarray) -> np.ndarray:
        """沿时间维度 Z-score 标准化（仅对有效值）。"""
        N, L, F = features.shape
        nonzero = features != 0
        counts = nonzero.sum(axis=1, keepdims=True)  # [N, 1, F]

        masked = np.where(nonzero, features, 0.0)
        sums = masked.sum(axis=1, keepdims=True)
        means = np.where(counts > 1, sums / counts, 0.0)

        centered = np.where(nonzero, features - means, 0.0)
        sums_sq = np.sum(centered * centered, axis=1, keepdims=True)
        vars_ = np.where(counts > 1, sums_sq / counts, 0.0)
        stds = np.sqrt(np.maximum(vars_, 0.0))

        valid = (stds > 1e-8) & (counts > 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(valid, (features - means) / np.maximum(stds, 1e-8), features)
        return result


class FeatureScaler:
    """全局特征标准化器：训练集上 fit，验证集上 transform。"""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, df: pd.DataFrame, feature_cols: List[str]):
        actual_cols = [c for c in feature_cols if c in df.columns]
        self.mean = df[actual_cols].mean()
        self.std = df[actual_cols].std().replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        df = df.copy()
        actual_cols = [c for c in feature_cols if c in df.columns]
        df[actual_cols] = df[actual_cols].astype(float)
        df.loc[:, actual_cols] = (df[actual_cols] - self.mean) / self.std
        return df

    def fit_transform(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        self.fit(df, feature_cols)
        return self.transform(df, feature_cols)
