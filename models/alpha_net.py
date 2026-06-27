"""
=============================================================================
AlphaNet — 多尺度时序卷积 + GRU + 特征门控注意力 + 跨股票注意力
=============================================================================
架构流程：
1. Multi-Scale Conv1D: 并行不同kernel size的卷积捕获多尺度时序模式
2. Bidirectional GRU: 序列编码
3. Feature-Gate Attention: 学习特征重要性权重
4. Cross-Stock Attention: 股票间交互
5. Prediction Head: MLP → 排序分数

损失函数: WeightedRankingLoss (ListMLE + Pairwise + Top-K Focus)
=============================================================================
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


# ============================================================================
# Multi-Scale Conv1D Feature Extractor
# ============================================================================

class MultiScaleConv(nn.Module):
    """
    多尺度时序卷积：多个kernel size并行，捕获不同时间尺度的模式。

    输入: [B*N, L, F]
    输出: [B*N, L, d_model]
    """

    def __init__(self, input_dim: int, d_model: int, kernels: list, dropout: float = 0.1):
        super().__init__()
        self.kernels = kernels
        channels_per_kernel = d_model // len(kernels)
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(input_dim, channels_per_kernel, kernel_size=k,
                          padding=k // 2, bias=False),
                nn.BatchNorm1d(channels_per_kernel),
                nn.GELU(),
            )
            for k in kernels
        ])
        # 如果除不尽，加一个自适应调整
        self.out_channels = channels_per_kernel * len(kernels)
        if self.out_channels != d_model:
            self.adjust = nn.Linear(self.out_channels, d_model, bias=False)
        else:
            self.adjust = nn.Identity()

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            [batch, seq_len, d_model]
        """
        # Conv1d 需要 [B, C, L]
        x_t = x.transpose(1, 2)  # [B, F, L]
        seq_len = x_t.shape[2]  # 记录原始序列长度
        outputs = []
        for conv in self.convs:
            o = conv(x_t)  # [B, ch, L_out] — 偶数kernel可能产生L+1
            # 裁剪至原始序列长度
            if o.shape[2] > seq_len:
                o = o[:, :, :seq_len]
            elif o.shape[2] < seq_len:
                o = F.pad(o, (0, seq_len - o.shape[2]))
            outputs.append(o)

        # 拼接多尺度输出
        out = torch.cat(outputs, dim=1)  # [B, sum(ch), seq_len]
        out = out.transpose(1, 2)  # [B, seq_len, sum(ch)]
        out = self.adjust(out)  # [B, seq_len, d_model]
        return self.dropout(out)


# ============================================================================
# Feature-Gate Attention
# ============================================================================

class FeatureGateAttention(nn.Module):
    """
    特征门控注意力：学习每个特征维度的重要性权重。

    不是对所有特征取平均，而是用注意力机制做加权融合。
    输入: [B, N, d_model]
    输出: [B, N, d_model]
    """

    def __init__(self, d_model: int, reduction: int = 4):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model // reduction),
            nn.GELU(),
            nn.Linear(d_model // reduction, d_model),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, d_model]
        Returns:
            [B, N, d_model] 加权后的表征
        """
        gate = self.gate(x)  # [B, N, d_model]
        return x * gate


# ============================================================================
# Cross-Stock Attention
# ============================================================================

class CrossStockEncoder(nn.Module):
    """
    跨股票注意力编码器。

    让每只股票关注其他股票，捕获股票间的相关性（行业轮动、资金轮动等）。
    输入: [B, N, d_model]
    输出: [B, N, d_model]
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,   # Pre-LN 更稳定
        )
        # RTX 5070 兼容: 显式禁用 nested tensor
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [B, N, d_model]
            mask: [B, N] bool (True = valid stock)
        """
        if mask is not None:
            key_mask = ~mask  # Transformer: True = 要忽略
        else:
            key_mask = None
        return self.transformer(x, src_key_padding_mask=key_mask)


# ============================================================================
# Prediction Head
# ============================================================================

class PredictionHead(nn.Module):
    """MLP 预测头：股票表征 → 排序分数。"""

    def __init__(self, d_model: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, d_model]
        Returns:
            [B, N] 预测分数
        """
        return self.net(x).squeeze(-1)


# ============================================================================
# AlphaNet 主模型
# ============================================================================

class AlphaNet(nn.Module):
    """
    AlphaNet: 多尺度时序卷积 + GRU + 特征门控 + 跨股票注意力。

    数据流:
    1. Input:    [B, N, L, F]
    2. Flatten:  [B*N, L, F]
    3. MultiScaleConv: [B*N, L, d_model]
    4. BiGRU:    [B*N, d_model]
    5. Reshape:  [B, N, d_model]
    6. FeatureGate: [B, N, d_model]
    7. CrossStock:  [B, N, d_model]
    8. Head:     [B, N] → 排序分数
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        conv_kernels: list = None,
        nhead: int = 4,
        num_cross_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        activation: str = "gelu",
        max_seq_len: int = 60,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        conv_kernels = conv_kernels or [3, 5, 10, 20]

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 多尺度卷积
        self.multi_conv = MultiScaleConv(input_dim, d_model, conv_kernels, dropout)

        # BiGRU 序列编码
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        gru_out_dim = gru_hidden * 2  # 双向拼接
        self.gru_dropout = nn.Dropout(dropout)

        # 将 GRU 输出投影到 d_model
        self.gru_proj = nn.Sequential(
            nn.Linear(gru_out_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 时序聚合：可学习的 query token → 对 GRU 所有时间步做注意力
        self.seq_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.seq_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead,
            dropout=dropout, batch_first=True,
        )

        # 特征门控注意力
        self.feature_gate = FeatureGateAttention(d_model)

        # 跨股票注意力
        self.cross_stock = CrossStockEncoder(
            d_model=d_model, nhead=nhead,
            num_layers=num_cross_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout, activation=activation,
        )

        # 预测头
        self.head = PredictionHead(d_model, dropout)

        # 残差投影（跨股票后）
        self.cross_res = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        features: torch.Tensor,
        stock_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            features: [B, N, L, F]
            stock_mask: [B, N] bool

        Returns:
            scores: [B, N]
            aux: dict with intermediate representations
        """
        B, N, L, nF = features.shape

        # 1. 展平: [B, N, L, nF] → [B*N, L, nF]
        x = features.reshape(B * N, L, nF)

        # 2. 输入投影
        x = self.input_proj(x)  # [B*N, L, F]

        # 3. 多尺度卷积
        x = self.multi_conv(x)  # [B*N, L, d_model]

        # 4. BiGRU 编码
        x, _ = self.gru(x)  # [B*N, L, gru_out_dim]
        x = self.gru_dropout(x)
        x = self.gru_proj(x)  # [B*N, L, d_model]

        # 5. 时序聚合: query token 对所有时间步注意力
        query = self.seq_query.expand(B * N, -1, -1)  # [B*N, 1, d_model]
        aggregated, _ = self.seq_attn(query, x, x)
        aggregated = aggregated.squeeze(1)  # [B*N, d_model]

        # 6. 重塑: [B*N, d_model] → [B, N, d_model]
        x = aggregated.reshape(B, N, self.d_model)

        # 7. 特征门控注意力
        x = self.feature_gate(x)  # [B, N, d_model]

        # 残差保存
        residual = self.cross_res(x)

        # 8. 跨股票注意力
        x = self.cross_stock(x, stock_mask)  # [B, N, d_model]

        # 残差连接
        x = x + residual
        x = F.layer_norm(x, [self.d_model])

        # 9. 预测头
        scores = self.head(x)  # [B, N]

        # 遮掩无效股票
        if stock_mask is not None:
            scores = scores.masked_fill(~stock_mask, float("-inf"))

        aux = {"cross_emb": x}
        return scores, aux


# ============================================================================
# WeightedRankingLoss
# ============================================================================

class WeightedRankingLoss(nn.Module):
    """
    加权排序损失 = α·ListMLE + β·PairwiseMargin + γ·TopKFocus

    - ListMLE: 最大化真实Top-K收益股票排在预测前列的似然
    - PairwiseMargin: 高收益得分 > 低收益得分 + margin
    - TopKFocus: 重点关注收益最高的K只股票的排序质量
    """

    def __init__(
        self,
        temperature: float = 0.5,
        margin: float = 0.005,
        top_k: int = 5,
        alpha: float = 0.30,
        beta: float = 0.35,
        gamma: float = 0.35,
    ):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.top_k = top_k
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(
        self,
        scores: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
            targets = targets.masked_fill(~mask, float("-inf"))
            valid_counts = mask.sum(dim=1).clamp(min=1)
        else:
            valid_counts = torch.tensor(scores.size(1), device=scores.device)

        # ---- ListMLE ----
        scores_sm = F.softmax(scores / self.temperature, dim=1)
        targets_sm = F.softmax(targets / self.temperature, dim=1)
        kl = F.kl_div(scores_sm.log(), targets_sm, reduction="none").sum(dim=1) / valid_counts
        kl_loss = kl.mean()

        # 补充: Pearson相关性
        pearson = self._pearson_loss(scores, targets, mask)

        # ---- Pairwise Margin ----
        pw = self._pairwise_loss(scores, targets, mask)

        # ---- Top-K Focus ----
        tk = self._topk_loss(scores, targets, mask)

        total = self.alpha * (kl_loss + pearson) + self.beta * pw + self.gamma * tk

        return {
            "kl_loss": kl_loss,
            "pearson_loss": pearson,
            "pairwise_loss": pw,
            "topk_loss": tk,
            "total_loss": total,
        }

    def _pearson_loss(self, scores, targets, mask):
        B = scores.size(0)
        losses = []
        for b in range(B):
            s, t = scores[b], targets[b]
            if mask is not None:
                valid = mask[b]
                s, t = s[valid], t[valid]
            if len(s) < 2:
                continue
            sc = s - s.mean()
            tc = t - t.mean()
            cov = (sc * tc).sum()
            denom = (sc.norm() * tc.norm()).clamp(min=1e-8)
            losses.append(1.0 - cov / denom)
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=scores.device)

    def _pairwise_loss(self, scores, targets, mask):
        B, N = scores.shape
        if N < 2:
            return torch.tensor(0.0, device=scores.device)

        si = scores.unsqueeze(2)  # [B, N, 1]
        sj = scores.unsqueeze(1)  # [B, 1, N]
        diff = si - sj             # [B, N, N]

        ti = targets.unsqueeze(2)
        tj = targets.unsqueeze(1)
        td = ti - tj

        pos_pairs = (td > self.margin).float()
        loss = F.relu(-diff) * pos_pairs

        if mask is not None:
            pm = mask.unsqueeze(2).float() * mask.unsqueeze(1).float()
            loss = loss * pm

        total = pos_pairs.sum()
        return loss.sum() / total.clamp(min=1) if total > 0 else torch.tensor(0.0, device=scores.device)

    def _topk_loss(self, scores, targets, mask):
        B, N = scores.shape
        K = min(self.top_k, N)
        losses = []
        for b in range(B):
            s, t = scores[b], targets[b]
            if mask is not None:
                valid = mask[b]
                s, t = s[valid], t[valid]
            if len(s) < K:
                continue
            _, topk = torch.topk(t, K)
            w = torch.softmax(t[topk] / self.temperature, dim=0)
            weighted = (w * F.mse_loss(s[topk], t[topk], reduction="none")).sum()
            losses.append(weighted)
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=scores.device)


# ============================================================================
# 评估指标
# ============================================================================

def compute_ranking_metrics(
    scores: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    top_k: int = 5,
) -> Dict[str, float]:
    """计算排序评估指标（NDCG@K, HitRate@K, AvgReturn@K）。"""
    metrics = {}
    B = scores.size(0)

    ndcg_vals, hit_vals, ret_vals = [], [], []

    for b in range(B):
        s, t = scores[b], targets[b]
        if mask is not None:
            valid = mask[b]
            s, t = s[valid], t[valid]
        if len(s) < top_k:
            continue

        _, pred_topk = torch.topk(s, min(top_k, len(s)))
        _, true_topk = torch.topk(t, min(top_k, len(s)))

        # Hit Rate
        hit = len(set(pred_topk.tolist()) & set(true_topk[:top_k].tolist()))
        hit_vals.append(hit / top_k)

        # Avg Return
        ret_vals.append(t[pred_topk].mean().item())

        # NDCG@K
        dcg = 0.0
        for i, idx in enumerate(pred_topk[:top_k]):
            g = float(t[idx]) if t[idx] > 0 else 0.0
            dcg += g / math.log2(i + 2)

        sorted_t, _ = torch.sort(t, descending=True)
        idcg = 0.0
        for i in range(top_k):
            g = float(sorted_t[i]) if sorted_t[i] > 0 else 0.0
            idcg += g / math.log2(i + 2)

        ndcg_vals.append(dcg / (idcg + 1e-8))

    if ndcg_vals:
        metrics["ndcg@k"] = np.mean(ndcg_vals)
        metrics["hit_rate@k"] = np.mean(hit_vals)
        metrics["avg_return_topk"] = np.mean(ret_vals)
    else:
        metrics["ndcg@k"] = 0.0
        metrics["hit_rate@k"] = 0.0
        metrics["avg_return_topk"] = 0.0

    return metrics
