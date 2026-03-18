from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    # 中文解释：统一把 tensor 转成 CPU numpy，方便用 sklearn 计算 AUC
    return x.detach().cpu().numpy()


def roc_auc_multitask(
    y_true: torch.Tensor,
    y_pred_logits: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute multitask ROC-AUC with NaN masking.

    中文解释：
    - y_true: [N, T] 或 [N]
    - y_pred_logits: [N, T]（logits，未 sigmoid）
    - mask 掉 y_true 中的 NaN
    - 对每个 task 单独算 AUC，再对可计算的任务求平均
    """
    if y_true.dim() == 1:
        y_true = y_true.view(-1, 1)
    if y_pred_logits.dim() == 1:
        y_pred_logits = y_pred_logits.view(-1, 1)

    y_true_np = _to_numpy(y_true)
    y_prob_np = _to_numpy(torch.sigmoid(y_pred_logits))

    num_tasks = y_true_np.shape[1]
    aucs = []
    out: Dict[str, float] = {}

    for t in range(num_tasks):
        yt = y_true_np[:, t]
        yp = y_prob_np[:, t]
        mask = ~np.isnan(yt)

        yt_valid = yt[mask]
        yp_valid = yp[mask]

        # 中文解释：若 valid 样本里只有一种类别（全 0 或全 1），AUC 无法计算，记 nan
        if len(np.unique(yt_valid)) < 2:
            auc = float("nan")
        else:
            auc = float(roc_auc_score(yt_valid, yp_valid))

        out[f"auc_task_{t}"] = auc
        if not np.isnan(auc):
            aucs.append(auc)

    out["auc_mean"] = float(np.mean(aucs)) if len(aucs) > 0 else float("nan")
    return out


def regression_mae_rmse_multitask(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
) -> Dict[str, float]:
    """
    中文解释：
    多任务回归 MAE/RMSE，支持 NaN mask。
    """
    if y_true.dim() == 1:
        y_true = y_true.view(-1, 1)
    if y_pred.dim() == 1:
        y_pred = y_pred.view(-1, 1)

    yt = _to_numpy(y_true)
    yp = _to_numpy(y_pred)

    num_tasks = yt.shape[1]
    maes = []
    rmses = []
    out: Dict[str, float] = {}

    for t in range(num_tasks):
        ytt = yt[:, t]
        ypp = yp[:, t]
        mask = ~np.isnan(ytt)

        if mask.sum() == 0:
            mae = float("nan")
            rmse = float("nan")
        else:
            diff = (ypp[mask] - ytt[mask]).astype(np.float64)
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff * diff)))

        out[f"mae_task_{t}"] = mae
        out[f"rmse_task_{t}"] = rmse
        if not np.isnan(mae):
            maes.append(mae)
        if not np.isnan(rmse):
            rmses.append(rmse)

    out["mae_mean"] = float(np.mean(maes)) if len(maes) > 0 else float("nan")
    out["rmse_mean"] = float(np.mean(rmses)) if len(rmses) > 0 else float("nan")
    return out