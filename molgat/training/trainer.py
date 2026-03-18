from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Literal, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch_geometric.loader import DataLoader

from .metrics import roc_auc_multitask, regression_mae_rmse_multitask


@dataclass
class TrainConfig:
    """
    中文解释：
    训练相关超参数配置。
    """
    task_type: Literal["classification", "regression"]
    num_tasks: int

    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 50
    batch_size: int = 64

    use_amp: bool = True  # 是否启用混合精度（AMP）
    grad_clip_norm: Optional[float] = 1.0  # 梯度裁剪阈值，None 表示不裁剪

    # 中文解释：
    # Early Stopping：当验证集指标长期不提升时提前停止训练，节省时间/避免过拟合。
    early_stopping: bool = False
    patience: int = 20           # 容忍多少个 epoch 没提升
    min_delta: float = 0.0       # “提升”至少超过多少才算提升（防止抖动）


def _standardize_y_shape(y: torch.Tensor) -> torch.Tensor:
    """
    中文解释：
    PyG MoleculeNet 某些数据集 y 的 shape 可能是 [B, 1, T] 或 [B, T]。
    我们在这里尽量把它变成 [B, T] 以便统一处理。
    """
    if y is None:
        return y
    if y.dim() == 3 and y.size(1) == 1:
        return y.squeeze(1)  # [B, 1, T] -> [B, T]
    return y


def compute_loss(task_type: str, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """
    中文解释：
    根据任务类型计算 loss，并处理 NaN label（mask 掉缺失标签）。
    - 分类：BCEWithLogitsLoss（输入是 logits）
    - 回归：MSELoss
    """
    y_true = _standardize_y_shape(y_true)

    # 中文解释：mask 掉 NaN
    mask = ~torch.isnan(y_true)

    if task_type == "classification":
        loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
        return loss_fn(y_pred[mask], y_true[mask].float())
    elif task_type == "regression":
        loss_fn = nn.MSELoss(reduction="mean")
        return loss_fn(y_pred[mask], y_true[mask].float())
    else:
        raise ValueError(f"Unknown task_type={task_type}")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task_type: str,
) -> Dict[str, float]:
    """
    中文解释：
    在 val/test 上评估：
    - 收集所有 batch 的 y_true 与 y_pred
    - 分类计�� AUC；回归计算 MAE/RMSE
    """
    model.eval()

    ys = []
    preds = []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)

        y = _standardize_y_shape(batch.y)
        ys.append(y)
        preds.append(out)

    y_true = torch.cat(ys, dim=0)
    y_pred = torch.cat(preds, dim=0)

    if task_type == "classification":
        metrics = roc_auc_multitask(y_true, y_pred)
        return {"auc_mean": metrics["auc_mean"]}
    else:
        metrics = regression_mae_rmse_multitask(y_true, y_pred)
        return {"mae_mean": metrics["mae_mean"], "rmse_mean": metrics["rmse_mean"]}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    device: torch.device,
    task_type: str,
    use_amp: bool,
    grad_clip_norm: Optional[float],
) -> float:
    """
    中文解释：
    单个 epoch 的训练（支持 AMP 与梯度裁剪）。
    返回：平均 loss
    """
    model.train()
    total_loss = 0.0
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = compute_loss(task_type, batch.y, out)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()

            # 中文解释：AMP 下梯度裁剪需要先 unscale
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        bs = batch.num_graphs
        total_loss += float(loss.item()) * bs
        total_graphs += bs

    return total_loss / max(total_graphs, 1)


def _is_better(
    task_type: str,
    current: Dict[str, float],
    best: Optional[Dict[str, float]],
    min_delta: float,
) -> bool:
    """
    中文解释：
    判断 current 是否优于 best。
    - 分类：AUC 越大越好（必须 > best + min_delta）
    - 回归：MAE 越小越好（必须 < best - min_delta）
    """
    if best is None:
        return True

    if task_type == "classification":
        return current["auc_mean"] > best["auc_mean"] + float(min_delta)
    else:
        return current["mae_mean"] < best["mae_mean"] - float(min_delta)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: Optional[DataLoader],
    cfg: TrainConfig,
    device: torch.device,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, float]:
    """
    中文解释：
    完整训练流程：
    - 每个 epoch: train -> val -> (test)
    - 记录最好 val 指标（分类：AUC 越大越好；回归：MAE 越小越好）
    - 如果提供 checkpoint_path，则在“val 变好”时保存 best checkpoint
    - 可选 early stopping：连续 patience 个 epoch 没提升则提前停止
    - 返回 best_val 与对应 best_test（如果提供 test_loader）以及 best_epoch
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = GradScaler(enabled=cfg.use_amp)

    best_val: Optional[Dict[str, float]] = None
    best_test: Optional[Dict[str, float]] = None
    best_epoch: Optional[int] = None

    # 中文解释：early stopping 计数器
    no_improve_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            task_type=cfg.task_type,
            use_amp=cfg.use_amp,
            grad_clip_norm=cfg.grad_clip_norm,
        )

        val_metrics = evaluate(model, val_loader, device, cfg.task_type)
        test_metrics = evaluate(model, test_loader, device, cfg.task_type) if test_loader is not None else {}

        improved = _is_better(cfg.task_type, val_metrics, best_val, cfg.min_delta)
        if improved:
            best_val = val_metrics
            best_test = test_metrics
            best_epoch = epoch
            no_improve_epochs = 0

            # 保存 best checkpoint
            if checkpoint_path is not None:
                ckpt = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                    "best_val": best_val,
                    "best_test": best_test,
                    "train_cfg": asdict(cfg),
                }
                torch.save(ckpt, checkpoint_path)
        else:
            no_improve_epochs += 1

        # 日志输出
        if cfg.task_type == "classification":
            print(
                f"[Epoch {epoch:03d}] loss={train_loss:.4f} "
                f"val_auc={val_metrics['auc_mean']:.4f} "
                f"test_auc={test_metrics.get('auc_mean', float('nan')):.4f} "
                f"{'(best)' if improved else ''} "
                f"no_improve={no_improve_epochs}"
            )
        else:
            print(
                f"[Epoch {epoch:03d}] loss={train_loss:.4f} "
                f"val_mae={val_metrics['mae_mean']:.4f} val_rmse={val_metrics['rmse_mean']:.4f} "
                f"{'(best)' if improved else ''} "
                f"no_improve={no_improve_epochs}"
            )

        # 中文解释：满足 early stopping 条件就停止
        if cfg.early_stopping and no_improve_epochs >= cfg.patience:
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best epoch was {best_epoch} with best_val={best_val}."
            )
            break

    out: Dict[str, float] = {}
    if best_epoch is not None:
        out["best_epoch"] = float(best_epoch)

    if best_val is not None:
        out.update({f"best_val_{k}": float(v) for k, v in best_val.items()})
    if best_test is not None:
        out.update({f"best_test_{k}": float(v) for k, v in best_test.items()})

    return out