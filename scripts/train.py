from __future__ import annotations

import argparse
import os
import random
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch_geometric.loader import DataLoader

from molgat.datasets.molnet import load_molnet_with_scaffold_split
from molgat.models.gat import GATConfig, GATGraphModel
from molgat.training.trainer import TrainConfig, fit


def load_yaml(path: str) -> Dict[str, Any]:
    # 中文解释：读取 yaml 配置文件
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj: Dict[str, Any], path: str):
    # 中文解释：把字典保存为 yaml，便于查看/记录实验结果
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def pick_device(device_str: Optional[str]) -> torch.device:
    """
    中文解释：
    从配置里决定用哪个 device。

    支持写法：
    - device: null / 不写：自动选择，有 CUDA 用 CUDA，否则 CPU
    - device: cpu：强制 CPU
    - device: cuda：默认 cuda:0
    - device: cuda:1：指定物理 GPU 1
    """
    if device_str is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def print_cuda_info(device: torch.device):
    """
    中文解释：
    打印当前选择的 CUDA 设备信息与显存状态，方便你判断是否会 OOM。
    注意：torch 的“allocated/reserved”只统计当前进程已经申请的显存；
    如果想看全局占用还是要用 nvidia-smi。
    """
    if device.type != "cuda":
        print("Using CPU. (CUDA not selected)")
        return

    if not torch.cuda.is_available():
        print("WARNING: CUDA selected but torch.cuda.is_available() is False. Falling back to CPU.")
        return

    idx = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx)
    total = torch.cuda.get_device_properties(idx).total_memory / (1024**3)

    reserved = torch.cuda.memory_reserved(idx) / (1024**3)
    allocated = torch.cuda.memory_allocated(idx) / (1024**3)

    print(f"CUDA device: {idx} - {name}")
    print(f"Memory(GB): total={total:.2f} reserved(this proc)={reserved:.2f} allocated(this proc)={allocated:.2f}")


def set_seed(seed: int, deterministic: bool):
    """
    Make results reproducible (best effort).

    中文解释：
    设定随机种子，使结果尽可能可复现（同机同环境最稳定）。
    - random / numpy / torch / torch.cuda 都设置 seed
    - deterministic=True 时，设置 cuDNN 为确定性模式（会牺牲一点速度）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # cuDNN 确定性设置：可复现更强，但可能更慢
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # 允许 cuDNN 自动调优（更快，但可能导致不完全可复现）
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to yaml config")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    # 中文解释：seed 与确定性模式（不写则默认 seed=42，deterministic=true）
    seed = int(cfg.get("seed", 42))
    deterministic = bool(cfg.get("deterministic", True))
    set_seed(seed, deterministic)

    # 中文解释：统一数据根目录（默认工程下 data）
    data_root = cfg.get("data_root", os.path.join(os.path.dirname(__file__), "..", "data"))
    data_root = os.path.abspath(data_root)

    dataset_name = cfg["dataset_name"]

    # run_dir: save artifacts (checkpoint / metrics / config snapshot)
    run_dir = cfg.get("run_dir", os.path.join(os.path.dirname(__file__), "..", "runs", dataset_name))
    run_dir = os.path.abspath(run_dir)
    os.makedirs(run_dir, exist_ok=True)

    checkpoint_path = os.path.join(run_dir, "best.pt")
    metrics_path = os.path.join(run_dir, "metrics.yaml")
    config_copy_path = os.path.join(run_dir, "config.yaml")

    # 保存一份 config 方便复现实验（含 seed 等）
    dump_yaml(cfg, config_copy_path)

    # 1) load dataset
    train_ds, val_ds, test_ds, task_spec = load_molnet_with_scaffold_split(
        root_dir=data_root,
        name=dataset_name,
        frac_train=cfg.get("frac_train", 0.8),
        frac_val=cfg.get("frac_val", 0.1),
        frac_test=cfg.get("frac_test", 0.1),
        include_chirality=cfg.get("include_chirality", False),
    )

    # 2) loaders
    batch_size = int(cfg.get("batch_size", 64))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 3) infer dims
    sample = train_ds[0]
    in_dim = int(sample.x.size(-1))
    num_tasks = int(task_spec.num_tasks)

    # 4) model
    gat_cfg = GATConfig(
        in_dim=in_dim,
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        num_layers=int(cfg.get("num_layers", 3)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
        attn_dropout=float(cfg.get("attn_dropout", 0.1)),
        pool=str(cfg.get("pool", "mean")),
        out_dim=num_tasks,
    )
    model = GATGraphModel(gat_cfg)

    # 5) train config (includes early stopping)
    train_cfg = TrainConfig(
        task_type=task_spec.task_type,
        num_tasks=num_tasks,
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        epochs=int(cfg.get("epochs", 50)),
        batch_size=batch_size,
        use_amp=bool(cfg.get("use_amp", True)),
        grad_clip_norm=cfg.get("grad_clip_norm", 1.0),
        early_stopping=bool(cfg.get("early_stopping", False)),
        patience=int(cfg.get("patience", 20)),
        min_delta=float(cfg.get("min_delta", 0.0)),
    )

    # 6) device
    device = pick_device(cfg.get("device"))
    print(f"Dataset={dataset_name} task_type={task_spec.task_type} num_tasks={num_tasks} in_dim={in_dim}")
    print(f"Selected device: {device}")
    print(f"Seed={seed} deterministic={deterministic}")

    if device.type == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA selected in config, but CUDA is not available. Falling back to CPU.")
        device = torch.device("cpu")

    print_cuda_info(device)
    model = model.to(device)

    # 7) fit
    results = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=train_cfg,
        device=device,
        checkpoint_path=checkpoint_path,
    )

    # 8) save metrics
    metrics_obj: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "task_type": task_spec.task_type,
        "num_tasks": num_tasks,
        "in_dim": in_dim,
        "device": str(device),
        "seed": seed,
        "deterministic": deterministic,
        "run_dir": run_dir,
        "checkpoint_path": checkpoint_path,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "results": results,
    }
    dump_yaml(metrics_obj, metrics_path)

    print("Final Results:", results)
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()