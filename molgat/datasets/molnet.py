from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch_geometric.data import Dataset
from torch_geometric.datasets import MoleculeNet, QM9

from .scaffold_split import scaffold_split
from .qm7 import make_qm7_dataset
from .qm8 import make_qm8_dataset


DATASET_ALIASES = {
    # Classification
    "BBBP": "bbbp",
    "bbbp": "bbbp",
    "ClinTox": "clintox",
    "clintox": "clintox",
    "HIV": "hiv",
    "hiv": "hiv",
    "Tox21": "tox21",
    "tox21": "tox21",
    "SIDER": "sider",
    "sider": "sider",
    # Regression
    "ESOL": "esol",
    "esol": "esol",
    "FreeSolv": "freesolv",
    "freesolv": "freesolv",
    "Lipophilicity": "lipo",
    "lipophilicity": "lipo",
    "lipo": "lipo",
    # QM*
    "QM7": "QM7",
    "qm7": "QM7",
    "QM8": "QM8",
    "qm8": "QM8",
    "QM9": "QM9",
    "qm9": "QM9",
}

CLASSIFICATION_DATASETS = {"bbbp", "clintox", "hiv", "tox21", "sider"}
REGRESSION_DATASETS = {"esol", "freesolv", "lipo", "QM7", "QM8", "QM9"}


@dataclass
class TaskSpec:
    name: str
    task_type: str  # "classification" or "regression"
    num_tasks: int


def canonicalize_dataset_name(name: str) -> str:
    if name in DATASET_ALIASES:
        return DATASET_ALIASES[name]
    lower = name.lower()
    if lower in DATASET_ALIASES:
        return DATASET_ALIASES[lower]
    return name


def infer_task_spec_generic(y: torch.Tensor, name: str) -> TaskSpec:
    if y is None:
        raise ValueError(f"{name}: y is None")

    if y.dim() == 1:
        num_tasks = 1
    else:
        num_tasks = y.size(-1)

    if name in CLASSIFICATION_DATASETS:
        task_type = "classification"
    elif name in REGRESSION_DATASETS:
        task_type = "regression"
    else:
        cls_list = ", ".join(sorted(CLASSIFICATION_DATASETS))
        reg_list = ", ".join(sorted(REGRESSION_DATASETS))
        raise ValueError(
            f"Unknown dataset {name} after canonicalization.\n"
            f"Supported classification datasets: [{cls_list}]\n"
            f"Supported regression datasets: [{reg_list}]\n"
            f"Tip: check torch_geometric.datasets.MoleculeNet.names.keys() in your environment."
        )

    return TaskSpec(name=name, task_type=task_type, num_tasks=num_tasks)


def _get_smiles_list_from_dataset(dataset: Union[MoleculeNet, QM9, Dataset]):
    if hasattr(dataset, "smiles"):
        return list(dataset.smiles)

    if hasattr(dataset, "data") and hasattr(dataset.data, "smiles"):
        return list(dataset.data.smiles)

    if hasattr(dataset, "_data") and hasattr(dataset._data, "smiles"):
        return list(dataset._data.smiles)

    # 我们自定义的 QMCSVDataset 在每个 Data 里存了 data.smiles，但 dataset 级别未必有 smiles 属性
    # 这里兜底：遍历取出（只用于 split 前一次性使用）
    try:
        smiles_list = []
        for i in range(len(dataset)):
            d = dataset[i]
            if hasattr(d, "smiles"):
                smiles_list.append(d.smiles)
            else:
                return None
        return smiles_list
    except Exception:
        return None


def load_molnet_with_scaffold_split(
    root_dir: str,
    name: str,
    frac_train: float = 0.8,
    frac_val: float = 0.1,
    frac_test: float = 0.1,
    include_chirality: bool = False,
    split_cache_dir: Optional[str] = None,
) -> Tuple[Dataset, Dataset, Dataset, TaskSpec]:
    assert abs(frac_train + frac_val + frac_test - 1.0) < 1e-8

    canonical_name = canonicalize_dataset_name(name)

    # QM7/QM8：走我们自定义 CSV dataset（不依赖 PyG MoleculeNet）
    if canonical_name == "QM7":
        dataset = make_qm7_dataset(root=os.path.join(root_dir, "qm7"))
        y = dataset._data.y if hasattr(dataset, "_data") else dataset.data.y
        task_spec = infer_task_spec_generic(y, canonical_name)
    elif canonical_name == "QM8":
        dataset = make_qm8_dataset(root=os.path.join(root_dir, "qm8"))
        y = dataset._data.y if hasattr(dataset, "_data") else dataset.data.y
        task_spec = infer_task_spec_generic(y, canonical_name)
    elif canonical_name == "QM9":
        dataset = QM9(root=root_dir)
        y = dataset._data.y if hasattr(dataset, "_data") else dataset.data.y
        task_spec = infer_task_spec_generic(y, canonical_name)
    else:
        dataset = MoleculeNet(root=root_dir, name=canonical_name)
        y = dataset._data.y if hasattr(dataset, "_data") else dataset.data.y
        task_spec = infer_task_spec_generic(y, canonical_name)

    smiles_list = _get_smiles_list_from_dataset(dataset)
    if smiles_list is None:
        raise RuntimeError(
            f"Cannot find SMILES list in dataset object for {canonical_name}. "
            f"Please show the dataset object attributes or raw files for debugging."
        )

    if split_cache_dir is None:
        split_cache_dir = os.path.join(root_dir, "splits")
    os.makedirs(split_cache_dir, exist_ok=True)

    split_path = os.path.join(
        split_cache_dir,
        f"{canonical_name}_scaffold_{int(frac_train*100)}_{int(frac_val*100)}_{int(frac_test*100)}"
        f"{'_chiral' if include_chirality else ''}.pt",
    )

    if os.path.exists(split_path):
        split_obj = torch.load(split_path)
        train_idx, val_idx, test_idx = split_obj["train"], split_obj["val"], split_obj["test"]
    else:
        split_idx = scaffold_split(
            smiles_list,
            frac_train=frac_train,
            frac_val=frac_val,
            frac_test=frac_test,
            include_chirality=include_chirality,
        )
        train_idx, val_idx, test_idx = split_idx.train_idx, split_idx.val_idx, split_idx.test_idx
        torch.save({"train": train_idx, "val": val_idx, "test": test_idx}, split_path)

    train_ds = dataset.index_select(train_idx)
    val_ds = dataset.index_select(val_idx)
    test_ds = dataset.index_select(test_idx)

    return train_ds, val_ds, test_ds, task_spec